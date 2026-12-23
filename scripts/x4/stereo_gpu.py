"""Shared Metal and CUDA kernels for subpixel rectified stereo.

A 31-bit centre-symmetric Census signature captures order statistics across
a 9×7 window. Sliding sums aggregate the Hamming and truncated intensity costs.
Both endpoints search the same cost volume in opposite directions.
"""

import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np


def automatic_backend(views, size, workers, near_pairs=False, *, loop_peers=False):
    """Restrict defaults to validated X4 workloads. Explicit probes can try other devices."""
    if near_pairs or (loop_peers and size != (512, 512)):
        return "cpu"
    if len(views) < 80 or size not in ((384, 384), (512, 512)):
        return "cpu"
    headings = {Path(v.name).parent.name for v in views}
    if not {"a_mid", "b_mid"} <= headings:
        return "cpu"
    try:
        if sys.platform == "darwin" and workers == 6:
            chip = subprocess.check_output(
                ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"],
                text=True,
                timeout=2,
                stderr=subprocess.DEVNULL,
            ).strip()
            if chip == "Apple M3 Pro":
                return "metal"
        if (
            sys.platform == "linux"
            and size == (384, 384)
            and workers == 4
            and len(views) >= 130
            and os.getenv("CUDA_VISIBLE_DEVICES", "0").strip() not in ("", "-1")
        ):
            from x4.stereo_cuda import device_name

            if device_name() == "NVIDIA A100-SXM4-40GB":
                return "cuda"
    except (OSError, AttributeError, RuntimeError, subprocess.SubprocessError):
        pass
    return "cpu"


# Buffers are flat, [direction, row, column] for images or [disparity, row, column]
# for costs. Keep integer arithmetic identical through the winner decision.
KERNELS = {
    "census": (
        "uchar image",
        "uint descriptor",
        """
        int base = i < n ? 0 : n;
        int x = (i-base) % w, y = (i-base) / w;
        uint bits = 0;
        for (int p=0; p<31; ++p) {
            int dx=p%9-4, dy=p/9-3;
            int a=base+min(max(y+dy,0),h-1)*w+min(max(x+dx,0),w-1);
            int b=base+min(max(y-dy,0),h-1)*w+min(max(x-dx,0),w-1);
            bits = (bits << 1) | uint(image[a] < image[b]);
        }
        descriptor[i] = bits;
        """,
    ),
    "horizontal": (
        "uchar image,uint descriptor",
        "ushort rows",
        """
        int d = i / n, j = i - n*d, x = j % w;
        int cost = 0;
        for (int t=-4; t<=4; ++t) {
            int a = j+t, b = n+a-d;
            if (x+t < d || x+t >= w) { cost += 36; continue; }
            int diff = int(image[a])-int(image[b]);
            cost += int(popcount(descriptor[a] ^ descriptor[b])) + min(abs(diff)>>2,10);
        }
        rows[i] = ushort(cost);
        """,
    ),
    "vertical": (
        "ushort rows",
        "ushort costs",
        """
        int y = (i % n) / w, cost=0;
        for (int t=-4; t<=4; ++t) {
            cost += int(rows[i+w*min(max(t,-y),h-1-y)]);
        }
        costs[i] = ushort(cost);
        """,
    ),
    "winner": (
        "ushort costs",
        "float shifts",
        """
        bool reverse = i>=n;
        int j = reverse ? i-n : i, x = j % w;
        int length = min(count, reverse ? w-x : x+1);
        int step = reverse ? n+1 : n;
        int k=0, best=65535, alt=65535, prev=65535, earlier=65535;
        int left=65535, right=65535;
        for (int d=0; d<length; ++d) {
            int c = int(costs[j + d*step]);
            if (c<best) {
                k=d; best=c; left=prev; alt=earlier;
            } else if (d==k+1) {
                right=c;
            } else {
                alt=min(alt,c);
            }
            earlier=min(earlier,prev); prev=c;
        }
        // Reject ambiguous matches and extrema at the disparity search limit.
        float result = reverse ? -float(count) : -1.f;
        if (k>=2 && k+1<length && 100*best < 97*alt) {
            float offset = 0.5f*float(left-right)/float(max(1,left+right-2*best));
            result = (float(k)+offset)*(reverse ? -1.f : 1.f);
        }
        shifts[i] = result;
        """,
    ),
}


def metal_plan():
    import mlx.core as mx

    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        raise RuntimeError("Metal GPU unavailable")
    stages = []
    for name, (args, output, body) in KERNELS.items():
        inputs = [arg.split()[1] for arg in args.split(",")]
        dtype, target = output.split()
        stages.append(
            (
                inputs,
                target,
                {"ushort": mx.uint16, "uint": mx.uint32, "float": mx.float32}[dtype],
                mx.fast.metal_kernel(
                    name="stereo_" + name,
                    input_names=["config", *inputs],
                    output_names=[target],
                    source="""
                    int i = thread_position_in_grid.x;
                    int w = config[0], h = config[1], n = w*h, count = config[2];
                """
                    + body,
                ),
            )
        )

    def compute(images, count):
        _, h, w = images.shape
        config = mx.array([w, h, count], dtype=mx.int32)
        buf = {"image": mx.array(images)}
        for (inputs, target, dtype, kernel), planes in zip(
            stages, (2, count, count, 2), strict=True
        ):
            (buf[target],) = kernel(
                inputs=[config, *(buf[k] for k in inputs)],
                output_shapes=[(planes, h, w)],
                output_dtypes=[dtype],
                grid=(planes * h * w, 1, 1),
                threadgroup=(256, 1, 1),
            )
        mx.eval(buf["shifts"])
        return np.asarray(buf["shifts"])

    return compute


def plan(device):
    if device == "metal":
        compute = metal_plan()
    elif device == "cuda":
        from x4.stereo_cuda import cuda_plan

        compute = cuda_plan(KERNELS)
    else:
        raise ValueError(f"Unknown stereo device {device}")

    def match(first, second, sign, count):
        if (
            first.dtype != np.uint8
            or second.dtype != np.uint8
            or first.shape != second.shape
            or first.ndim != 2
            or count < 16
            or count > 160
            or count > first.shape[1]
            or sign not in (-1, 1)
            or first.size * count > 96 * 1024**2
        ):
            raise ValueError(
                "Expected equal uint8 rectified stereo views and a supported disparity range"
            )
        order = (first, second) if sign > 0 else (second, first)
        shifts = compute(np.stack(order), count)
        if shifts.shape != (2, *first.shape) or not np.isfinite(shifts).all():
            raise ValueError("Invalid stereo GPU result")
        return tuple(shifts if sign > 0 else shifts[::-1])

    if hasattr(compute, "close"):
        match.close = compute.close
    return match


def verify(match):
    """Exercise both disparity signs, borders, non-square images and partial threadgroups."""
    ref = np.random.default_rng(2026).integers(0, 256, (87, 163), dtype=np.uint8)
    for sign in (1, -1):
        forward, backward = match(ref, np.roll(ref, -11 * sign, axis=1), sign, 48)
        for data, value in ((forward, sign * 11), (backward, -sign * 11)):
            if np.mean(np.abs(data[8:-8, 20:-20] - value) < 0.25) < 0.995:
                raise ValueError("GPU stereo failed a known signed disparity test")


class Matcher:
    """Confine Metal and CUDA calls to one device thread while CPU workers rectify and verify."""

    def __init__(self, device):
        from concurrent.futures import ThreadPoolExecutor

        self.report = {
            "requested": device,
            "selected": device,
            "device": "cpu",
            "gpu_pairs": 0,
            "gpu_seconds": 0.0,
            "slowest_gpu_pair_seconds": 0.0,
            "startup_seconds": 0,
        }
        if device == "cpu":
            return
        self.executor = ThreadPoolExecutor(max_workers=1)
        start = perf_counter()

        def prepare():
            self.match = plan(device)
            verify(self.match)

        try:
            self.executor.submit(prepare).result()
            self.report["device"] = device
        except (
            ValueError,
            RuntimeError,
            ImportError,
            OSError,
            AttributeError,
            MemoryError,
        ) as exc:
            self.report["failed"] = str(exc)[:1200]
        self.report["startup_seconds"] = perf_counter() - start

    def _on_device(self, args):
        if "failed" not in self.report:
            try:
                start = perf_counter()
                result = self.match(*args)
                duration = perf_counter() - start
                self.report["gpu_pairs"] += 1
                self.report["gpu_seconds"] += duration
                self.report["slowest_gpu_pair_seconds"] = max(
                    self.report["slowest_gpu_pair_seconds"], duration
                )
                return result
            except (RuntimeError, ValueError, MemoryError, OSError) as exc:
                self.report["failed"] = str(exc)[:1200]
                self.report["device"] = "cpu"
        return None

    def __call__(self, first, second, sign, count):
        if self.report["device"] != "cpu":
            result = self.executor.submit(
                self._on_device, (first, second, sign, count)
            ).result()
            if result is not None:
                return result
        from room_depth import disparity

        left_min = 0 if sign > 0 else 1 - count
        right_min = 1 - count - left_min
        return disparity(first, second, left_min, count), disparity(
            second, first, right_min, count
        )

    def close(self):
        if hasattr(self, "executor"):
            try:
                if hasattr(self, "match") and hasattr(self.match, "close"):
                    self.executor.submit(self.match.close).result()
            finally:
                self.executor.shutdown()
