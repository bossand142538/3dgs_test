"""Verified, optional X4 target loading with fixed-point Lanczos on CUDA.

All branches yield the same ordered uint8 RGBA stream for the scene hash.
The reference implementation handles general image sizes and formats.
"""

from __future__ import annotations

import ctypes as C
import os
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np


def weights(size):
    """Separable radius-three Lanczos at output pixel centers with clipped support."""
    if not 6 <= size <= 4096:
        raise ValueError("Unsupported Lanczos output size")
    x = 2 * np.arange(size)[:, None]
    sample = x + np.arange(12) - 5
    offset = (sample - x - 0.5) / 2
    valid = (sample >= 0) & (sample < size * 2)
    coef = np.sinc(offset) * np.sinc(offset / 3) * valid
    # Pillow rescales each row using 22 fractional bits, rounding after each pass.
    return np.rint(coef * (1 << 22) / coef.sum(axis=1, keepdims=True)).astype(np.int32)


SOURCE = b"""
extern "C" __global__ void halve(const unsigned char* src, unsigned char* dst,
                                 const int* w, int side, int n, int axis) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    int x=(i/3)%side, y=(i/3/side)%(axis?side:2*side);
    int coord=axis?y:x;
    int base=axis?((i/(3*side*side))*6*side*side+x*3+i%3)
                 :((i/(3*side))*6*side+2-i%3);
    int accum=1<<21;
    #pragma unroll
    for(int k=0;k<12;k++){
        int j=2*coord+k-5;
        if(j>=0 && j<2*side)
            accum += w[12*coord+k] * src[base+j*(axis?side*3:3)];
    }
    int v=accum>>22;
    dst[i]=v<0?0:(v>255?255:v);
}
"""


@lru_cache(maxsize=4)
def kernel(index):
    import torch
    from x4.stereo_cuda import check, compile_ptx

    driver = C.CDLL("libcuda.so.1")
    module, fn = C.c_void_p(), C.c_void_p()
    with torch.cuda.device(index):
        major, minor = torch.cuda.get_device_capability()
        code = compile_ptx(SOURCE, major * 10 + minor)
        check(driver.cuModuleLoadData(C.byref(module), code), "load Lanczos kernel")
        check(
            driver.cuModuleGetFunction(C.byref(fn), module, b"halve"),
            "locate Lanczos kernel",
        )
    return driver, module, fn


def halve_cuda(images, coef):
    import torch
    from x4.stereo_cuda import check

    size = len(coef)
    if (
        images.dtype != torch.uint8
        or not images.is_cuda
        or tuple(images.shape[1:]) != (2 * size, 2 * size, 3)
        or coef.device != images.device
        or tuple(coef.shape) != (size, 12)
        or coef.dtype != torch.int32
        or not coef.is_contiguous()
        or not images.is_contiguous()
    ):
        raise ValueError("Invalid CUDA image dimensions or weights")
    with torch.cuda.device(images.device):
        driver, _, fn = kernel(images.device.index)
        current = images
        for direction, height in enumerate((size * 2, size)):
            out = images.new_empty((len(images), height, size, 3))
            n = out.numel()
            if n <= 0 or images.numel() >= 2**31:
                raise ValueError("Invalid batch size for the image loader")
            args = [C.c_void_p(a.data_ptr()) for a in (current, out, coef)]
            args += [C.c_int(v) for v in (size, n, direction)]
            params = (C.c_void_p * len(args))(*(C.addressof(x) for x in args))
            stream = C.c_void_p(torch.cuda.current_stream().cuda_stream)
            check(
                driver.cuLaunchKernel(
                    fn, (n + 255) // 256, 1, 1, 256, 1, 1, 0, stream, params, None
                ),
                "Lanczos pass",
            )
            current = out
        return out


def select(data, views, size, pool, reference, report):
    from functools import partial

    def slow(batch):
        return list(pool.map(partial(reference, data, size=size), batch))

    report["method"] = "pillow"
    if not views or len(views) < 128 or os.getenv("SPLAT_TARGETS") == "pillow":
        return slow
    side = views[0].native_width
    if (
        side not in (size, 2 * size)
        or not 64 <= size <= 1600
        or not (data / "masks").is_dir()
        or any(
            v.native_width != side
            or v.native_height != side
            or not v.image_name.endswith(".jpg")
            for v in views
        )
    ):
        return slow
    import cv2

    def decode(item):
        i, view = item
        bgr = cv2.imread(
            str(data / "images" / view.image_name),
            cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION,
        )
        mask = cv2.imread(
            str(data / "masks" / (view.image_name + ".png")), cv2.IMREAD_UNCHANGED
        )
        if (
            bgr is None
            or mask is None
            or bgr.shape[:2] != (side, side)
            or mask.shape != (side, side)
            or mask.dtype != np.uint8
        ):
            raise ValueError("Unexpected X4 image or mask dimensions")
        if size == side:
            rgba = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGBA)
            rgba[..., 3] = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)[1]
            return rgba
        # Put the decoded rows directly into pinned staging buffers instead of
        # stacking 16 separate 1920px arrays on the main thread.
        host_images[i] = bgr
        host_masks[i] = mask[1::2, 1::2]
        return None

    def fast(batch):
        if len(batch) > 16:
            raise ValueError("Oversized X4 decode batch")
        decoded = list(pool.map(decode, enumerate(batch)))
        if size == side:
            return decoded
        n = len(batch)
        device = images[:n].to(coef.device, non_blocking=True)
        alpha = masks[:n].to(coef.device, non_blocking=True)
        rgb = halve_cuda(device, coef)
        result = torch.cat([rgb, (alpha >= 128).unsqueeze(-1).byte() * 255], -1)
        return result.cpu().numpy()

    # Warm up the compiler. Alternate the trial order so both implementations
    # see a warm filesystem. Check the actual mask, colors, and channel order.
    start = time.monotonic()
    sample = [views[i] for i in np.linspace(0, len(views) - 1, 16).round().astype(int)]
    errors = (RuntimeError, ImportError, OSError, ValueError, MemoryError, cv2.error)
    try:
        if size != side:
            import torch

            if (
                not torch.cuda.is_available()
                or torch.cuda.mem_get_info()[0] < 2 * 2**30
            ):
                return slow
            coef = torch.from_numpy(weights(size)).cuda()
            images = torch.empty(
                (16, side, side, 3), dtype=torch.uint8, pin_memory=True
            )
            masks = torch.empty((16, size, size), dtype=torch.uint8, pin_memory=True)
            host_images, host_masks = images.numpy(), masks.numpy()
        fast(sample[:1])
        report["setup_seconds"] = time.monotonic() - start
        times = {"reference": [], "candidate": []}
        report["seconds"] = times
        expected = None
        for label, method in (
            ("reference", slow),
            ("candidate", fast),
            ("candidate", fast),
            ("reference", slow),
        ):
            start = time.monotonic()
            result = method(sample)
            times[label].append(time.monotonic() - start)
            if expected is None:
                expected = result
            elif not all(
                np.array_equal(a, b) for a, b in zip(expected, result, strict=True)
            ):
                raise ValueError("RGB or mask differs from Pillow")
        report["exact_views"] = len(sample)
        baseline = sum(times["reference"]) / 2
        candidate = sum(times["candidate"]) / 2
        report["speedup"] = baseline / max(candidate, 1e-9)
        if report["speedup"] < 1.10 or (baseline - candidate) * len(views) / len(
            sample
        ) < report["setup_seconds"] + 2 * (baseline + candidate):
            return slow
        report["method"] = "opencv_cuda_lanczos" if size != side else "opencv"
    except errors as exc:
        report["reason"] = str(exc)[:300]
        return slow

    def verified(batch):
        try:
            return fast(batch)
        except errors as exc:
            report["fallback"] = str(exc)[:300]
            return slow(batch)

    return verified


def stream(load, views):
    """Prefetch the next batch while the caller hashes and stores the current batch."""
    if not views:
        return
    with ThreadPoolExecutor(max_workers=1) as feeder:
        future = feeder.submit(load, views[:16])
        for first in range(0, len(views), 16):
            rows = future.result()
            end = first + 16
            if end < len(views):
                future = feeder.submit(load, views[end : end + 16])
            yield from zip(views[first:end], rows, strict=True)


def probe(args):
    import hashlib
    from pathlib import Path

    from large_job import put_json
    from train_data import load_rgba, load_scene

    items = load_scene(args.data, args.size, None)[0]
    report = {}
    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 2)) as pool:
        load = select(args.data, items, args.size, pool, load_rgba, report)
        started = time.monotonic()
        check, expected = hashlib.sha256(), hashlib.sha256()
        views = (
            items
            if args.full
            else [items[i] for i in np.linspace(0, len(items) - 1, 96).astype(int)]
        )
        for _, a in stream(load, views):
            check.update(a)
        report["selected_seconds"] = time.monotonic() - started
        started = time.monotonic()
        for first in range(0, len(views), 16):
            for a in pool.map(
                lambda view: load_rgba(args.data, view, args.size),
                views[first : first + 16],
            ):
                expected.update(a)
        report["pillow_seconds"] = time.monotonic() - started
        report.update(
            views=len(views),
            identical=check.digest() == expected.digest(),
            rgba_sha256=check.hexdigest(),
        )
    print(report, flush=True)
    put_json(Path(args.out), report)
    if not report["identical"]:
        raise ValueError("Different input pixels")


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--size", type=int, default=960)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    probe(parser.parse_args())
