"""Reduce KD-tree work by testing conservative camera-path boxes on the GPU."""

from __future__ import annotations

import ctypes as C
import time
from functools import lru_cache

import numpy as np


def boxes(segments, group=8):
    """Group successive path segments. The complete segment lies in its bounding box."""
    if (
        segments.ndim != 3
        or segments.shape[1:] != (2, 3)
        or not len(segments)
        or group < 1
    ):
        raise ValueError("Expected nonempty [N,2,3] path segments")
    ids = np.arange(0, len(segments), group)
    small = np.minimum.reduceat(segments.min(axis=1), ids)
    large = np.maximum.reduceat(segments.max(axis=1), ids)
    if not np.isfinite(segments).all():
        raise ValueError("Nonfinite camera positions")
    # Allow for cancellation when the original float32 projection reconstructs
    # camera positions from a start point and a segment delta.
    eps = 64 * np.finfo(np.float32).eps * max(1, np.max(np.abs(segments)))
    return np.ascontiguousarray(np.column_stack([small - eps, large + eps]), np.float32)


SOURCE = b"""
extern "C" __global__ void near_path(const float *xyz, const float *radius,
    const float *box, unsigned char *mask, int n, int count) {
    int i = threadIdx.x + blockIdx.x*blockDim.x;
    if(i>=n) return;
    float x=xyz[3*i], y=xyz[3*i+1], z=xyz[3*i+2];
    float r=radius[i]*1.00001f;
    for(int b=0;b<count;b++,box+=6){
        if(x+r<box[0] || y+r<box[1] || z+r<box[2] ||
           x-r>box[3] || y-r>box[4] || z-r>box[5]) continue;
        mask[i]=1;
        return;
    }
    mask[i]=0;
}
"""


@lru_cache(maxsize=4)
def kernel(index):
    import torch
    from x4.stereo_cuda import check, compile_ptx

    with torch.cuda.device(index):
        driver = C.CDLL("libcuda.so.1")
        module, fn = C.c_void_p(), C.c_void_p()
        major, minor = torch.cuda.get_device_capability()
        code = compile_ptx(SOURCE, major * 10 + minor)
        check(driver.cuModuleLoadData(C.byref(module), code), "load path kernel")
        check(
            driver.cuModuleGetFunction(C.byref(fn), module, b"near_path"),
            "find path kernel",
        )
    return driver, module, fn


def candidates(xyz, threshold, bounds):
    import torch
    from x4.stereo_cuda import check

    if (
        not xyz.is_cuda
        or xyz.shape != (len(threshold), 3)
        or threshold.ndim != 1
        or bounds.shape != (len(bounds), 6)
        or not 0 < len(xyz) < 2**29
        or not len(bounds)
        or any(
            v.dtype != torch.float32 or v.device != xyz.device
            for v in (xyz, threshold, bounds)
        )
    ):
        raise ValueError(
            "Expected float32 path boxes, radii and points on the same GPU"
        )
    with torch.cuda.device(xyz.device):
        driver, _, fn = kernel(xyz.device.index)
        mask = xyz.new_empty(len(xyz), dtype=torch.uint8)
        arrays = [v.contiguous() for v in (xyz, threshold, bounds, mask)]
        params = [C.c_void_p(v.data_ptr()) for v in arrays]
        params += [C.c_int(v) for v in (len(xyz), len(bounds))]
        argv = (C.c_void_p * len(params))(*(C.addressof(x) for x in params))
        stream = C.c_void_p(torch.cuda.current_stream().cuda_stream)
        check(
            driver.cuLaunchKernel(
                fn, (len(xyz) + 255) // 256, 1, 1, 256, 1, 1, 0, stream, argv, None
            ),
            "filter splats by path extent",
        )
        return torch.nonzero(mask, as_tuple=True)[0]


def close_indices(geometry, xyz, sigma):
    distance = geometry.path_distance(xyz)
    return np.flatnonzero(
        distance - geometry.max_sample_error
        <= np.maximum(2 * geometry.near_plane, 2.5 * sigma)
    )


def select(geometry, means, maximum):
    """Only use the broad phase when the retained indices are exact and it saves time."""
    import torch

    report = geometry.report.setdefault("path_filter", {})

    def cpu():
        return close_indices(geometry, means.cpu().numpy(), maximum.cpu().numpy())

    if report.get("method") == "cpu":
        return cpu()
    try:

        def fast():
            radius = (2.5 * maximum).clamp_min(
                2 * geometry.near_plane
            ) + geometry.max_sample_error
            ids = candidates(means, radius, geometry.bounds_cuda)
            xyz, sig = means[ids].cpu().numpy(), maximum[ids].cpu().numpy()
            selected = close_indices(geometry, xyz, sig)
            return ids.cpu().numpy()[selected]

        if report.get("method") == "cuda":
            return fast()
        start = time.monotonic()
        geometry.bounds_cuda = torch.from_numpy(boxes(geometry.segments)).to(
            means.device
        )
        kernel(means.device.index)
        torch.cuda.synchronize(means.device)
        initialized = time.monotonic()
        expected = cpu()
        baseline = time.monotonic()
        found = fast()
        done = time.monotonic()
        reference, gpu = baseline - initialized, done - baseline
        exact = np.array_equal(found, expected)
        use = (
            exact
            and gpu < reference * 0.9
            and (reference - gpu) * 20 > initialized - start
        )
        report.update(
            method="cuda" if use else "cpu",
            exact=exact,
            inputs=len(means),
            retained=len(found),
            cpu_seconds=reference,
            cuda_seconds=gpu,
            setup_seconds=initialized - start,
        )
        return expected
    except (OSError, ImportError, RuntimeError, MemoryError, ValueError) as exc:
        report.update(method="cpu", reason=str(exc)[:250])
        return cpu()
