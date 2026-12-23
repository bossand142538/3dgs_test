"""Block elimination on the measured camera-point graph for calibrated SfM.

Each point touches at most the frames observing it. Build just those camera
pairs, then solve the much smaller dense camera system in double precision.
"""

from __future__ import annotations

import ctypes as C
import functools

import numpy as np
import torch


def grouped_pairs(points):
    if (
        points.ndim != 1
        or not len(points)
        or points[0] != 0
        or np.any(np.diff(points) < 0)
    ):
        raise ValueError("Expected nonempty, point-major observations")
    sizes = np.bincount(points)
    if not sizes.min() or sizes.max() > 256 or int(sizes @ sizes) > 30_000_000:
        raise ValueError("Unsupported or oversized track graph")
    lengths = sizes[points]
    start = np.cumsum(sizes) - sizes
    left = np.repeat(np.arange(len(points), dtype=np.int32), lengths)
    first = (np.cumsum(lengths) - lengths) - start[points]
    right = np.arange(len(left), dtype=np.int32) - np.repeat(
        first.astype(np.int32), lengths
    )
    return left, right


@functools.lru_cache(maxsize=4)
def _compile(device, size):
    from x4.stereo_cuda import check, compile_ptx

    if size not in (3, 6):
        raise ValueError("Unsupported Schur block size")
    src = b"""
    extern "C" __global__ void schur(const int n, const int ncam,
        const int *left, const int *right, const long long *cam,
        const double *a, const double *b, double *out) {
      int pair = blockIdx.x * blockDim.x + threadIdx.x;
      if (pair >= n) return;
      constexpr int D = DIMENSION;
      int i = left[pair], j = right[pair];
      int row = cam[i] * D, col = cam[j] * D;
      if (row < col) return;
      a += i * D * 3;
      b += j * D * 3;
      #pragma unroll
      for (int x = 0; x < D; ++x) {
        #pragma unroll
        for (int y = 0; y < D; ++y) {
          double dot = a[3*x] * b[3*y] + a[3*x+1] * b[3*y+1] + a[3*x+2] * b[3*y+2];
          atomicAdd(out + (row+x) * (ncam*D) + col+y, dot);
        }
      }
    }""".replace(b"DIMENSION", str(size).encode())
    with torch.cuda.device(device):
        driver = C.CDLL("libcuda.so.1")
        module, function = C.c_void_p(), C.c_void_p()
        major, minor = torch.cuda.get_device_capability()
        if major < 6:
            raise RuntimeError("Hardware double precision accumulation unavailable")
        code = compile_ptx(src, major * 10 + minor)
        check(driver.cuModuleLoadData(C.byref(module), code), "load Schur kernel")
        check(
            driver.cuModuleGetFunction(C.byref(function), module, b"schur"),
            "locate Schur kernel",
        )
    return driver, module, function


class Graph:
    def __init__(self, point, cam, ncam, device):
        if len(cam) != len(point) or min(cam) < 0 or max(cam) >= ncam:
            raise ValueError("Invalid camera graph")
        self.device = torch.device(device)
        self.ncam = ncam
        self.npoint = int(point[-1]) + 1
        self.cam = torch.as_tensor(cam, dtype=torch.long, device=device).contiguous()
        self.point = torch.as_tensor(
            point, dtype=torch.long, device=device
        ).contiguous()
        if self.device.type == "cuda":
            self.pairs = [
                torch.as_tensor(a, device=device) for a in grouped_pairs(point)
            ]
        else:
            self.sizes = np.bincount(point)

    def cameras(self, data):
        return data.new_zeros((self.ncam,) + data.shape[1:]).index_add_(
            0, self.cam, data
        )

    def points(self, data):
        return data.new_zeros((self.npoint,) + data.shape[1:]).index_add_(
            0, self.point, data
        )

    def product(self, a, b):
        """Return sum over all within-track pairs of a[j] times b[k] transposed."""
        if (
            a.shape != b.shape
            or a.ndim != 3
            or a.shape[0] != len(self.cam)
            or a.shape[2] != 3
        ):
            raise ValueError("Incompatible elimination blocks")
        if (
            a.dtype != torch.float64
            or b.dtype != a.dtype
            or a.device != b.device
            or a.device != self.cam.device
        ):
            raise ValueError("Use double precision on the graph's device")
        size, n = a.shape[1], self.ncam
        if not a.is_cuda:
            from scipy.sparse import bsr_matrix

            def sparse(data):
                return bsr_matrix(
                    (
                        np.ascontiguousarray(data.numpy().transpose(0, 2, 1)),
                        self.cam.numpy(),
                        np.r_[0, self.sizes.cumsum()],
                    ),
                    shape=(3 * self.npoint, size * n),
                )

            return torch.from_numpy((sparse(a).T @ sparse(b)).toarray())
        from x4.stereo_cuda import check

        a, b = a.contiguous(), b.contiguous()
        with torch.cuda.device(a.device):
            driver, _, fn = _compile(a.device.index, size)
            output = a.new_zeros((size * n, size * n))
            length = len(self.pairs[0])
            args = [C.c_int(length), C.c_int(n)]
            args.extend(
                C.c_void_p(v.data_ptr()) for v in (*self.pairs, self.cam, a, b, output)
            )
            params = (C.c_void_p * len(args))(*(C.addressof(x) for x in args))
            stream = C.c_void_p(torch.cuda.current_stream().cuda_stream)
            check(
                driver.cuLaunchKernel(
                    fn, (length + 127) // 128, 1, 1, 128, 1, 1, 0, stream, params, None
                ),
                "Schur product",
            )
            # Only lower-triangular camera blocks are computed.
            lower = output.tril(-1)
            return output.tril() + lower.T


def inverse3(a):
    """Inverse of a batch of damped, symmetric 3-by-3 blocks."""
    u, v, w = a.unbind(1)
    x, y, z = (
        torch.linalg.cross(v, w),
        torch.linalg.cross(w, u),
        torch.linalg.cross(u, v),
    )
    det = (x * u).sum(1)
    return torch.stack([x, y, z], 2) / det[:, None, None]


def mv(a, x):
    return torch.bmm(a, x.unsqueeze(2)).squeeze(2)


def diagonal(blocks):
    n, width, _ = blocks.shape
    matrix = blocks.new_zeros((n, width, n, width))
    idx = torch.arange(n, device=blocks.device)
    matrix[idx, :, idx, :] = blocks
    return matrix.view(n * width, n * width)
