"""Compile the shared stereo kernels with NVRTC using the CUDA driver on Linux.

No PyTorch import or secondary CUDA context in this standalone stereo process.
A single device thread owns the primary context and reuses the volume buffers.
"""

import ctypes as C
import ctypes.util
import glob
import sys
from pathlib import Path

import numpy as np


def nvrtc_library():
    choices = [
        C.util.find_library("nvrtc"),
        "libnvrtc.so.12",
        "libnvrtc.so.13",
        "libnvrtc.so",
    ]
    for root in sys.path:
        if root:
            choices.extend(
                glob.glob(str(Path(root) / "nvidia/cuda_nvrtc/lib/libnvrtc.so*"))
            )
    choices.extend(glob.glob(sys.prefix + "/lib/libnvrtc.so*"))
    for path in choices:
        if path:
            try:
                return C.CDLL(path)
            except OSError:
                pass
    raise OSError("CUDA NVRTC unavailable")


def source(kernels):
    parts = [
        "typedef unsigned char uchar; typedef unsigned short ushort; typedef unsigned int uint;",
        "#define popcount __popc",
    ]
    for name, (inputs, output, body) in kernels.items():
        args = []
        for param in inputs.split(",") + [output]:
            t, key = param.split()
            args.append(f"{t}* {key}")
        limit = "2*n" if name in ("census", "winner") else "count*n"
        parts.append(
            f'extern "C" __global__ void stereo_{name}(int w,int h,int count,{",".join(args)}) {{'
            f"int n=w*h, i=blockIdx.x*blockDim.x + threadIdx.x; if (i >= {limit}) return;"
            + body
            + "}"
        )
    return "\n".join(parts).encode()


def check(rc, operation):
    if rc:
        raise RuntimeError(f"{operation} failed with status {rc}")


def first_device():
    """Resolve index zero through the driver, honoring CUDA_VISIBLE_DEVICES."""
    driver = C.CDLL("libcuda.so.1")
    device = C.c_int()
    check(driver.cuInit(0), "initialize CUDA")
    check(driver.cuDeviceGet(C.byref(device), 0), "get CUDA device")
    return driver, device


def device_name():
    driver, device = first_device()
    name = C.create_string_buffer(256)
    check(driver.cuDeviceGetName(name, len(name), device), "get GPU name")
    return name.value.decode(errors="replace")


def compile_ptx(src, capability):
    nv = nvrtc_library()
    prog = C.c_void_p()
    options = (C.c_char_p * 2)(
        f"--gpu-architecture=compute_{capability}".encode(), b"--std=c++11"
    )
    check(
        nv.nvrtcCreateProgram(C.byref(prog), src, b"stereo.cu", 0, None, None),
        "NVRTC create",
    )
    try:
        length = C.c_size_t()
        if nv.nvrtcCompileProgram(prog, len(options), options):
            check(nv.nvrtcGetProgramLogSize(prog, C.byref(length)), "NVRTC log size")
            msg = C.create_string_buffer(length.value)
            check(nv.nvrtcGetProgramLog(prog, msg), "NVRTC log")
            raise RuntimeError(msg.value.decode(errors="replace"))
        check(nv.nvrtcGetPTXSize(prog, C.byref(length)), "NVRTC PTX size")
        ptx = C.create_string_buffer(length.value)
        check(nv.nvrtcGetPTX(prog, ptx), "NVRTC PTX")
        return ptx
    finally:
        nv.nvrtcDestroyProgram(C.byref(prog))


class CudaStereo:
    def __init__(self, kernels):
        self.context = C.c_void_p()
        self.module = C.c_void_p()
        self.driver, self.device = first_device()
        driver = self.driver
        self.sizes, self.buffers, self.stages = {}, {}, []
        major, minor = C.c_int(), C.c_int()
        check(
            driver.cuDeviceComputeCapability(
                C.byref(major), C.byref(minor), self.device
            ),
            "compute capability",
        )
        ptx = compile_ptx(source(kernels), 10 * major.value + minor.value)
        check(
            driver.cuDevicePrimaryCtxRetain(C.byref(self.context), self.device),
            "retain CUDA context",
        )
        try:
            check(driver.cuCtxSetCurrent(self.context), "set CUDA context")
            check(
                driver.cuModuleLoadData(C.byref(self.module), ptx), "load stereo module"
            )
            for name, (inputs, output, _) in kernels.items():
                handle = C.c_void_p()
                check(
                    driver.cuModuleGetFunction(
                        C.byref(handle), self.module, ("stereo_" + name).encode()
                    ),
                    "load " + name,
                )
                names = [p.split()[1] for p in inputs.split(",") + [output]]
                self.stages.append((name, handle, names))
        except Exception:
            self.close()
            raise

    def close(self):
        for ptr in self.buffers.values():
            self.driver.cuMemFree_v2(ptr)
        self.buffers.clear()
        if self.module.value:
            self.driver.cuModuleUnload(self.module)
        self.driver.cuDevicePrimaryCtxRelease_v2(self.device)

    def reserve(self, key, size):
        if size <= self.sizes.get(key, 0):
            return
        if key in self.buffers:
            check(self.driver.cuMemFree_v2(self.buffers.pop(key)), "free stereo buffer")
        ptr = C.c_void_p()
        check(
            self.driver.cuMemAlloc_v2(C.byref(ptr), C.c_size_t(size)), "allocate " + key
        )
        self.buffers[key], self.sizes[key] = ptr, size

    def __call__(self, images, count):
        _, h, w = images.shape
        n = w * h
        count = int(count)
        self.reserve("image", images.nbytes)
        self.reserve("descriptor", 8 * n)
        self.reserve("rows", 2 * n * count)
        self.reserve("costs", 2 * n * count)
        self.reserve("shifts", 8 * n)
        check(
            self.driver.cuMemcpyHtoD_v2(
                self.buffers["image"],
                C.c_void_p(images.ctypes.data),
                C.c_size_t(images.nbytes),
            ),
            "upload stereo images",
        )
        for name, handle, names in self.stages:
            args = [
                C.c_int(w),
                C.c_int(h),
                C.c_int(count),
                *(self.buffers[k] for k in names),
            ]
            ptrs = (C.c_void_p * len(args))(*(C.addressof(v) for v in args))
            total = n * (2 if name in ("census", "winner") else count)
            check(
                self.driver.cuLaunchKernel(
                    handle, (total + 255) // 256, 1, 1, 256, 1, 1, 0, None, ptrs, None
                ),
                "run stereo " + name,
            )
        result = np.empty_like(images, dtype=np.float32)
        check(
            self.driver.cuMemcpyDtoH_v2(
                C.c_void_p(result.ctypes.data),
                self.buffers["shifts"],
                C.c_size_t(result.nbytes),
            ),
            "download stereo disparity",
        )
        return result


def cuda_plan(kernels):
    return CudaStereo(kernels)
