"""Exact zero-padded SSIM box filter compiled with the existing PyTorch CUDA runtime."""

import ctypes as C
import ctypes.util
import glob
import sys
from functools import lru_cache
from pathlib import Path

import torch
import torch.nn.functional as F

SOURCE = r"""
// One thread produces one HWC channel value. Horizontal/vertical boxes share their halo.
#define TX 32
#define TY 8
#define H (TY+10)
#define W (TX+30)
extern "C" __global__ void box_fwd(const float* x,const float* y,int h,int w,float* score,float* coeff) {
    __shared__ float sx[H][W], sy[H][W], line[5][H][TX];
    const int tx=threadIdx.x,ty=threadIdx.y, left=blockIdx.x*TX, top=blockIdx.y*TY;
    const int width=w*3,n=h*width;
    for(int i=ty*TX+tx;i<H*W;i+=TX*TY) {
        int v=i/W, u=i-v*W, gy=top+v-5,gx=left+u-15;
        bool ok=gy>=0&&gy<h&&gx>=0&&gx<width;
        sx[v][u]=ok?x[gy*width+gx]:0.f;sy[v][u]=ok?y[gy*width+gx]:0.f;
    }
    __syncthreads();
    for(int v=ty;v<H;v+=TY) {
        float a=0,b=0,c=0,d=0,e=0;
        #pragma unroll
        for(int k=0;k<11;k++) {
            const float p=sx[v][tx+3*k],q=sy[v][tx+3*k];
            a+=p;b+=q;c+=p*p;d+=q*q;e+=p*q;
        }
        line[0][v][tx]=a/11.f;line[1][v][tx]=b/11.f;line[2][v][tx]=c/11.f;
        line[3][v][tx]=d/11.f;line[4][v][tx]=e/11.f;
    }
    __syncthreads();
    if(top+ty>=h||left+tx>=width)return;
    float m[5];
    #pragma unroll
    for(int j=0;j<5;j++) {
        float sum=0.f;
        #pragma unroll
        for(int k=0;k<11;k++)sum+=line[j][ty+k][tx];
        m[j]=sum/11.f;
    }
    const float mx=m[0],my=m[1],a=2.f*mx*my+0.0001f,b=2.f*(m[4]-mx*my)+0.0009f;
    const float c=mx*mx+my*my+0.0001f,d=m[2]-mx*mx+m[3]-my*my+0.0009f;
    const float cd=c*d,den=cd>=1e-12f?cd:1e-12f, s=a*b/den;
    const float da=b/den,db=a/den,tmp=cd>=1e-12f?-s/den:0.f,dc=tmp*d,dd=tmp*c;
    const int i=(top+ty)*width+left+tx;
    score[i]=s;
    coeff[i]=2.f*(my*(da-db)+mx*(dc-dd));coeff[n+i]=dd;coeff[2*n+i]=2.f*db;
}
extern "C" __global__ void box_bwd(const float* x,const float* y,const float* coeff,const float* upstream,int h,int w,float* grad) {
    __shared__ float halo[3][H][W],line[3][H][TX];
    const int tx=threadIdx.x,ty=threadIdx.y,left=blockIdx.x*TX,top=blockIdx.y*TY,width=w*3,n=h*width;
    for(int i=ty*TX+tx;i<H*W;i+=TX*TY) {
        int v=i/W,u=i-v*W,gy=top+v-5,gx=left+u-15;
        bool ok=gy>=0&&gy<h&&gx>=0&&gx<width;
        #pragma unroll
        for(int j=0;j<3;j++)halo[j][v][u]=ok?coeff[j*n+gy*width+gx]:0.f;
    }
    __syncthreads();
    for(int v=ty;v<H;v+=TY) {
        #pragma unroll
        for(int j=0;j<3;j++) {
            float sum=0.f;
            #pragma unroll
            for(int k=0;k<11;k++)sum+=halo[j][v][tx+3*k];
            line[j][v][tx]=sum/11.f;
        }
    }
    __syncthreads();
    if(top+ty>=h||left+tx>=width)return;
    float d[3];
    #pragma unroll
    for(int j=0;j<3;j++) {
        float sum=0.f;
        #pragma unroll
        for(int k=0;k<11;k++)sum+=line[j][ty+k][tx];
        d[j]=sum/11.f;
    }
    int i=(top+ty)*width+left+tx;
    grad[i]=(d[0]+2.f*x[i]*d[1]+y[i]*d[2])*(*upstream/(float)n);
}
"""


def nvrtc_library():
    candidates = [
        C.util.find_library("nvrtc"),
        "libnvrtc.so.12",
        "libnvrtc.so.13",
        "libnvrtc.so",
    ]
    for root in sys.path:
        if root:
            candidates.extend(
                glob.glob(str(Path(root) / "nvidia/cuda_nvrtc/lib/libnvrtc.so*"))
            )
    candidates.extend(glob.glob(sys.prefix + "/lib/libnvrtc.so*"))
    for path in candidates:
        if path:
            try:
                return C.CDLL(path)
            except OSError:
                pass
    raise OSError("CUDA NVRTC library is unavailable in this runtime")


def check(rc, operation):
    if rc != 0:
        raise RuntimeError(f"{operation} failed with CUDA status {rc}")


class Kernels:
    def __init__(self, device):
        # Device property queries alone do not initialize a CUDA primary
        # context on the current host thread in PyTorch 2.4.
        torch.zeros(1, device=device)
        nvrtc = nvrtc_library()
        arch = torch.cuda.get_device_capability(device)
        flags = [
            f"--gpu-architecture=compute_{arch[0]}{arch[1]}".encode(),
            b"--std=c++11",
            b"--fmad=false",
        ]
        options = (C.c_char_p * len(flags))(*flags)
        prog = C.c_void_p()
        check(
            nvrtc.nvrtcCreateProgram(
                C.byref(prog), SOURCE.encode(), b"box_ssim.cu", 0, None, None
            ),
            "NVRTC create",
        )
        try:
            rc = nvrtc.nvrtcCompileProgram(prog, len(flags), options)
            if rc:
                length = C.c_size_t()
                nvrtc.nvrtcGetProgramLogSize(prog, C.byref(length))
                msg = C.create_string_buffer(length.value)
                nvrtc.nvrtcGetProgramLog(prog, msg)
                raise RuntimeError(msg.value.decode(errors="replace"))
            length = C.c_size_t()
            check(nvrtc.nvrtcGetPTXSize(prog, C.byref(length)), "NVRTC PTX size")
            ptx = C.create_string_buffer(length.value)
            check(nvrtc.nvrtcGetPTX(prog, ptx), "NVRTC PTX")
        finally:
            nvrtc.nvrtcDestroyProgram(C.byref(prog))
        self.driver = C.CDLL("libcuda.so.1")
        context = C.c_void_p()
        check(
            self.driver.cuCtxGetCurrent(C.byref(context)), "active PyTorch CUDA context"
        )
        if not context.value:
            self.primary = C.c_void_p()
            check(
                self.driver.cuDevicePrimaryCtxRetain(
                    C.byref(self.primary), torch.cuda.current_device()
                ),
                "retain primary CUDA context",
            )
            check(self.driver.cuCtxSetCurrent(self.primary), "set primary CUDA context")
        self.module = C.c_void_p()
        self.functions = {}
        check(
            self.driver.cuModuleLoadData(C.byref(self.module), ptx),
            "load SSIM kernel module",
        )
        for name in ("box_fwd", "box_bwd"):
            ptr = C.c_void_p()
            check(
                self.driver.cuModuleGetFunction(
                    C.byref(ptr), self.module, name.encode()
                ),
                "resolve " + name,
            )
            self.functions[name] = ptr

    def launch(self, name, inputs, h, w):
        args = [
            C.c_void_p(v.data_ptr()) if isinstance(v, torch.Tensor) else C.c_int(v)
            for v in inputs
        ]
        ptrs = (C.c_void_p * len(args))(*(C.addressof(v) for v in args))
        stream = C.c_void_p(torch.cuda.current_stream().cuda_stream)
        check(
            self.driver.cuLaunchKernel(
                self.functions[name],
                (3 * w + 31) // 32,
                (h + 7) // 8,
                1,
                32,
                8,
                1,
                0,
                stream,
                ptrs,
                None,
            ),
            name,
        )


@lru_cache(maxsize=4)
def kernels(device):
    with torch.cuda.device(device):
        return Kernels(device)


class BoxSSIM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y):
        h, w = x.shape[1:3]
        out = torch.empty_like(x)
        coeff = torch.empty((3, *x.shape), device=x.device, dtype=x.dtype)
        with torch.cuda.device(x.device):
            kernels(x.device).launch("box_fwd", [x, y, h, w, out, coeff], h, w)
        ctx.save_for_backward(x, y, coeff)
        return out.mean()

    @staticmethod
    def backward(ctx, upstream):
        x, y, coeff = ctx.saved_tensors
        h, w = x.shape[1:3]
        grad = torch.empty_like(x)
        with torch.cuda.device(x.device):
            kernels(x.device).launch(
                "box_bwd", [x, y, coeff, upstream, h, w, grad], h, w
            )
        return grad, None


def masked_ssim_cuda(pred, target, mask, half_size=False):
    if (
        pred.ndim != 4
        or pred.shape[0] != 1
        or pred.shape[-1] != 3
        or target.shape != pred.shape
        or mask.shape != pred.shape[:-1] + (1,)
        or not pred.is_cuda
        or pred.dtype != torch.float32
        or target.dtype != torch.float32
        or target.requires_grad
        or mask.requires_grad
    ):
        from train import masked_ssim

        return masked_ssim(pred, target, mask, half_size=half_size)
    valid = mask.bool()
    fixed = pred.detach()
    x = torch.where(valid, pred, fixed)
    y = torch.where(valid, target, fixed)
    if half_size:

        def half(a):
            return F.avg_pool2d(a.permute(0, 3, 1, 2), 2).permute(0, 2, 3, 1)

        x = half(x)
        y = half(y)
    score = BoxSSIM.apply(x.contiguous(), y.contiguous())
    return 1 - (1 - score) / mask.mean().clamp_min(1e-8)
