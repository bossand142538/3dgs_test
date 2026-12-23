"""Bilinear uint8 remapping using OpenCV's fixed-point map coefficients."""

import numpy as np
import torch
import triton
import triton.language as tl


@triton.jit
def _remap(
    rgb,
    moving,
    coords,
    fraction,
    mask_idx,
    output,
    static,
    total: tl.constexpr,
    width: tl.constexpr,
    height: tl.constexpr,
    block: tl.constexpr,
):
    i = tl.program_id(0) * block + tl.arange(0, block)
    active = i < total
    x = tl.load(coords + 2 * i, mask=active, other=0).to(tl.int32)
    y = tl.load(coords + 2 * i + 1, mask=active, other=0).to(tl.int32)
    f = tl.load(fraction + i, mask=active, other=0).to(tl.int32)
    dx, dy = f & 31, f >> 5
    for channel in tl.static_range(3):
        value = tl.full((block,), 0, tl.int32)
        for row in tl.static_range(2):
            for col in tl.static_range(2):
                u, v = x + col, y + row
                valid = active & (u >= 0) & (v >= 0) & (u < width) & (v < height)
                sample = tl.load(
                    rgb + ((v * width + u) * 3 + channel), mask=valid, other=0
                ).to(tl.int32)
                xw = dx if col else 32 - dx
                yw = dy if row else 32 - dy
                value += sample * xw * yw
        tl.store(output + 3 * i + channel, (value + 512) >> 10, mask=active)
    m = tl.load(mask_idx + i, mask=active, other=-1)
    person = tl.load(moving + m, mask=active & (m >= 0), other=0)
    tl.store(static + i, tl.where((m != -1) & (person == 0), 255, 0), mask=active)


def plan(maps, width, height=None, mask_size=(800, 800)):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    height = height or width
    mw, mh = mask_size
    coords, fraction, mask_idx = [], [], []
    for (base, frac), small, valid in maps.values():
        coords.append(base)
        fraction.append(frac.astype(np.int16, copy=False))
        u, v = small[..., 0].astype(np.int32), small[..., 1].astype(np.int32)
        inside = (u >= 0) & (v >= 0) & (u < mw) & (v < mh)
        mask_idx.append(
            np.where(valid, np.where(inside, v * mw + u, -2), -1).astype(np.int32)
        )

    def upload(arrays):
        return torch.from_numpy(np.stack(arrays)).cuda()

    xy, frac, indices = upload(coords), upload(fraction), upload(mask_idx)
    shape = tuple(indices.shape)
    count = indices.numel()

    def render(image, mask):
        if (image.shape != (height, width, 3) or mask.shape != (mh, mw)
                or image.dtype != np.uint8 or mask.dtype != np.uint8):
            raise ValueError("CUDA projection source geometry or dtype mismatch")
        rgb = torch.from_numpy(np.ascontiguousarray(image)).cuda()
        moving = torch.from_numpy(np.ascontiguousarray(mask)).cuda()
        output = torch.empty((*shape, 3), device="cuda", dtype=torch.uint8)
        static = torch.empty(shape, device="cuda", dtype=torch.uint8)
        _remap[(triton.cdiv(count, 256),)](
            rgb, moving, xy, frac, indices, output, static, count, width, height, 256
        )
        return output.cpu().numpy(), static.cpu().numpy()

    return render
