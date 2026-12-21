"""Optional small CUDA diagnosis of masked SSIM gradients against independent CPU/tensor arithmetic."""

import torch
from gpu_train_ssim import kernels, masked_ssim_cuda
from torch.nn import functional as F
from train import masked_ssim


def rel(x, y):
    return float((x - y).norm() / y.norm().clamp_min(1e-12))


def compare(a, b):
    a, b = a.contiguous().flatten(), b.contiguous().flatten()
    return {
        "rel": rel(a, b),
        "dot": float(a.dot(b) / b.dot(b)),
        "cos": float(F.cosine_similarity(a, b, dim=0)),
        "norm": float(a.norm()),
        "first": a[:5].tolist(),
    }


def diag():
    torch.manual_seed(9384)
    h, w = 35, 48
    x0 = torch.rand(1, h, w, 3)
    y0 = torch.rand_like(x0)
    mask0 = torch.ones_like(x0[..., :1])
    x = x0.cuda().requires_grad_()
    y = y0.cuda()
    m = mask0.cuda()
    n = x.numel()
    xp = x0.requires_grad_()
    loss = masked_ssim(xp, y0, mask0)
    gcpu = torch.autograd.grad(loss, xp)[0].cuda()
    flag, p = masked_ssim(x, y, m), masked_ssim_cuda(x, y, m)
    gref = torch.autograd.grad(flag, x)[0]
    gf = torch.autograd.grad(p, x)[0]
    source = kernels(x.device)
    score = torch.empty_like(x)
    coeff = torch.empty((3, *x.shape), device=x.device)
    source.launch("box_fwd", [x, y, h, w, score, coeff], h, w)
    up = torch.ones((), device=x.device)
    gb = torch.empty_like(x)
    source.launch("box_bwd", [x, y, coeff, up, h, w, gb], h, w)

    def box(a):
        v = a.permute(0, 3, 1, 2).contiguous()
        v = F.avg_pool2d(v, (1, 11), 1, (0, 5))
        return F.avg_pool2d(v, (11, 1), 1, (5, 0)).permute(0, 2, 3, 1)

    xx = x.detach()
    mx, my, x2, y2, xy = map(box, [xx, y, xx * xx, y * y, xx * y])
    a = 2 * mx * my + 0.0001
    b = 2 * (xy - mx * my) + 0.0009
    c = mx * mx + my * my + 0.0001
    d = x2 - mx * mx + y2 - my * my + 0.0009
    den = c * d
    s = a * b / den
    da = b / den
    db = a / den
    tmp = -s / den
    dc = tmp * d
    dd = tmp * c
    vals = [2 * (my * (da - db) + mx * (dc - dd)), dd, 2 * db]
    manual = (box(vals[0]) + 2 * xx * box(vals[1]) + y * box(vals[2])) / n
    print(
        "strides",
        x.stride(),
        y.stride(),
        gref.stride(),
        gf.stride(),
        "score",
        float(flag),
        float(p),
    )
    print("CPU vs GPU torch autograd", compare(gref, gcpu))
    print("Manually pooled torch analytic vs CPU autograd", compare(manual, gcpu))
    print("Custom complete grad vs CPU autograd", compare(gf, gcpu))
    print("Raw CUDA bwd vs manual", compare(gb, manual))
    print("Custom grad vs raw CUDA", compare(gf, gb))
    print("Fwd per pixel vs torch", compare(score, s))
    for i, v in enumerate(vals):
        print("Coeff", i, compare(coeff[i], v))
    for label, v in [
        ("cpu", gcpu),
        ("manual", manual),
        ("kernel", gf),
        ("reftorch", gref),
    ]:
        print(label, v[0, 16:19, 20:23, 0].tolist())


if __name__ == "__main__":
    diag()
