"""Benchmark the SSIM training computation on this GPU; no training weights are modified."""

import argparse
import json
import math
import statistics
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from gpu_train_conv import masked_ssim_reference
from gpu_train_runtime import METHODS, MODES, fingerprint
from gpu_train_ssim import kernels
from PIL import Image
from train import masked_ssim, write_json


def inputs(size, mode, seed, data=None, odd=False):
    h = size
    w = size + 14 if odd else size
    gen = torch.Generator(device="cuda").manual_seed(seed)
    if data:
        files = sorted((data / "images").glob("*/*.jpg"))
        if not files:
            raise ValueError("No projected JPGs in --data")
        path = files[int(seed * 7919) % len(files)]
        with Image.open(path) as im:
            ref = np.array(im.convert("RGB").resize((w, h), Image.Resampling.LANCZOS))
        target = torch.from_numpy(ref).cuda().float()[None] / 255
        with Image.open(
            data / "masks" / (str(path.relative_to(data / "images")) + ".png")
        ) as im:
            m = (
                np.array(im.convert("L").resize((w, h), Image.Resampling.NEAREST))
                >= 128
            )
        mask = torch.from_numpy(m).cuda()[None, ..., None].float()
    else:
        target = torch.rand((1, h, w, 3), device="cuda", generator=gen)
        mask = (torch.rand((1, h, w, 1), device="cuda", generator=gen) > 0.2).float()
    if mode == "bright":
        target = target * 0.025 + 0.89
    pred = target.roll(1, 2) * 0.94 + 0.04 * torch.rand(
        target.shape, device="cuda", generator=gen
    )
    if mode == "all":
        mask.fill_(1)
    elif mode == "empty":
        mask.zero_()
    elif mode == "tiny":
        mask.zero_()
        mask[:, h // 2 : h // 2 + 2, w // 2 : w // 2 + 3] = 1
    elif mode == "edge":
        mask[:, : h // 4] = 0
        mask[:, :, w // 3 : w // 2] = 0
    elif mode == "bright":
        mask.fill_(1)
    return pred.detach().requires_grad_(True), target, mask


def loss_grad(fn, p, t, m, half):
    loss = fn(p, t, m, half_size=half)
    return loss.detach(), torch.autograd.grad(loss, p)[0].detach()


def parity(reference, candidate, m):
    a, ga = reference
    b, gb = candidate
    a, ga = a.to(b.device), ga.to(gb.device)
    diff = gb - ga
    delta = float((a - b).abs())
    rel = float(diff.norm() / ga.norm().clamp_min(1e-7))
    peak = float(diff.abs().max())
    ratio = float(diff.abs().max() / ga.abs().max().clamp_min(1e-8))
    masked_peak = float(torch.where(m.bool(), 0.0, gb).abs().max())
    ok = bool(
        torch.isfinite(b)
        and torch.isfinite(gb).all()
        and delta <= 5e-4
        and (rel <= 0.003 or peak <= 2e-8)
        and (ratio <= 0.012 or peak <= 2e-8)
        and masked_peak == 0.0
    )
    values = {
        "passed": ok,
        "value_abs_error": delta,
        "gradient_relative_l2": rel,
        "gradient_max_abs_error": peak,
        "gradient_relative_peak": ratio,
        "excluded_gradient_max": masked_peak,
        "valid_fraction": float(m.mean()),
    }
    return {k: v if math.isfinite(v) else None for k, v in values.items()}


def finite_difference(pred, target, mask, half, gradient):
    # Float64 symmetric perturbations use a single 11x11 spatial box. This is
    # independent of both the CUDA kernel and the reference's separable backward.
    x, y, m = [v.detach().double().cpu() for v in (pred, target, mask)]
    g = gradient.detach().double().cpu()
    direction = g / g.abs().max().clamp_min(1e-12)
    baseline = x

    def score(v):
        xx = torch.where(m.bool(), v, baseline).permute(0, 3, 1, 2).contiguous()
        yy = torch.where(m.bool(), y, baseline).permute(0, 3, 1, 2).contiguous()
        if half:
            xx, yy = F.avg_pool2d(xx, 2), F.avg_pool2d(yy, 2)
        moments = torch.cat((xx, yy, xx.square(), yy.square(), xx * yy), 1)
        mx, my, x2, y2, xy = F.avg_pool2d(moments, 11, 1, 5).chunk(5, 1)
        a = 2 * mx * my + 0.0001
        b = 2 * (xy - mx * my) + 0.0009
        c = mx.square() + my.square() + 0.0001
        d = x2 - mx.square() + y2 - my.square() + 0.0009
        return 1 - (1 - (a * b / (c * d).clamp_min(1e-12)).mean()) / m.mean().clamp_min(
            1e-8
        )

    eps = 2e-5
    slope = float((score(x + eps * direction) - score(x - eps * direction)) / (2 * eps))
    analytic = float((g * direction).sum())
    delta = abs(slope - analytic)
    rel = delta / max(abs(slope), 1e-10)
    ok = math.isfinite(rel) and (rel <= 0.002 or delta <= 2e-6)
    return {
        "passed": ok,
        "slope": slope if math.isfinite(slope) else None,
        "gradient_projection": analytic if math.isfinite(analytic) else None,
        "relative_error": rel if math.isfinite(rel) else None,
    }


def timed(call, repeats):
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    for _ in range(repeats):
        call()
    end.record()
    end.synchronize()
    return begin.elapsed_time(end) / repeats


def timings(fns, repeats):
    for f in fns.values():
        f()
    torch.cuda.synchronize()
    samples = {k: [] for k in fns}
    for i in range(3):
        for k in list(fns)[:: 1 if i % 2 == 0 else -1]:
            samples[k].append(timed(fns[k], repeats))
    return {k: statistics.median(v) for k, v in samples.items()}, samples


def run_ssim(args, report):
    ref = masked_ssim_reference if args.ssim_objective == "centered" else masked_ssim
    report["objective"] = args.ssim_objective
    candidates = dict(METHODS)
    start = time.monotonic()
    try:
        kernels(torch.device("cuda", torch.cuda.current_device()))
    except (OSError, RuntimeError, ImportError) as exc:
        report["kernel_error"] = str(exc)
        del candidates["fused"]
    report["compile_seconds"] = time.monotonic() - start
    report["checks"] = {k: {} for k in candidates}
    report["reference_vs_cpu"] = {}
    report["legacy_vs_cpu"] = {}
    report["reference_finite_difference"] = {}
    for half in (False, True):
        for i, mode in enumerate(MODES):
            p, t, m = inputs(93, mode, 11 + i, args.data, True)
            key = f"{mode}-half{int(half)}"
            ref_result = loss_grad(ref, p, t, m, half)
            cpu_result = loss_grad(
                masked_ssim, p.detach().cpu().requires_grad_(), t.cpu(), m.cpu(), half
            )
            report["reference_vs_cpu"][key] = parity(cpu_result, ref_result, m)
            report["reference_finite_difference"][key] = finite_difference(
                p, t, m, half, ref_result[1]
            )
            legacy = (
                loss_grad(masked_ssim, p, t, m, half)
                if ref != masked_ssim
                else ref_result
            )
            report["legacy_vs_cpu"][key] = parity(cpu_result, legacy, m)
            for name, fn in list(candidates.items()):
                try:
                    report["checks"][name][key] = parity(
                        ref_result, loss_grad(fn, p, t, m, half), m
                    )
                except (OSError, RuntimeError) as exc:
                    report["checks"][name][key] = {"passed": False, "error": str(exc)}
                    del candidates[name]
    safe = {
        k for k in candidates if all(c["passed"] for c in report["checks"][k].values())
    }
    if args.ssim_objective == "centered" and not all(
        c["passed"]
        for test in ("reference_vs_cpu", "reference_finite_difference")
        for c in report[test].values()
    ):
        safe.clear()
    shape_list = [
        (args.coarse_size, True),
        (args.native_size, False),
        (max(512, int(args.native_size * 0.72) // 16 * 16), False),
    ]
    for size, half in dict.fromkeys(shape_list):
        key = f"{size}:{int(half)}"
        p, t, m = inputs(size, "edge", 2026, args.data)
        ref_result = loss_grad(ref, p, t, m, half)
        checks = {
            k: parity(ref_result, loss_grad(fn, p, t, m, half), m)
            for k, fn in candidates.items()
        }
        # One ULP in a rounded spatial mean can exceed the loss tolerance
        # after dividing by the valid fraction of a nearly empty native crop.
        sparse = torch.zeros_like(m)
        sparse[:, size // 2, size // 2] = 1
        ref_sparse = loss_grad(ref, p, t, sparse, half)
        sparse_checks = {
            k: parity(ref_sparse, loss_grad(fn, p, t, sparse, half), sparse)
            for k, fn in candidates.items()
        }
        functions = {"original": partial(loss_grad, masked_ssim, p, t, m, half)}
        if args.ssim_objective == "centered":
            functions["reference"] = partial(loss_grad, ref, p, t, m, half)
        functions.update(
            {k: partial(loss_grad, fn, p, t, m, half) for k, fn in candidates.items()}
        )
        ms, samples = timings(functions, args.repeats)
        references = tuple(key for key in ("original", "reference") if key in ms)
        gains = {k: min(ms[base] / ms[k] for base in references) for k in candidates}
        fastest = sorted(
            k
            for k in safe
            if checks[k]["passed"]
            and sparse_checks[k]["passed"]
            and gains[k] >= 1.10
            and all(
                min(a / b for a, b in zip(samples[base], samples[k])) >= 1.02
                for base in references
            )
        )
        method = min(fastest, key=lambda k: ms[k]) if fastest else None
        report["shapes"][key] = {
            "method": method,
            "passed": checks[method] if method else {"passed": False},
            "candidate_checks": checks,
            "one_pixel_checks": sparse_checks,
            "timing_ms": ms,
            "samples_ms": samples,
            "speedup": gains.get(method, 0),
            "enabled": method is not None,
        }
    report["enabled"] = any(v["enabled"] for v in report["shapes"].values())


def run_cache(size, repeats):
    src = torch.randint(0, 256, (size, size, 4), dtype=torch.uint8, device="cpu")
    gpu = src.cuda()

    def host():
        return src.to("cuda", dtype=torch.float32).div_(255)

    def resident():
        return gpu.to(dtype=torch.float32).div_(255)

    same = torch.equal(host(), resident())
    transfers, _ = timings({"host": host, "resident": resident}, repeats)
    return {
        "exact": same,
        "timing_ms": transfers,
        "enabled": same and transfers["host"] > transfers["resident"] * 1.10,
    }


def run(args):
    report = {
        "enabled": False,
        "shapes": {},
        "cache": {},
        "scope": "Microbenchmark of loss forward+backward and target transfer. Concurrent training may add timing noise.",
    }
    errors = (OSError, RuntimeError, ValueError, ImportError)
    if torch.cuda.is_available():
        report.update(fingerprint())
        try:
            run_ssim(args, report)
        except errors as exc:
            report["error"] = str(exc)
            for shape in report["shapes"].values():
                shape["enabled"] = False
            report["enabled"] = False
        for size in dict.fromkeys((args.coarse_size, args.native_size)):
            try:
                report["cache"][str(size)] = run_cache(size, args.repeats)
            except errors as exc:
                report["cache"][str(size)] = {
                    "enabled": False,
                    "exact": False,
                    "error": str(exc),
                }
    else:
        report["error"] = "CUDA unavailable"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, report)
    print(
        json.dumps(
            {
                k: report[k]
                for k in (
                    "gpu",
                    "enabled",
                    "compile_seconds",
                    "error",
                    "shapes",
                    "cache",
                )
                if k in report
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--data", type=Path)
    a.add_argument("--ssim-objective", choices=("legacy", "centered"), default="legacy")
    a.add_argument("--native-size", type=int, default=1152)
    a.add_argument("--coarse-size", type=int, default=768)
    a.add_argument("--repeats", type=int, default=2)
    args = a.parse_args()
    if min(args.native_size, args.coarse_size) < 32 or args.repeats < 1:
        a.error("Sizes must be >=32 and repetitions positive")
    run(args)
