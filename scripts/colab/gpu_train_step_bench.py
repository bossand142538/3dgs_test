"""Time paired native GS rasterization, backward and Adam on real, fixed model weights."""

import argparse
import math
import statistics
from pathlib import Path

import numpy as np
import torch
from compare_local_008 import load_splats
from gpu_train_bench import fingerprint
from gpu_train_runtime import select_losses, verified_profile
from large_train import params_from, render_train
from train import masked_ssim, write_json
from train_data import capture, load_rgba, load_scene


def read_model(path):
    if path.suffix.lower() == ".ply":
        return load_splats(path)
    state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    model = state["model"]
    return model, math.isqrt(model["shN"].shape[1] + 1) - 1


def camera_pair(data, size):
    views, _, _, _ = load_scene(data, size, None)
    eligible = [v for v in views if capture(v)[0] % 13 != 7]
    photos = []
    for heading, fraction in [("a_mid", 0.30), ("b_mid", 0.70)]:
        candidates = [v for v in eligible if capture(v)[1] == heading] or eligible
        if not candidates:
            raise ValueError("No eligible registered camera")
        selected = candidates[int((len(candidates) - 1) * fraction)]
        data4 = load_rgba(data, selected, size)
        if data4[..., 3].mean() < 1:
            raise ValueError(
                f"Selected camera has an empty mask: {selected.image_name}"
            )
        rgba = torch.as_tensor(data4, device="cuda")[None].float().div_(255)
        pose = torch.as_tensor(selected.matrix, device="cuda")
        k = torch.as_tensor(selected.intrinsics, device="cuda")
        dim = (
            size if not photos or size < 640 else max(512, int(size * 0.72) // 16 * 16)
        )
        offset = (size - dim) // 2
        k[:2, 2] -= offset
        rgba = rgba[:, offset : offset + dim, offset : offset + dim]
        photos.append((selected.image_name, dim, pose, k, rgba[..., :3], rgba[..., 3:]))
    return photos


def run(args):
    profile = verified_profile(args.profile)
    fallback, selected = select_losses(profile, coarse=False)
    sizes = {
        int(k.split(":")[0]) for k in profile.get("ssim_shapes", []) if k.endswith(":0")
    }
    if not sizes:
        raise ValueError("The current GPU profile has no enabled native loss shape")
    shots = camera_pair(args.data, args.native_size)
    if not any(shot[1] in sizes for shot in shots):
        raise ValueError(
            "Measured image sizes have no qualifying kernel in the profile"
        )
    weights, degree = read_model(args.model)
    splats = params_from(weights)
    del weights
    exposure = torch.nn.Parameter(torch.zeros((2, 6), device="cuda"))
    # LR zero holds the scene fixed across paired trials. Adam still updates its states.
    opts = [
        torch.optim.Adam([p], lr=0.0, eps=1e-15, fused=True) for p in splats.values()
    ]
    opts.append(torch.optim.Adam([exposure], lr=0.0, fused=True))
    opt_shapes = [shot[1] for shot in shots if shot[1] in sizes]

    def step(shot, label):
        _, dim, pose, k, target, mask = shot
        pred, info = render_train(splats, pose, k, dim, degree, coarse=False)
        response = ((exposure[0] + exposure[1]) * 0.5).tanh()
        pred = pred * (0.10 * response[:3]).exp() + 0.025 * response[3:]
        loss_fn = {
            "legacy": masked_ssim,
            "reference": fallback,
            "optimized": selected.get(dim, fallback),
        }[label]
        l1 = ((pred - target).abs() * mask).mean() / mask.mean().clamp_min(1e-8)
        loss = 0.8 * l1 + 0.2 * (1 - loss_fn(pred, target, mask))
        loss = (
            loss
            + 0.015 * response.square().mean()
            + 0.002 * (exposure[0] - exposure[1]).square().mean()
        )
        # Absolute gradients required for density control are calculated by gsplat.
        info["means2d"].retain_grad()
        loss.backward()
        for opt in opts:
            opt.step()
            opt.zero_grad(set_to_none=True)
        return loss.detach()

    stats = {
        label: []
        for label in (
            ("legacy", "reference", "optimized")
            if fallback != masked_ssim
            else ("legacy", "optimized")
        )
    }
    warmup = {label: [float(step(shot, label)) for shot in shots] for label in stats}
    loss_error = max(
        np.abs(np.asarray(losses) - warmup["optimized"]).max()
        for losses in warmup.values()
    )
    if not math.isfinite(loss_error) or loss_error > 0.0005:
        raise ValueError(f"Paired rendered losses differed by {loss_error}")
    for i in range(args.pairs):
        for label in list(stats)[:: 1 if i % 2 == 0 else -1]:
            start, end = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            start.record()
            for shot in shots:
                step(shot, label)
            end.record()
            end.synchronize()
            stats[label].append(start.elapsed_time(end) / len(shots))
    ms = {k: statistics.median(v) for k, v in stats.items()}
    result = {
        **fingerprint(),
        "model": args.model.name,
        "splats": len(splats["means"]),
        "views": [s[0] for s in shots],
        "render_sizes": [s[1] for s in shots],
        "optimized_sizes": opt_shapes,
        "degree": degree,
        "objective": profile.get("objective"),
        "methods": profile.get("methods"),
        "loss_max_abs_error": float(loss_error),
        "samples_ms_per_step": stats,
        "median_ms_per_step": ms,
        "median_steps_per_second": {k: 1000 / v for k, v in ms.items()},
        "speedup": ms["legacy"] / ms["optimized"],
        "speedup_vs_reference": ms.get("reference", ms["legacy"]) / ms["optimized"],
        "paired_speedups": [a / b for a, b in zip(stats["legacy"], stats["optimized"])],
        "scope": "Paired native full/crop steps on two fixed real cameras, with identical resident targets, GS rendering, photometric loss, backward and Adam. LR=0 to keep weights constant. Excludes growth, pruning, decoding and checkpoint I/O. Other processes can affect elapsed times.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, result)
    print(args.out.read_text(), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument(
        "--model",
        type=Path,
        required=True,
        help="Scene PLY or latest.pt in this camera block's coordinates",
    )
    cli.add_argument("--profile", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--native-size", type=int, default=1152)
    cli.add_argument("--pairs", type=int, default=3)
    args = cli.parse_args()
    if args.pairs < 1:
        cli.error("--pairs must be positive")
    run(args)
