"""Refine a completed X4 CUDA checkpoint at native image resolution."""

import argparse
import hashlib
import json
import math
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

from train import Targets, evaluate, export_ply, make_preview, masked_ssim, render, write_json
from train_data import capture, load_rgba, load_scene


def original_split(views, split, quality):
    by_name = {view.image_name: view for view in views}
    held = set(split["withheld"])
    hold_times = set(split["holdout_capture_indices"])
    if {v.image_name for v in views if capture(v)[0] in hold_times} != held:
        raise ValueError("Registered cameras differ from the base holdout")
    scored = split["scored"]
    if scored != [r["name"] for r in quality["evaluations"]] or not set(scored) <= held:
        raise ValueError("Scored views differ between the base split and quality report")
    excluded = held | set(split["fully_masked_views"])
    train = [v for v in views if v.image_name not in excluded]
    if len(train) != split["train_views"] or not train or not scored:
        raise ValueError("Training/evaluation views differ from the base run")
    # Targets uses dense indices for its tensor; the held-out views retain
    # their original indices for matching comparison filenames.
    return [replace(v, index=i) for i, v in enumerate(train)], [by_name[n] for n in scored]


class EvaluationTargets:
    def __init__(self, data, views, size):
        self.images = {v.image_name: torch.from_numpy(load_rgba(data, v, size)) for v in views}
        self.fractions = {
            name: float(torch.count_nonzero(rgba[..., 3])) / (size * size)
            for name, rgba in self.images.items()
        }

    def get(self, view):
        rgba = self.images[view.image_name].to(device="cuda", dtype=torch.float32).div_(255)
        return rgba[None, ..., :3], rgba[None, ..., 3:4]


def refine(args):
    if args.base.resolve() == args.out.resolve():
        raise ValueError("--out must be separate from the base result")
    if args.steps < 1 or args.capture_fps <= 0 or not torch.cuda.is_available():
        raise ValueError("A CUDA runtime, positive step count and positive capture rate are required")
    split = json.loads((args.base / "split.json").read_text())
    base = json.loads((args.base / "quality.json").read_text())
    eval_size = int(base["size"])
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    base_steps = int(checkpoint["step"])
    if (base_steps != base["steps"] or checkpoint["signature"]["size"] != eval_size
            or len(checkpoint["splats"]["means"]) != base["gaussian_count"]):
        raise ValueError("Checkpoint is inconsistent with the completed base result")

    eval_views, _, _, _ = load_scene(args.data, eval_size, None)
    train, val = original_split(eval_views, split, base)
    with Image.open(args.data / "images" / train[0].image_name) as image:
        native, height = image.size
    if native != height or native != 1152:
        raise ValueError(f"Expected native 1152-square X4 targets, got {native}x{height}")
    args.out.mkdir(parents=True, exist_ok=True)
    eval_args = SimpleNamespace(size=eval_size, out=args.out, capture_fps=args.capture_fps)
    device = torch.device("cuda")
    splats = torch.nn.ParameterDict({
        key: torch.nn.Parameter(value.to(device)) for key, value in checkpoint["splats"].items()
    })
    del checkpoint
    degree = int(math.isqrt(splats["shN"].shape[1] + 1)) - 1
    matrices = torch.from_numpy(np.stack([v.matrix for v in eval_views])).to(device)
    intrinsics = torch.from_numpy(np.stack([v.intrinsics for v in eval_views])).to(device)
    eval_targets = EvaluationTargets(args.data, val, eval_size)
    # Comparing all views catches swapped checkpoints, source files or masks.
    with tempfile.TemporaryDirectory() as tmp:
        before = evaluate(splats, val, eval_targets, matrices, intrinsics,
                          SimpleNamespace(size=eval_size, out=Path(tmp)), degree)
    metric_names = ("final_psnr", "final_ssim")
    for measured, expected in zip(before, base["evaluations"]):
        if not all(np.isclose(measured[k], expected[k], atol=t, rtol=0)
                   for k, t in zip(metric_names, (0.01, 0.0005))):
            raise ValueError(f"Base re-render differs for {measured['name']}: {measured} vs {expected}")
    print(f"Reproduced all {len(val)} base views at {eval_size}px. Preparing {len(train)} train views at {native}px.", flush=True)
    targets = Targets(args.data, train, native, hashlib.sha256())
    if any(f <= 0 for f in targets.fractions.values()):
        raise ValueError("At least one training mask has no valid native pixels")
    train_mat = torch.from_numpy(np.stack([v.matrix for v in train])).to(device)
    native_k = np.stack([v.intrinsics for v in train])
    native_k[:, :2] *= native / eval_size
    train_k = torch.from_numpy(native_k).to(device)
    rates = {"means": 6e-6 * base["scene_scale"], "scales": .001, "quats": .00025,
             "opacities": .006, "sh0": .0011, "shN": .000065}
    optimizer = torch.optim.Adam([{"params": [param], "lr": rates[key], "name": key}
                                  for key, param in splats.items()], eps=1e-15, fused=True)
    start = time.monotonic()
    for i in range(args.steps):
        epoch, offset = divmod(i, len(train))
        if offset == 0:
            order = np.random.default_rng(8173 + epoch).permutation(len(train))
        v = train[order[offset]]
        gt, mask = targets.get(v)
        pred, _ = render(splats, train_mat[v.index], train_k[v.index], native, native, degree)
        l1 = ((pred - gt).abs() * mask).mean() / targets.fractions[v.image_name]
        loss = .8 * l1 + .2 * (1 - masked_ssim(pred, gt, mask, half_size=False))
        loss.backward()
        for group in optimizer.param_groups:
            group["lr"] = rates[group["name"]] * .25 ** (i / max(args.steps - 1, 1))
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if i == 0 or (i + 1) % 250 == 0 or i + 1 == args.steps:
            value = loss.item()
            if not math.isfinite(value):
                raise ValueError(f"Nonfinite detail loss at step {i + 1}")
            print(f"Detail {i + 1}/{args.steps}, loss {value:.5f}, {time.monotonic()-start:.1f}s", flush=True)
    torch.cuda.synchronize()
    elapsed = time.monotonic() - start
    del targets, optimizer, gt, mask, pred, loss, l1
    rows = evaluate(splats, val, eval_targets, matrices, intrinsics, eval_args, degree)
    metrics = {k: float(np.mean([row[k] for row in rows])) for k in metric_names}
    metadata = dict(steps=base_steps + args.steps, base_steps=base_steps,
                    detail_steps=args.steps, training_size=native, eval_size=eval_size)
    write_json(args.out / "split.json", {**split, **metadata})
    report = {**base, **metadata, "device": torch.cuda.get_device_name(),
              "training_seconds": base["training_seconds"] + elapsed,
              "detail_training_seconds": elapsed, "base_metrics": base["metrics"],
              "metrics": metrics, "evaluations": rows}
    # A provisional report lets the caller see the holdout results during video export.
    report.pop("preview", None)
    write_json(args.out / "quality.json", report)
    print(json.dumps({"base": base["metrics"], "detail": metrics}), flush=True)
    export_ply(splats, degree, args.out / "scene.ply")
    report["preview"] = make_preview(splats, eval_views, eval_args, degree)
    write_json(args.out / "quality.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for path in ("data", "base", "checkpoint", "out"):
        p.add_argument("--" + path, required=True, type=Path)
    p.add_argument("--steps", default=3200, type=int)
    p.add_argument("--capture-fps", default=3, type=float)
    refine(p.parse_args())
