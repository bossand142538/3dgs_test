"""Train one overlapping block of a calibrated Insta360 trajectory on CUDA."""

import argparse
import hashlib
import json
import math
import os
import subprocess
import tempfile
import time
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from large_train_data import (
    block_input,
    choose_stage,
    exposure_indices,
    image_identity,
    split_block,
)
from PIL import Image
from train import (
    Targets,
    evaluate,
    export_ply,
    initialize,
    make_preview,
    masked_ssim,
    pixels,
    render,
    write_json,
)
from train_data import capture, load_scene
from train_detail import EvaluationTargets


def render_train(splats, pose, k, dim, degree, coarse, near_plane=0.001, depth=False):
    from gsplat import rasterization

    rendered, alpha, info = rasterization(
        means=splats["means"],
        quats=splats["quats"],
        scales=splats["scales"].exp(),
        opacities=splats["opacities"].sigmoid(),
        colors=torch.cat([splats["sh0"], splats["shN"]], 1),
        viewmats=pose[None],
        Ks=k[None],
        width=dim,
        height=dim,
        sh_degree=degree,
        packed=True,
        absgrad=True,
        rasterize_mode="antialiased" if coarse else "classic",
        near_plane=near_plane,
        far_plane=1e8,
        render_mode="RGB+ED" if depth else "RGB",
    )
    if depth:
        info["expected_depth"] = rendered[..., 3:4]
        info["alpha"] = alpha
    return rendered[..., :3], info


def capped_strategy(settings, cap):
    from large_sanitize import finite_split_opacity_
    from gsplat.strategy import DefaultStrategy

    class BoundedAbsGS(DefaultStrategy):
        # gsplat 1.5.3 duplicates or splits once per point, each operation adds one net splat.
        def _grow_gs(self, params, optimizers, state, step):
            room = cap - len(params["means"])
            if room <= 0:
                return 0, 0
            threshold = self.grow_grad2d
            try:
                if room < len(params["means"]):
                    score = state["grad2d"] / state["count"].clamp_min(1)
                    kth = torch.kthvalue(score, len(score) - room).values.item()
                    self.grow_grad2d = max(threshold, kth)
                duplicates, splits = super()._grow_gs(params, optimizers, state, step)
                if splits and self.revised_opacity:
                    finite_split_opacity_(params["opacities"])
                return duplicates, splits
            finally:
                self.grow_grad2d = threshold

    return BoundedAbsGS(**settings)


def save(path, value):
    temp = path.with_suffix(".partial.pt")
    torch.save(value, temp)
    temp.replace(path)


def params_from(state):
    return torch.nn.ParameterDict(
        {
            k: torch.nn.Parameter(torch.as_tensor(v, device="cuda"))
            for k, v in state.items()
        }
    )


@torch.no_grad()
def preview(splats, views, args, degree, eval_size):
    try:
        return make_preview(splats, views, args, degree)
    except ValueError as exc:
        if str(exc) != "No continuous camera path for the preview":
            raise
    # Preserve a disconnected short fragment as a stationary render of a real pose.
    view = next((v for v in views if capture(v)[1] == "a_mid"), views[0])
    size = min(eval_size, 960) // 2 * 2
    k = view.intrinsics.copy()
    k[:2] *= size / eval_size
    rgb, _ = render(
        splats,
        torch.from_numpy(view.matrix).cuda(),
        torch.from_numpy(k).cuda(),
        size,
        size,
        degree,
    )
    with tempfile.TemporaryDirectory() as tmp:
        frame = Path(tmp) / "pose.png"
        Image.fromarray(pixels(rgb)).save(frame)
        part = args.out / "preview.partial.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-y",
                "-loop",
                "1",
                "-i",
                str(frame),
                "-t",
                "1",
                "-r",
                "24",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(part),
            ],
            check=True,
        )
        part.replace(args.out / "preview.mp4")
    return {
        "file": "preview.mp4",
        "mode": "stationary registered pose",
        "view": view.image_name,
        "fps": 24,
        "frames": 24,
    }


def stage_train(
    data,
    train_views,
    splats,
    exposure,
    scene_scale,
    stage,
    config,
    directory,
    signature,
    resume,
    guard=None,
):
    dtype = torch.float32
    coarse = stage == "coarse"
    steps = config["coarse_steps"] if coarse else config["native_steps"]
    if resume is not None and resume["stage"] == stage and resume["iteration"] == steps:
        elapsed = float(resume["seconds"])
        resume.clear()
        print(f"{stage} checkpoint completed {steps} steps; continuing with evaluation", flush=True)
        return elapsed
    size = config["coarse_size"] if coarse else config["native_size"]
    factor = 1.0 if coarse else 0.32
    rates = {
        "means": 0.00016 * scene_scale * factor,
        "scales": 0.005 * factor,
        "quats": 0.001 * factor,
        "opacities": 0.05 * factor,
        "sh0": 0.0025 * factor,
        "shN": 0.000125 * factor,
    }
    opts = {
        k: torch.optim.Adam([p], lr=rates[k], eps=1e-15, fused=True)
        for k, p in splats.items()
    }
    appearance_opt = torch.optim.Adam([exposure], lr=0.002 * factor, fused=True)
    cap = (
        config["max_splats"]
        if not coarse
        else max(len(splats["means"]), int(config["max_splats"] * 0.63))
    )
    strategy = capped_strategy(
        {
            "absgrad": True,
            "grow_grad2d": 0.0008 if coarse else 0.00055,
            "refine_start_iter": min(300, max(5, steps // 20)),
            "refine_stop_iter": round(steps * (0.80 if coarse else 0.69)),
            "reset_every": max(1500, steps // 2) if coarse else steps + 1,
            "revised_opacity": True,
        },
        cap,
    )
    strategy.check_sanity(splats, opts)
    state = strategy.initialize_state(scene_scale=scene_scale)
    completed, elapsed = 0, 0.0
    if resume:
        completed = resume["iteration"]
        elapsed = resume["seconds"]
        for k, opt in opts.items():
            opt.load_state_dict(resume["opts"][k])
        appearance_opt.load_state_dict(resume["appearance_opt"])
        state = {
            k: v.cuda() if torch.is_tensor(v) else v
            for k, v in resume["strategy"].items()
        }
        torch.cuda.set_rng_state(resume["cuda_rng"])
    # Free the loaded CPU model/optimizer copies before allocating an image cache.
    if resume is not None:
        resume.clear()
    if completed == steps:
        return float(elapsed)
    # The previous helper indexes storage using the View.index field.
    dense = [replace(v, index=i) for i, v in enumerate(train_views)]
    guide = None
    if guard is not None:
        from large_depth import SparseDepthGuide
        guide = SparseDepthGuide(data, dense, size)
        guard.report.setdefault("depth_supervision", {})[stage] = guide.metadata
        print(f"{stage} training depth: {guide.metadata}", flush=True)
    acceleration = config.get("gpu_acceleration", {})
    if size in acceleration.get("cache_sizes", []):
        from gpu_train_runtime import GPUFirstTargets
        targets = GPUFirstTargets(data, dense, size, hashlib.sha256(), cap=config["max_splats"])
    else:
        targets = Targets(data, dense, size, hashlib.sha256())
    prefetch = getattr(targets, "prefetch", None)
    reference_loss, loss_for_size = masked_ssim, {}
    if acceleration:
        from gpu_train_runtime import select_losses
        reference_loss, loss_for_size = select_losses(acceleration, coarse)
    ks = np.stack([v.intrinsics for v in dense])
    ks[:, :2] *= size / config["eval_size"]
    ks = torch.from_numpy(ks).cuda()
    poses = torch.from_numpy(np.stack([v.matrix for v in dense])).cuda()
    left, weight, _ = exposure_indices(dense)
    app_left = torch.as_tensor(left, device="cuda")
    app_weight = torch.as_tensor(weight, device="cuda", dtype=dtype)
    start = time.monotonic()
    for i in range(completed, steps):
        epoch, offset = divmod(i, len(dense))
        if i == completed or offset == 0:
            order = np.random.default_rng(
                (1451 if coarse else 1951) + epoch
            ).permutation(len(dense))
        j = int(order[offset])
        view = dense[j]
        target, mask = targets.get(view)
        if prefetch and offset + 1 < len(order):
            prefetch(dense[int(order[offset + 1])])
        k = ks[j]
        # Alternate complete images with native-resolution crops. Both use full pixel frequency.
        dim = size
        x, y = 0, 0
        if not coarse and i % 2 and size >= 640:
            dim = max(512, (int(size * 0.72) // 16) * 16)
            rng = np.random.default_rng(100003 + i)
            x, y = rng.integers(0, size - dim + 1, size=2)
            target, mask = (
                target[:, y : y + dim, x : x + dim],
                mask[:, y : y + dim, x : x + dim],
            )
            k = k.clone()
            k[0, 2] -= int(x)
            k[1, 2] -= int(y)
        degree = min(3, i // max(1, min(900, (steps - 1) // 3))) if coarse else 3
        pred, info = render_train(
            splats, poses[j], k, dim, degree, coarse,
            near_plane=guard.near_plane if guard is not None else 0.001,
            depth=guide is not None,
        )
        strategy.step_pre_backward(splats, opts, state, i, info)
        a = app_left[j]
        f = app_weight[j]
        response = ((1 - f) * exposure[a] + f * exposure[a + 1]).tanh()
        gain = 0.10 * response[:3]
        bias = 0.025 * response[3:]
        observed = pred * gain.exp() + bias
        l1 = ((observed - target).abs() * mask).mean() / mask.mean().clamp_min(1e-8)
        loss = 0.8 * l1 + 0.2 * (
            1 - loss_for_size.get(dim, reference_loss)(observed, target, mask, half_size=coarse)
        )
        loss = (
            loss
            + 0.015 * response.square().mean()
            + 0.002 * (exposure[a] - exposure[a + 1]).square().mean()
        )
        if guide is not None:
            depth_loss, _ = guide.loss(view, info["expected_depth"], info["alpha"], crop_xy=(int(x), int(y)), mask=mask)
            # Ramp in constraints as the initially sparse splats gain opacity.
            depth_weight = 0.06 * min(1.0, (i + 1) / 300) if coarse else 0.035
            loss = loss + depth_weight * depth_loss
        loss.backward()
        opts["means"].param_groups[0]["lr"] = rates["means"] * (
            0.12 if coarse else 0.04
        ) ** (i / max(1, steps - 1))
        for opt in (*opts.values(), appearance_opt):
            opt.step()
            opt.zero_grad(set_to_none=True)
        strategy.step_post_backward(splats, opts, state, i, info, packed=True)
        step = i + 1
        if guard is not None and (step % 200 == 0 or step == steps):
            guard.training_guard_(splats)
        if step == 1 or step % 500 == 0 or step == steps:
            measured = loss.item()
            if not math.isfinite(measured):
                raise ValueError(f"Nonfinite loss in {stage} at {step}")
            print(
                f"{stage}: {step}/{steps}, size {size}, loss {measured:.5f}, {len(splats['means']):,} splats",
                flush=True,
            )
        if step % config["checkpoint_every"] == 0 or step == steps:
            save(
                directory / "latest.pt",
                {
                    "signature": signature,
                    "stage": stage,
                    "iteration": step,
                    "model": splats.state_dict(),
                    "exposure": exposure.detach(),
                    "opts": {k: v.state_dict() for k, v in opts.items()},
                    "appearance_opt": appearance_opt.state_dict(),
                    "strategy": state,
                    "cuda_rng": torch.cuda.get_rng_state(),
                    "seconds": elapsed + time.monotonic() - start,
                },
            )
    torch.cuda.synchronize()
    return elapsed + time.monotonic() - start


def clear_camera_path(splats, guard):
    if guard is None:
        return splats
    keep = guard.export_mask(splats)
    if int(keep.sum()) < 4:
        raise ValueError("Too few Gaussians outside the camera path")
    if not keep.all():
        splats = params_from({name: values.detach()[keep] for name, values in splats.items()})
    return splats


def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError("A Colab CUDA runtime is required")
    data, seeds, core, rate = block_input(args.work, args.block)
    args.out.mkdir(parents=True, exist_ok=True)
    directory = args.checkpoint_dir or args.out / "checkpoints"
    directory.mkdir(parents=True, exist_ok=True)
    views, xyz, rgb, geom = load_scene(data, args.eval_size, seeds)
    invalid, images_digest = image_identity(data, views)
    train, val, held = split_block(views, core, invalid, args.eval_count)
    with Image.open(data / "images" / train[0].image_name) as photo:
        width, height = photo.size
    if width != height:
        raise ValueError("Expected square calibrated virtual-camera images")
    native_size = min(width, args.native_size) if args.native_size else width
    total_vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
    # Long park blocks have more camera views and fine foliage. Allow growth
    # proportional to their observed coverage, bounded by the available GPU.
    if args.block is None:
        capacity = (
            2_300_000
            if total_vram >= 35
            else 1_500_000
            if total_vram >= 20
            else 1_250_000
        )
    else:
        device_limit = (
            2_300_000
            if total_vram >= 35
            else 2_100_000
            if total_vram >= 20
            else 1_800_000
        )
        capacity = min(device_limit, max(1_250_000, 1200 * len(train)))
    persistent = directory / "latest.pt"
    previous = (
        torch.load(persistent, map_location="cpu", weights_only=True)
        if persistent.is_file()
        else None
    )
    # Preserve the original objective and growth cap when Colab assigns another GPU.
    original_cap = previous["signature"]["training"]["max_splats"] if previous else None
    cap = args.max_splats or original_cap or (capacity if total_vram >= 14 else 950_000)
    config = {
        "coarse_size": min(args.coarse_size, native_size),
        "native_size": native_size,
        "eval_size": args.eval_size,
        "coarse_steps": args.coarse_steps or max(5000, min(16000, 8 * len(train))),
        "native_steps": args.native_steps or max(6500, min(20000, 12 * len(train))),
        "max_splats": cap,
        "checkpoint_every": args.checkpoint_every,
    }
    guard = None
    if args.block is not None:
        from large_geometry import prepare
        xyz, rgb, guard = prepare(data, xyz, rgb)
        config["camera_geometry_version"] = 1
        write_json(args.out / "camera_geometry.json", guard.report)
    if len(xyz) > cap:
        # The known original points and stereo seeds share one coordinate system.
        select = np.random.default_rng(1451).choice(len(xyz), cap, replace=False)
        xyz, rgb = xyz[select], rgb[select]
    training_signature = dict(config)
    if profile_path := os.environ.get("SPLAT_GPU_TRAIN_PROFILE"):
        from gpu_train_runtime import verified_profile

        # Colab may resume on another card with different qualifying resolutions.
        # Each resolution evaluates the same loss and consumes identical targets.
        acceleration = verified_profile(profile_path)
        training_signature["gpu_training_mode"] = acceleration.get("objective", "legacy")
        if acceleration:
            config["gpu_acceleration"] = acceleration
    signature = {
        "version": 1,
        "block": args.block,
        "geometry": geom.hexdigest(),
        "images": images_digest,
        "scored": [v.image_name for v in val],
        "training": training_signature,
    }
    if previous and previous["signature"] != signature:
        raise ValueError(
            f"Checkpoint dataset, masks, split or configuration differs: {directory}"
        )
    torch.manual_seed(1451)
    torch.cuda.manual_seed(1451)
    mat_np = np.stack([v.matrix for v in views])
    centers = np.linalg.inv(mat_np)[:, :3, 3]
    radius = float(
        np.percentile(np.linalg.norm(centers - np.median(centers, axis=0), axis=1), 95)
        * 1.1
    )
    if radius < 1e-5:
        raise ValueError("Registered block lacks camera translation")
    initial = previous["model"] if previous else initialize(xyz, rgb, radius)
    splats = params_from(initial)
    if guard is not None and not previous:
        guard.limit_initial_(splats)
    del initial, xyz, rgb
    _, _, knots = exposure_indices(train)
    exposure = torch.nn.Parameter(
        previous["exposure"].cuda()
        if previous
        else torch.zeros(knots, 6, device="cuda")
    )
    stage_resume = previous["stage"] if previous else None
    print(
        f"Block {args.block}, {len(train)} training views, {len(val)} held-out; {config}; GPU {torch.cuda.get_device_name()}",
        flush=True,
    )
    matrix = torch.from_numpy(mat_np).cuda()
    ks = torch.from_numpy(np.stack([v.intrinsics for v in views])).cuda()
    ev = EvaluationTargets(data, val, args.eval_size)
    if any(x <= 0 for x in ev.fractions.values()):
        raise ValueError("No valid pixels at evaluation resolution")
    base_path = directory / "coarse.pt"
    if stage_resume != "native":
        base_seconds = stage_train(
            data,
            train,
            splats,
            exposure,
            radius,
            "coarse",
            config,
            directory,
            signature,
            previous,
            guard,
        )
        previous = None
        splats = clear_camera_path(splats, guard)
        stage_dir = args.out / "coarse"
        stage_dir.mkdir(exist_ok=True)
        coarse_degree = min(
            3,
            (config["coarse_steps"] - 1)
            // max(1, min(900, (config["coarse_steps"] - 1) // 3)),
        )
        base_rows = evaluate(
            splats,
            val,
            ev,
            matrix,
            ks,
            SimpleNamespace(out=stage_dir, size=args.eval_size),
            coarse_degree,
        )
        save(
            base_path,
            {
                "signature": signature,
                "model": splats.state_dict(),
                "seconds": base_seconds,
                "evaluations": base_rows,
                "degree": coarse_degree,
            },
        )
    else:
        if not base_path.exists():
            raise ValueError("Missing coarse candidate for resumed block")
    native_seconds = stage_train(
        data,
        train,
        splats,
        exposure,
        radius,
        "native",
        config,
        directory,
        signature,
        previous,
        guard,
    )
    splats = clear_camera_path(splats, guard)
    del exposure, previous
    native_dir = args.out / "native"
    native_dir.mkdir(exist_ok=True)
    native_rows = evaluate(
        splats,
        val,
        ev,
        matrix,
        ks,
        SimpleNamespace(out=native_dir, size=args.eval_size),
        3,
    )
    base = torch.load(base_path, map_location="cpu", weights_only=True)
    if base["signature"] != signature:
        raise ValueError("Coarse and native candidates come from different blocks")
    comparison = choose_stage(base["evaluations"], native_rows)
    is_native = comparison["selected"] == "native"
    if not is_native:
        del splats
        splats = params_from(base["model"])
    degree = 3 if is_native else base["degree"]
    from large_sanitize import validate_for_export

    validation = validate_for_export(splats, degree)
    validation["selected_stage"] = comparison["selected"]
    write_json(args.out / "gaussian_validation.json", validation)
    if guard is not None:
        write_json(args.out / "camera_geometry.json", guard.report)
    print(f"Validated {validation['rows_after']:,} Gaussians; preserved {validation['positive_infinite_opacity_logits_replaced']} saturated opacity endpoints", flush=True)
    write_json(args.out / "stage_comparison.json", comparison)
    # Render the selected model again to preserve the same stable output contract on resume.
    final_rows = evaluate(
        splats,
        val,
        ev,
        matrix,
        ks,
        SimpleNamespace(out=args.out, size=args.eval_size, check_contrast=guard is not None),
        degree,
    )
    if guard is not None:
        selection = set(comparison["selection_times"])
        textured = [r for r in final_rows if r["capture"] in selection and r["reference_rms_contrast"] > 0.045]
        flat = [r["name"] for r in textured if r["render_rms_contrast"] < 0.10 * r["reference_rms_contrast"]]
        contrast = {"textured_selection_views": len(textured), "collapsed_views": flat}
        write_json(args.out / "contrast_validation.json", contrast)
        if len(textured) >= 3 and len(flat) * 3 >= 2 * len(textured):
            raise ValueError(f"Rendered views collapsed to near-constant color in {len(flat)}/{len(textured)} textured validation views.")

    def mean_scores(rows):
        return (
            {
                k: float(np.mean([r[k] for r in rows]))
                for k in ("final_psnr", "final_ssim")
            }
            if rows
            else {}
        )

    metrics = mean_scores(final_rows)
    base_metrics = mean_scores(base["evaluations"])
    native_metrics = mean_scores(native_rows)
    sparse_note = "Physical timestamps 7 mod 13 excluded across orientations and blocks. Sparse registration uses all times."
    split = {
        "holdout_capture_indices": held,
        "withheld": [v.image_name for v in views if capture(v)[0] in held],
        "scored": [v.image_name for v in val],
        "train_views": len(train),
        "fully_masked_views": sorted(invalid),
        "split": sparse_note,
    }
    write_json(args.out / "split.json", split)
    report = {
        **split,
        **config,
        "block": args.block,
        "size": args.eval_size,
        "training_size": native_size if is_native else config["coarse_size"],
        "total_registered_views": len(views),
        "scored_views": len(val),
        "model": "scene.ply",
        "gaussian_count": len(splats["means"]),
        "gaussian_validation": validation,
        "device": torch.cuda.get_device_name(),
        "cuda": torch.version.cuda,
        "gsplat": version("gsplat"),
        "steps": config["coarse_steps"] + (config["native_steps"] if is_native else 0),
        "executed_steps": config["coarse_steps"] + config["native_steps"],
        "training_seconds": float(base["seconds"]) + native_seconds,
        "coarse_training_seconds": float(base["seconds"]),
        "native_training_seconds": native_seconds,
        "selection": comparison,
        "metrics": metrics,
        "coarse_metrics": base_metrics,
        "native_metrics": native_metrics,
        "evaluations": final_rows,
        "coarse_evaluations": base["evaluations"],
        "native_evaluations": native_rows,
        "render": "Classic Gaussian alpha compositing, SH degree "
        + str(degree)
        + ", no appearance adjustment in exported model or reported PSNR/SSIM.",
    }
    del base
    export_ply(splats, degree, args.out / "scene.ply")
    write_json(args.out / "quality.json", report)
    preview_views = [v for v in views if core is None or capture(v)[0] in core]
    report["preview"] = preview(
        splats,
        preview_views,
        SimpleNamespace(out=args.out, capture_fps=args.capture_fps or rate),
        degree,
        args.eval_size,
    )
    write_json(args.out / "quality.json", report)
    print(
        json.dumps(
            {
                "selected": comparison["selected"],
                "metrics": metrics,
                "count": report["gaussian_count"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--block")
    cli.add_argument("--checkpoint-dir", type=Path)
    cli.add_argument("--coarse-size", default=768, type=int)
    cli.add_argument("--native-size", type=int)
    cli.add_argument("--eval-size", type=int, default=960)
    cli.add_argument("--eval-count", type=int, default=24)
    cli.add_argument("--coarse-steps", "--base-steps", type=int)
    cli.add_argument("--native-steps", "--detail-steps", type=int)
    cli.add_argument("--max-splats", type=int)
    cli.add_argument("--checkpoint-every", type=int, default=4000)
    cli.add_argument("--capture-fps", type=float)
    args = cli.parse_args()
    if any(
        v is not None and v <= 0
        for k, v in vars(args).items()
        if k
        in {
            "eval_size",
            "coarse_size",
            "native_size",
            "coarse_steps",
            "native_steps",
            "max_splats",
            "eval_count",
            "capture_fps",
            "checkpoint_every",
        }
    ):
        cli.error("Training parameters must be positive")
    run(args)
