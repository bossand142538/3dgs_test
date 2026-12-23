"""Train and score CUDA Gaussian splats on a pinhole COLMAP scene."""

import argparse
import json
import math
import os
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.spatial import cKDTree
from train_data import capture, flight, load_rgba, load_scene, split_cameras


def write_json(path, data):
    temp = path.with_suffix(".partial.json")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


class Targets:
    """Decode targets once; store uint8 RGBA in spare VRAM or local disk."""

    def __init__(self, data, views, size, digest, *, accelerate=False):
        width, height = views[0].dimensions(size)
        shape = (len(views), height, width, 4)
        free, total = torch.cuda.mem_get_info()
        needs = math.prod(shape)
        if needs < min(free * 0.45, free - min(total * 0.7, 14 * 1024**3)):
            self.storage = torch.empty(shape, dtype=torch.uint8, device="cuda")
        else:
            # The mmap owns the open mapping after this file descriptor is closed.
            with tempfile.TemporaryFile() as file:
                file.truncate(needs)
                array = np.memmap(file, dtype="uint8", shape=shape, mode="r+")
            self.storage = torch.from_numpy(array)
        self.fractions = {}
        print(
            f"Decoding {len(views)} images into {needs / 1024**3:.2f} GiB ({self.storage.device})",
            flush=True,
        )
        with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 2)) as pool:
            def standard():
                for start in range(0, len(views), 16):
                    batch = views[start : start + 16]
                    images = pool.map(lambda view: load_rgba(data, view, size), batch)
                    yield from zip(batch, images, strict=True)

            rows = standard()
            self.decoding = {"method": "pillow"}
            if accelerate and len(views) >= 128:
                from gpu_train_decode import select, stream

                load = select(data, views, size, pool, load_rgba, self.decoding)
                rows = stream(load, views)
            for view, rgba in rows:
                self.fractions[view.image_name] = float(
                    np.count_nonzero(rgba[..., 3]) / (width * height)
                )
                digest.update(rgba)
                self.storage[view.index].copy_(torch.from_numpy(rgba))

    def get(self, view):
        rgba = self.storage[view.index].to("cuda", dtype=torch.float32).div_(255)
        return rgba[None, ..., :3], rgba[None, ..., 3:4]


def initialize(xyz, rgb, scene_scale):
    distances = cKDTree(xyz).query(xyz, k=4, workers=-1)[0][:, 1:]
    scales = np.sqrt((distances**2).mean(axis=1)).clip(
        scene_scale * 1e-6, scene_scale * 0.1
    )
    n = len(xyz)
    return {
        "means": torch.from_numpy(xyz),
        "scales": torch.from_numpy(
            np.repeat(np.log(scales)[:, None], 3, axis=1)
        ).float(),
        "quats": F.normalize(torch.randn(n, 4), dim=-1),
        "opacities": torch.full((n,), math.log(0.1 / 0.9)),
        "sh0": ((torch.from_numpy(rgb).float() / 255.0 - 0.5) / 0.28209479177387814)[
            :, None
        ],
        "shN": torch.zeros(n, 15, 3),
    }


def render(splats, mat, k, width, height, degree, *, near_plane=0.001, depth=False):
    from gsplat import rasterization

    rgb, alpha, info = rasterization(
        means=splats["means"],
        quats=splats["quats"],
        scales=splats["scales"].exp(),
        opacities=splats["opacities"].sigmoid(),
        colors=torch.cat((splats["sh0"], splats["shN"]), dim=1),
        viewmats=mat[None],
        Ks=k[None],
        width=width,
        height=height,
        sh_degree=degree,
        packed=True,
        near_plane=near_plane,
        render_mode="RGB+ED" if depth else "RGB",
        far_plane=1e8,
    )
    if depth:
        info["expected_depth"] = rgb[..., 3:4]
        info["alpha"] = alpha
        rgb = rgb[..., :3]
    return rgb, info


def masked_ssim(pred, target, mask, half_size=False):
    # Follow the local X4 metric: matching excluded pixels, zero-padded 11x11 box window.
    fixed = pred.detach()
    x = torch.where(mask.bool(), pred, fixed).permute(0, 3, 1, 2)
    y = torch.where(mask.bool(), target, fixed).permute(0, 3, 1, 2)
    if half_size:
        x, y = F.avg_pool2d(x, 2), F.avg_pool2d(y, 2)
    moments = torch.cat([x, y, x.square(), y.square(), x * y], dim=1)
    moments = F.avg_pool2d(moments, (1, 11), stride=1, padding=(0, 5))
    moments = F.avg_pool2d(moments, (11, 1), stride=1, padding=(5, 0))
    mx, my, xx, yy, xy = moments.chunk(5, dim=1)
    a = 2 * mx * my + 0.0001
    b = 2 * (xy - mx * my) + 0.0009
    c = mx.square() + my.square() + 0.0001
    d = xx - mx.square() + yy - my.square() + 0.0009
    ssim = (a * b / (c * d).clamp_min(1e-12)).mean()
    return 1 - (1 - ssim) / mask.mean().clamp_min(1e-8)


def pixels(rgb):
    return rgb.detach().clamp(0, 1).mul(255).round().byte().cpu().numpy()[0]


@torch.no_grad()
def evaluate(splats, val, targets, matrices, intrinsics, args, degree):
    folder = args.out / "comparisons"
    folder.mkdir(exist_ok=True)
    rows = []
    for view in val:
        target, mask = targets.get(view)
        pred, _ = render(
            splats,
            matrices[view.index],
            intrinsics[view.index],
            target.shape[2],
            target.shape[1],
            degree,
        )
        mse = ((pred - target).square() * mask).mean() / mask.mean()
        psnr = -10 * torch.log10(mse.clamp_min(1e-12))
        ssim = masked_ssim(pred, target, mask)
        path = folder / f"{view.index:05d}.jpg"
        reference = target * mask if getattr(args, "studio", False) else target
        Image.fromarray(np.concatenate((pixels(reference), pixels(pred)), axis=1)).save(
            path, quality=91
        )
        rows.append(
            {
                "name": view.image_name,
                "capture": capture(view)[0],
                "valid_pixel_fraction": targets.fractions[view.image_name],
                "final_psnr": psnr.item(),
                "final_ssim": ssim.item(),
                "comparison": str(path.relative_to(args.out)),
            }
        )
        if getattr(args, "check_contrast", False):
            # A Gaussian intersecting the optical center can paint an entire image one color.
            def masked_variance(rgb):
                mean = (rgb * mask).sum((1, 2), keepdim=True) / mask.sum()
                return ((rgb - mean).square() * mask).mean() / mask.mean()
            ref_variance = masked_variance(target)
            pred_variance = masked_variance(pred.clamp(0, 1))
            rows[-1].update(
                reference_rms_contrast=ref_variance.sqrt().item(),
                render_rms_contrast=pred_variance.sqrt().item(),
                constant_color_psnr=(-10 * torch.log10(ref_variance.clamp_min(1e-12))).item(),
            )
    return rows


@torch.no_grad()
def viewer_thumbnails(splats, views, matrices, intrinsics, args, degree):
    """Only render the trained scene into the public viewer's camera strip."""
    group = sorted(
        (v for v in views if capture(v)[1] in ("a_mid", "main")),
        key=lambda v: v.image_name,
    )
    for index in np.linspace(0, len(group) - 1, min(8, len(group))).round().astype(int):
        view = group[index]
        width, height = view.dimensions(args.size)
        frame, _ = render(
            splats, matrices[view.index], intrinsics[view.index], width, height, degree
        )
        image = Image.fromarray(pixels(frame))
        image.thumbnail((480, 480), Image.Resampling.LANCZOS)
        path = args.out / "viewer-thumbs" / Path(view.image_name).with_suffix(".webp")
        path.parent.mkdir(parents=True, exist_ok=True)
        image.save(path, quality=85)


@torch.no_grad()
def make_preview(splats, views, args, degree):
    rate = 24
    timestamps = None
    if getattr(args, "studio", False):
        prep = json.loads((args.data.parent / "preparation.json").read_text())
        timestamps = prep.get("registered_timestamps")
    interval = prep.get("preview_range") if getattr(args, "route", False) else None
    poses, direction, indices = flight(
        views, args.capture_fps, rate, timestamps, time_range=interval
    )
    width, height = 960, 540
    f = width / (2 * math.tan(math.radians(84) / 2))
    k = torch.tensor(
        [[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]],
        device="cuda",
        dtype=torch.float32,
    )
    if direction == "main":
        # Preserve the field of view, including portrait and off-centre cameras.
        w, h = views[0].dimensions(args.size)
        scale = 960 / max(w, h)
        width, height = (max(2, round(n * scale / 2) * 2) for n in (w, h))
        k = torch.tensor(views[0].intrinsics, device="cuda")
        k[0] *= width / w
        k[1] *= height / h
    temporary = args.out / "preview.partial.mp4"
    command = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s:v",
        f"{width}x{height}",
        "-r",
        str(rate),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(temporary),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        try:
            for pose in torch.from_numpy(poses).cuda():
                frame, _ = render(splats, pose, k, width, height, degree)
                encoder.stdin.write(pixels(frame).tobytes())
        finally:
            encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("ffmpeg failed to encode the 3DGS preview")
    temporary.replace(args.out / "preview.mp4")
    return {
        "file": "preview.mp4",
        "direction": direction,
        "capture_range": indices,
        "capture_clock": "decoded" if timestamps else "nominal",
        "frames": len(poses),
        "fps": rate,
    }


@torch.no_grad()
def export_ply(splats, degree, path):
    from plyfile import PlyData

    sh_count = (degree + 1) ** 2 - 1
    names = (
        ["x", "y", "z", "nx", "ny", "nz"]
        + [f"f_dc_{i}" for i in range(3)]
        + [f"f_rest_{i}" for i in range(3 * sh_count)]
        + ["opacity"]
        + [f"scale_{i}" for i in range(3)]
        + [f"rot_{i}" for i in range(4)]
    )
    n = len(splats["means"])
    if n == 0:
        raise ValueError("Densification left no Gaussian splats")
    temp = path.with_suffix(".partial.ply")
    with temp.open("wb") as output:
        header = ["ply", "format binary_little_endian 1.0", f"element vertex {n}"]
        header.extend(f"property float {name}" for name in names)
        output.write(("\n".join(header + ["end_header", ""])).encode("ascii"))
        for start in range(0, n, 32768):
            chunk = slice(start, start + 32768)
            xyz = splats["means"][chunk]
            sh = splats["shN"][chunk, :sh_count].transpose(1, 2).flatten(1)
            values = (
                torch.cat(
                    [
                        xyz,
                        torch.zeros_like(xyz),
                        splats["sh0"][chunk, 0],
                        sh,
                        splats["opacities"][chunk, None],
                        splats["scales"][chunk],
                        F.normalize(splats["quats"][chunk], dim=-1),
                    ],
                    dim=1,
                )
                .cpu()
                .numpy()
            )
            if not np.isfinite(values).all():
                raise ValueError("Nonfinite Gaussian parameters in PLY export")
            output.write(values.astype("<f4", copy=False).tobytes())
    vertices = PlyData.read(str(temp))["vertex"]
    if vertices.count != n or list(vertices.data.dtype.names) != names:
        raise OSError("PLY readback failed")
    temp.replace(path)


def save_checkpoint(path, step, signature, splats, opts, state, elapsed):
    temp = path.with_suffix(".partial.pt")
    torch.save(
        {
            "step": step,
            "signature": signature,
            "splats": splats.state_dict(),
            "optimizers": {k: o.state_dict() for k, o in opts.items()},
            "strategy": state,
            "cuda_rng": torch.cuda.get_rng_state(),
            "elapsed": elapsed,
        },
        temp,
    )
    temp.replace(path)


def train(args):
    from importlib.metadata import version

    from gsplat.strategy import DefaultStrategy

    started = time.monotonic()
    if not torch.cuda.is_available():
        raise RuntimeError("Connect a Colab NVIDIA GPU runtime before running training")
    torch.manual_seed(1451)
    torch.cuda.manual_seed(1451)
    gpu = torch.cuda.get_device_name()
    print(
        f"Using {gpu}, PyTorch {torch.__version__}, CUDA {torch.version.cuda}, gsplat {version('gsplat')}",
        flush=True,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = args.checkpoint_dir or args.out
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = checkpoint_dir / "latest.pt"
    views, xyz, rgb, digest = load_scene(args.data, args.size, args.seeds)
    width, height = views[0].dimensions(args.size)
    enhanced = getattr(args, "studio", False)
    if enhanced:
        from gpu_train_runtime import GPUFirstTargets
        targets = GPUFirstTargets(args.data, views, args.size, digest, cap=1_000_000)
    else:
        targets = Targets(args.data, views, args.size, digest)
    invalid = {name for name, fraction in targets.fractions.items() if fraction == 0}
    fixed = None
    if getattr(args, "route", False):
        # Same global reserve as stereo_training_only, even when adjacent blocks overlap.
        fixed = {capture(v)[0] for v in views if (capture(v)[0] - 7) % 13 == 0}
        if not fixed:
            raise ValueError("No reserved exposure in this route section")
    train_views, val, held = split_cameras(views, 13, args.eval_count, invalid, fixed)
    if not train_views or not val:
        raise ValueError("Need unmasked views in both training and held-out captures")
    signature = {
        "scene": digest.hexdigest(),
        "steps": args.steps,
        "size": args.size,
        "version": 1,
    }
    if fixed is not None:
        signature["route_holdout"] = sorted(fixed)
        signature["geometry_version"] = 2
        if getattr(args, "distant", False):
            signature["distant"] = 1
    saved = (
        torch.load(checkpoint, map_location="cpu", weights_only=True)
        if checkpoint.is_file()
        else None
    )
    if saved and saved["signature"] != signature:
        raise ValueError(
            f"Checkpoint belongs to a different dataset or configuration: {checkpoint}"
        )
    matrices_np = np.stack([v.matrix for v in views])
    centers = np.linalg.inv(matrices_np)[:, :3, 3]
    scene_scale = (
        float(
            np.percentile(
                np.linalg.norm(centers - np.median(centers, axis=0), axis=1), 95
            )
        )
        * 1.1
    )
    if scene_scale <= 1e-6:
        raise ValueError("Camera path has no measurable translational baseline")
    matrices = torch.from_numpy(matrices_np).cuda()
    intrinsics = torch.from_numpy(np.stack([v.intrinsics for v in views])).cuda()
    guard = guide = None
    growth_limit = 0.0
    if fixed is not None:
        from large_depth import SparseDepthGuide
        from large_geometry import prepare

        xyz, rgb, guard = prepare(args.data, xyz, rgb)
        guide = SparseDepthGuide(args.data, train_views, args.size)
        guard.report["depth_supervision"] = guide.metadata
        guard.report.update(training_near_plane=0.001, evaluation_near_plane=0.001)
        if getattr(args, "distant", False):
            from types import SimpleNamespace

            from route_background import distant_seeds
            from x4.trajectory import growth_range

            growth_limit = growth_range([
                SimpleNamespace(viewmat=v.matrix, image_name=v.image_name)
                for v in train_views
            ], xyz)
            guard.report["near_growth_range"] = growth_limit

            points, color, background = distant_seeds(
                targets, train_views, matrices, intrinsics, scene_scale
            )
            guard.report["distant"] = background
            xyz = np.concatenate([xyz, points])
            rgb = np.concatenate([rgb, color])
            print(f"Distant initialization {background}", flush=True)
        print(f"X4 clip plane {guard.near_plane:.6g}, {guide.metadata}", flush=True)
    initial = saved["splats"] if saved else initialize(xyz, rgb, scene_scale)
    splats = torch.nn.ParameterDict(
        {k: torch.nn.Parameter(v.cuda()) for k, v in initial.items()}
    )
    if guard is not None and not saved:
        guard.limit_initial_(splats)
    rates = {
        "means": 1.6e-4 * scene_scale,
        "scales": 0.005,
        "quats": 0.001,
        "opacities": 0.05,
        "sh0": 0.0025,
        "shN": 0.000125,
    }
    opts = {
        k: torch.optim.Adam([p], lr=rates[k], eps=1e-15, fused=True)
        for k, p in splats.items()
    }
    strategy = DefaultStrategy(
        refine_start_iter=220 if guard else min(500, max(10, args.steps // 25)),
        refine_every=120 if guard else 100,
        refine_stop_iter=round(args.steps * (0.82 if guard else 0.72)),
        reset_every=max(1400, round(args.steps * 0.55)) if guard else max(1000, args.steps // 5),
    )
    strategy.check_sanity(splats, opts)
    state = strategy.initialize_state(scene_scale=scene_scale)
    start_step, elapsed = 0, 0.0
    if saved:
        for key, opt in opts.items():
            opt.load_state_dict(saved["optimizers"][key])
        state = {
            k: v.cuda() if torch.is_tensor(v) else v
            for k, v in saved["strategy"].items()
        }
        start_step, elapsed = saved["step"], saved["elapsed"]
        torch.cuda.set_rng_state(saved["cuda_rng"])
        print(f"Resuming step {start_step} of {args.steps}", flush=True)
    del saved, initial, xyz, rgb
    objective = masked_ssim
    acceleration = {"ssim": "torch", "target_cache": str(targets.storage.device), "decoding": targets.decoding}
    if enhanced:
        from gpu_train_runtime import studio_loss
        objective = studio_loss(*targets.get(train_views[0]), acceleration, half=guard is None)
        acceleration["async_staging_buffers"] = len(targets.slots)
        acceleration["partial_gpu_cache"] = len(targets.fast) if targets.fast is not None else 0
        print(f"Training acceleration: {acceleration}", flush=True)
    metadata = {
        "scene_sha256": signature["scene"],
        "size": args.size,
        "width": width,
        "height": height,
        "acceleration": acceleration,
        "steps": args.steps,
        "device": gpu,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "gsplat": version("gsplat"),
        "train_views": len(train_views),
        "total_registered_views": len(views),
        "holdout_capture_indices": sorted({capture(v)[0] for v in held}),
        "total_withheld_views": len(held),
        "scored_views": len(val),
        "fully_masked_views": sorted(invalid),
        "scene_scale": scene_scale,
        "split": "All directions at reserved times excluded from photometric training. SfM uses the full sequence.",
        "psnr_region": "Valid pixels only",
        "ssim_region": "11x11 box, excluded pixels match prediction, normalized by valid area",
    }
    write_json(
        args.out / "split.json",
        dict(
            **metadata,
            scored=[v.image_name for v in val],
            withheld=[v.image_name for v in held],
        ),
    )
    start = time.monotonic()
    metadata["load_seconds"] = start - started
    sh_interval = max(1, min(700 if guard else 1000, args.steps // 4))
    degree = min(3, max(0, start_step - 1) // sh_interval)
    for i in range(start_step, args.steps):
        epoch, offset = divmod(i, len(train_views))
        if i == start_step or offset == 0:
            order = np.random.default_rng(1451 + epoch).permutation(len(train_views))
        v = train_views[order[offset]]
        target, mask = targets.get(v)
        if enhanced and offset + 1 < len(train_views):
            targets.prefetch(train_views[order[offset + 1]])
        degree = min(3, i // sh_interval)
        pred, info = render(
            splats, matrices[v.index], intrinsics[v.index], width, height, degree,
            # Use the same optical frustum for fitting, evaluation and final movies.
            near_plane=0.001,
            depth=guide is not None,
        )
        strategy.step_pre_backward(splats, opts, state, i, info)
        l1 = ((pred - target).abs() * mask).mean() / targets.fractions[v.image_name]
        loss = 0.8 * l1 + 0.2 * (1 - objective(pred, target, mask, half_size=guard is None))
        if guide is not None:
            depth_loss, _ = guide.loss(v, info["expected_depth"], info["alpha"], mask=mask)
            loss = loss + (0.06 * min(1.0, (i + 1) / 300)) * depth_loss
        loss.backward()
        if growth_limit > 0 and i < strategy.refine_stop_iter:
            # Dampen the split/clone score near the lens as the Metal trainer
            # does. Gradients of the model parameters have already been computed.
            with torch.no_grad():
                weight = (info["depths"] / growth_limit).clamp(0, 1).square()
                info["means2d"].grad.mul_(weight.reshape(-1, 1))
        opts["means"].param_groups[0]["lr"] = rates["means"] * 0.01 ** (i / args.steps)
        for opt in opts.values():
            opt.step()
            opt.zero_grad(set_to_none=True)
        count = len(splats["means"])
        budget = 1_000_000
        strategy.grow_grad2d = (
            math.inf
            if count >= budget
            else 0.0002 * (1 + 4 * max(0, count / budget - 0.75))
        )
        strategy.step_post_backward(splats, opts, state, i, info, packed=True)
        step = i + 1
        if guard is not None and (step % 200 == 0 or step == args.steps):
            guard.training_guard_(splats)
        if step == 1 or step % 250 == 0 or step == args.steps:
            scalar = float(loss.detach())
            if not math.isfinite(scalar):
                raise ValueError(f"Nonfinite training loss at step {step}")
            print(
                f"{step}/{args.steps}  loss={scalar:.5f}  splats={len(splats['means']):,}  runtime={time.monotonic() - start:.0f}s",
                flush=True,
            )
        if step % args.checkpoint_every == 0 or step == args.steps:
            save_checkpoint(
                checkpoint,
                step,
                signature,
                splats,
                opts,
                state,
                elapsed + time.monotonic() - start,
            )
    torch.cuda.synchronize()
    training_seconds = elapsed + time.monotonic() - start
    stage_start = time.monotonic()
    if guard is not None:
        with torch.no_grad():
            keep = guard.export_mask(splats)
            if keep.sum().item() < 4:
                raise ValueError("No usable splats outside camera path")
            splats = {k: p[keep] for k, p in splats.items()}
        metadata["camera_geometry"] = guard.report
        metadata["geometry_version"] = signature["geometry_version"]
        write_json(args.out / "camera_geometry.json", guard.report)
    export_ply(splats, degree, args.out / "scene.ply")
    metadata["export_seconds"] = time.monotonic() - stage_start
    stage_start = time.monotonic()
    rows = evaluate(splats, val, targets, matrices, intrinsics, args, degree)
    metadata["evaluate_seconds"] = time.monotonic() - stage_start
    metrics = {
        key: float(np.mean([v[key] for v in rows]))
        for key in ("final_psnr", "final_ssim")
    }
    report = dict(
        **metadata,
        training_seconds=training_seconds,
        gaussian_count=len(splats["means"]),
        metrics=metrics,
        evaluations=rows,
        comparison_panels=["Masked reference" if enhanced else "Reference", "CUDA 3DGS"],
        model="scene.ply",
    )
    write_json(args.out / "quality.json", report)
    stage_start = time.monotonic()
    if getattr(args, "route", False) and getattr(args, "flight_source", None):
        from route_camera import render_views
        report["preview"] = render_views(splats, views, args, degree, args.flight_source)
    else:
        if enhanced:
            viewer_thumbnails(splats, views, matrices, intrinsics, args, degree)
        report["preview"] = make_preview(splats, views, args, degree)
    report["render_seconds"] = time.monotonic() - stage_start
    write_json(args.out / "quality.json", report)
    print(
        json.dumps(
            dict(
                gaussians=report["gaussian_count"],
                **metrics,
                preview=report["preview"]["file"],
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--seeds", type=Path)
    p.add_argument("--size", type=int, default=960)
    p.add_argument("--steps", type=int, default=16000)
    p.add_argument("--eval-count", type=int, default=24)
    p.add_argument("--capture-fps", type=float, default=3)
    p.add_argument("--flight-source", type=Path, help="Original X4 for preview horizon only")
    p.add_argument("--checkpoint-dir", type=Path)
    p.add_argument("--checkpoint-every", type=int, default=4000)
    p.add_argument("--studio", action="store_true", help="Benchmark CUDA SSIM, prefetch views and render viewer thumbnails")
    p.add_argument("--route", action="store_true", help="Use absolute X4 holdout IDs and trim overlapping previews")
    p.add_argument("--distant", action="store_true", help="Seed distant radiance using consistent training views")
    args = p.parse_args()
    if args.distant and not args.route:
        p.error("--distant requires a calibrated route")
    if args.route:
        args.studio = True
        args.check_contrast = True
    if (
        args.size < 24
        or min(args.steps, args.eval_count, args.capture_fps, args.checkpoint_every)
        <= 0
    ):
        p.error("Size must be >=24 and steps, counts and fps must be positive")
    train(args)
