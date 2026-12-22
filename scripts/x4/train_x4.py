"""Train the X4 scene on Metal and evaluate entire held-out capture times."""

import argparse
import inspect
import json
import os
import re
import shutil
import sys
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryFile

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / ".tools/gsplat-mlx/scripts/test")]
from video_sampling import holdout_positions  # noqa: E402
from x4.active_region import (  # noqa: E402
    active_region,
    crop_training,
    render_full,
    training_batch,
    training_render,
)


def capture(camera):
    path = Path(camera.image_name)
    match = re.search(r"(\d+)$", path.stem)
    if match is None:
        raise ValueError(f"Expected a numeric capture index in {path}")
    return int(match.group()), path.parent.as_posix()


def split_cameras(cameras, interval, limit, invalid=(), fixed_times=None):
    times = sorted({capture(c)[0] for c in cameras})
    if len(times) < 2:
        raise ValueError("The reconstruction needs more than one capture time")
    held_times = (
        {times[i] for i in holdout_positions(len(times), interval)}
        if fixed_times is None
        else set(fixed_times)
    )
    if not held_times.issubset(times):
        raise ValueError("Some reserved capture times are missing from this stage")
    train = [c for c in cameras if capture(c)[0] not in held_times and c.image_name not in invalid]
    withheld = [c for c in cameras if capture(c)[0] in held_times]
    # Distribute samples over capture times and directions, including incomplete rigs.
    candidates = sorted(
        (c for c in withheld if c.image_name not in invalid), key=lambda c: c.image_name
    )
    rng = np.random.default_rng(1451)
    rng.shuffle(candidates)
    time_counts, direction_counts = Counter(), Counter()
    val = []
    while candidates and len(val) < limit:

        def priority(c):
            t, direction = capture(c)
            distance = min((abs(t - v) for v in time_counts), default=t - min(held_times))
            return (
                time_counts[t] + direction_counts[direction],
                time_counts[t],
                -distance,
            )

        index = min(range(len(candidates)), key=lambda i: priority(candidates[i]))
        camera = candidates.pop(index)
        val.append(camera)
        t, direction = capture(camera)
        time_counts[t] += 1
        direction_counts[direction] += 1
    return train, sorted(val, key=lambda c: c.image_name), withheld


def with_observations(cameras, folder, size):
    """Substitute verified colors only. Poses, K, masks and split identities stay fixed."""
    if not folder:
        return cameras
    root = Path(folder)
    from observation_manifest import observations
    from verify_scene import file_record

    photos = observations(root, size)
    result = []
    for cam in cameras:
        path = root / "images" / cam.image_name
        if (not path.resolve().is_relative_to(root.resolve()) or path.is_symlink()
                or file_record(path) != photos.get(cam.image_name)):
            raise ValueError(f"Unverified observation {cam.image_name}")
        with Image.open(path) as photo:
            if photo.size != tuple(size):
                raise ValueError(f"Unexpected native image dimensions for {cam.image_name}")
        result.append(replace(cam, image_path=path, raw_width=size[0], raw_height=size[1]))
    return result


def _scaled(image, size, mode, method):
    # Pillow copies pixels even for convert("RGB") on an RGB image and
    # resize() at the original size. The detailed targets are already sized.
    if image.mode != mode:
        image = image.convert(mode)
    if image.size != size:
        image = image.resize(size, method)
    return image


def image_rgb(path, width, height):
    with Image.open(path) as photo:
        return np.asarray(_scaled(photo, (width, height), "RGB", Image.Resampling.LANCZOS))


def read_mask(path, width, height):
    with Image.open(path) as mask:
        return np.asarray(_scaled(mask, (width, height), "L", Image.Resampling.NEAREST)) >= 128


_MASK_ALPHA = [0] * 128 + [255] * 128


def image_rgba(camera, width, height, mask_dir):
    size = width, height
    path = mask_dir / (camera.image_name + ".png")
    with Image.open(path) as mask:
        alpha = _scaled(mask, size, "L", Image.Resampling.NEAREST).point(_MASK_ALPHA)
    if alpha.getbbox() is None:
        raise ValueError(f"No valid training pixels in {path}")
    with Image.open(camera.image_path) as photo:
        # Assemble the fourth channel in Pillow. This avoids a strided copy
        # of every RGB pixel and a separate temporary byte mask in NumPy.
        rgb = _scaled(photo, size, "RGB", Image.Resampling.LANCZOS)
        rgb.putalpha(alpha)
        return np.array(rgb)


def masked_loss(pred, target, ssim_lambda, window):
    import mlx.core as mx
    from metal_ssim import metal_ssim

    rgb, mask = target[..., :3], target[..., 3:4]
    fraction = mx.maximum(mx.mean(mask), 1e-8)
    l1 = mx.mean(mx.abs(pred - rgb) * mask) / fraction
    # Excluded pixels provide identical context to both windows and zero gradient.
    detached = mx.stop_gradient(pred)
    valid = mask > 0.5
    masked_pred = mx.where(valid, pred, detached)
    masked_ref = mx.where(valid, rgb, detached)
    ssim_loss = (1 - metal_ssim(masked_pred, masked_ref, window)) / fraction
    return dict(
        loss=(1 - ssim_lambda) * l1 + ssim_lambda * ssim_loss,
        l1=l1,
        ssim=1 - ssim_loss,
        ssim_loss=ssim_loss,
    )


def install_masked_evaluator(trainer):
    # Keep renderer statistics compatible with the upstream trainer summary.
    source = inspect.getsource(trainer.render_loss_stats)
    replacements = {
        'diff = render["render_colors"] - target': 'diff = render["render_colors"] - target[..., :3]',
        "mse = mx.mean(diff * diff)": "mse = mx.mean(diff * diff * target[..., 3:4]) / mx.maximum(mx.mean(target[..., 3:4]), 1e-8)",
    }
    for original, updated in replacements.items():
        if source.count(original) != 1:
            raise RuntimeError("The upstream renderer changed its PSNR implementation")
        source = source.replace(original, updated)
    trainer.loss_components = masked_loss
    trainer.render_sh_model = render_full
    scope = dict(vars(trainer))
    exec(compile(source, str(trainer.__file__), "exec"), scope)
    trainer.render_loss_stats = scope["render_loss_stats"]
    join_images = trainer.concat_compare
    trainer.concat_compare = lambda ref, initial, final: join_images(ref[..., :3], initial, final)


class TargetImages:
    """Map small sets, stream large ones in the exact upstream sampler order."""

    def __init__(self, cameras, width, height, directory, mask_dir, *, cache_bytes=2 * 1024**3):
        self.cameras = cameras
        self.width, self.height, self.mask_dir = width, height, mask_dir
        self.current = None
        self.cache = self.file = None
        raw_bytes = len(cameras) * width * height * 4
        free = shutil.disk_usage(directory).free
        if raw_bytes == 0 or raw_bytes > min(cache_bytes, free - 8 * 1024**3):
            print(
                f"Streaming {len(cameras)} targets, avoiding {raw_bytes / 1024**3:.2f} GiB "
                "of temporary RGBA data",
                flush=True,
            )
            return
        self.file = TemporaryFile(dir=directory)
        self.file.truncate(raw_bytes)
        self.cache = np.memmap(
            self.file, dtype=np.uint8, mode="r+", shape=(len(cameras), height, width, 4)
        )
        # Workers write disjoint slices directly. Returning decoded frames from
        # map() would queue a second copy of the dataset behind a slow frame.
        self.regions = [None] * len(cameras)

        def load(i):
            rgba = image_rgba(cameras[i], width, height, mask_dir)
            self.cache[i] = rgba
            self.regions[i] = active_region(rgba[..., 3])

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(load, range(len(cameras))))
        self.cache.flush()
        raw = len(cameras) * width * height
        useful = sum((r - left) * (b - t) for left, t, r, b in self.regions)
        print(
            f"Only training crops use {useful / max(1, raw):.3%} of frame area, evaluation uses full frames",
            flush=True,
        )

    def __len__(self):
        return len(self.cameras)

    def _read(self, index):
        return image_rgba(self.cameras[index], self.width, self.height, self.mask_dir)

    def _training_view(self, index):
        rgba = self._read(index)
        return index, rgba, active_region(rgba[..., 3])

    def training_view(self, index):
        if self.cache is not None:
            return self.cache[index], self.regions[index]
        if self.current is None or self.current[0] != index:
            raise ValueError("Decoded view does not match the training camera")
        return self.current[1], self.current[2]

    def batches(self, sampler, steps):
        if self.cache is not None:
            for _ in range(steps):
                yield sampler.next_batch()
            return
        # The pinned sampler owns a private RNG. Read precisely 'steps' batches,
        # including at epoch boundaries. Only the CPU workers decode RGBA data.
        with ThreadPoolExecutor(max_workers=2) as pool:
            queue = deque()
            try:
                for step in range(steps):
                    while len(queue) < min(4, steps - step):
                        indices = sampler.next_batch()
                        if len(indices) != 1:
                            raise ValueError("Studio expects a single view per step")
                        queue.append((indices, pool.submit(self._training_view, indices[0])))
                    indices, future = queue.popleft()
                    self.current = future.result()
                    yield indices
                    self.current = None
            finally:
                self.current = None
                for _, future in queue:
                    future.cancel()

    def __getitem__(self, index):
        import mlx.core as mx

        data = self.cache[index] if self.cache is not None else self._read(index)
        return mx.array(data[None, ...]).astype(mx.float32) / 255.0


def training_entry(trainer, directory, mask_dir, diagnostics, growth_limit=0.0, depth=None,
                   detail_budget=None):
    from x4.training_runtime import DetailStrategy, MetalAdam, MetalStrategy

    def strategy_factory(*args, **kwargs):
        if detail_budget is None:
            return MetalStrategy(*args, **kwargs)
        strategy = DetailStrategy(*args, **kwargs)
        strategy.detail_budget = detail_budget
        return strategy
    from x4.trajectory import scale_growth

    def evaluate_train(model, cameras, targets, *args):
        # Only the two diagnostic passes use this subset. The sampler still
        # trains on every camera and both validation passes score the full split.
        return trainer.evaluate_frames(
            model, [cameras[i] for i in diagnostics], (targets[i] for i in diagnostics), *args
        )

    source = crop_training(inspect.getsource(trainer.main))
    if growth_limit > 0:
        # Only adjust the densification decision. Keep parameter updates and
        # the complete held-out image objective unchanged.
        call = "            strategy.update_state(d_viewspace,"
        if source.count(call) != 1:
            raise RuntimeError("Upstream densification call changed")
        source = source.replace(
            call,
            """            growth = d_viewspace
            if step < args.refine_stop_iter:
                growth = scale_growth(growth, model.means, viewmats, growth_limit)
            strategy.update_state(growth,""",
        )
    from trainer_targets import replace_target_loaders

    source = replace_target_loaders(
        source, "TargetImages({cameras}, width, height, target_directory, mask_dir)"
    )
    loop = "    for step in range(1, args.steps + 1):"
    draw = "        batch_ids = sampler.next_batch()"
    if source.count(loop) != 1 or source.count(draw) != 1:
        raise RuntimeError("The upstream sampler loop changed")
    source = source.replace(
        loop, "    for step, batch_ids in enumerate(targets.batches(sampler, args.steps), 1):"
    ).replace(draw, "")
    training_eval = "evaluate_frames(model, cameras, targets,"
    gather = """        mx.eval(loss, d_viewspace)
        last_loss = float(np.asarray(loss))
        last_viewspace_grad = d_viewspace
        last_viewspace_grad_norm = float(np.linalg.norm(np.asarray(d_viewspace)))"""
    if source.count(training_eval) != 2 or source.count(gather) != 1:
        raise RuntimeError("The upstream trainer changed its diagnostic passes")
    source = source.replace(training_eval, "evaluate_train(model, cameras, targets,")
    source = source.replace(
        "evaluation frames={len(cameras)}", "evaluation frames={len(diagnostics)}"
    )
    source = source.replace(
        '"frames": len(cameras),',
        """"frames": len(cameras),
        "training_diagnostic_views": len(diagnostics),""",
    )
    source = source.replace(
        gather,
        """        if step == 1 or step == args.steps or step % args.log_interval == 0:
            mx.eval(loss, d_viewspace)
            last_loss = float(np.asarray(loss))
            last_viewspace_grad = d_viewspace
            last_viewspace_grad_norm = float(np.linalg.norm(np.asarray(d_viewspace)))""",
    )
    source = source.replace(
        'f"sh={active_sh_degree} loss=',
        'f"splats={model.means.shape[1]} sh={active_sh_degree} loss=',
    )
    marker = '        strategy.after_optimizer_step(step, model, optimizers, "sh")'
    # Keep optimization and pruning active as the splat budget is approached.
    source = source.replace(
        marker,
        """        budget = detail_budget or (760000 if args.init_model_npz else 540000)
        n = model.means.shape[1]
        strategy.config.grow_grad2d = args.refine_grow_grad2d * (1 + 4 * max(0, n / budget - .72))
        if n >= budget:
            strategy.config.grow_grad2d = 1e10
"""
        + marker
        + """
        if step % 1400 == 0 and step < args.steps:
            tmp = args.out_dir / "recovery.tmp.npz"
            save_model_parameters_npz(tmp, model, "sh", active_sh_degree, args.sh_degree,
                                      {"normalize_world_space": False, "steps": step})
            tmp.replace(args.out_dir / "recovery.npz")
            for cam, target_low in zip(eval_cameras, eval_targets):
                if not cam.image_name.startswith(("a_mid/", "b_mid/")):
                    continue
                result = render_loss_stats(model, cam, target_low, width, height, args.tile_size,
                                           active_sh_degree, args.ssim_lambda, args.ssim_window_size, True)
                image = np.concatenate([np.asarray(target_low[0, ..., :3]), result["image"]], axis=1)
                write_png(args.out_dir / f"progress-{step:04}-{cam.index}.jpg.png", image_to_u8(image))
""",
    )
    if os.environ.get("SPLAT_STUDIO_LIVE_DIR"):
        # Automatic jobs have their own final export and rendered audit. Keep
        # all per-view metrics but avoid full-size PNGs of raw holdout images.
        first = source.index("        if step % 1400 == 0")
        last = source.index(
            "        if step == 1 or step == args.steps or step % args.log_interval", first
        )
        source = source[:first] + source[last:]
        first = source.index("    for initial, final, target in zip(eval_initial_stats,")
        last = source.index("    if last_loss is None", first)
        source = source[:first] + source[last:]
    scope = dict(
        vars(trainer),
        TargetImages=TargetImages,
        training_batch=training_batch,
        training_render=training_render,
        scale_growth=scale_growth,
        growth_limit=growth_limit,
        Adam=MetalAdam,
        ScannerDefaultStrategyRuntime=strategy_factory,
        detail_budget=detail_budget,
        evaluate_train=evaluate_train,
        diagnostics=diagnostics,
        target_directory=directory,
        mask_dir=mask_dir,
    )
    if os.environ.get("SPLAT_STUDIO_LIVE_DIR"):
        from studio_checkpoint import defer_spz, save_checkpoint

        # No PNGs are written in Studio, so release the validation RGB tensors
        # after computing each score instead of retaining several GB until exit.
        keep = "args.ssim_window_size) if eval_cameras else []"
        if source.count(keep) != 2:
            raise RuntimeError("Upstream validation API changed")
        source = source.replace(keep, "args.ssim_window_size, False) if eval_cameras else []")
        source = defer_spz(source)
        scope["save_model_parameters_npz"] = save_checkpoint
    if depth is not None and (depth.maps or depth.sky):
        from x4.stereo_loss import stereo_loss, use_stereo

        source = use_stereo(source)
        scope.update(depth=depth, stereo_loss=stereo_loss)
    from live_preview import add_live_preview

    source = add_live_preview(source, scope)
    exec(compile(source, str(Path(trainer.__file__)), "exec"), scope)
    return scope["main"]


def check_quality(rows, val, output, settings, fractions):
    by_index = {c.index: c for c in val}
    entries = []
    for row in rows:
        camera = by_index[row["frame_index"]]
        t, direction = capture(camera)
        entries.append(
            dict(
                name=camera.image_name,
                capture=t,
                direction=direction,
                valid_pixel_fraction=fractions[camera.image_name],
                initial_psnr=row["initial_psnr"],
                final_psnr=row["final_psnr"],
                initial_ssim=row["initial_loss_components"]["ssim"],
                final_ssim=row["final_loss_components"]["ssim"],
                comparison=(
                    f"compare_eval_frame_{camera.index:05d}.png"
                    if (output / f"compare_eval_frame_{camera.index:05d}.png").is_file()
                    else None
                ),
            )
        )
    if len(entries) != len(val) or not entries:
        raise ValueError("Missing held-out camera metrics")
    metrics = {
        k: float(np.mean([x[k] for x in entries]))
        for k in ("initial_psnr", "final_psnr", "initial_ssim", "final_ssim")
    }
    if not np.all(np.isfinite(list(metrics.values()))):
        raise ValueError("Nonfinite held-out metrics")
    (output / "quality.json").write_text(
        json.dumps(dict(**settings, metrics=metrics, evaluations=entries), indent=2) + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--masks",
        type=Path,
        help="Defaults to DATA/masks. Each image.jpg uses image.jpg.png.",
    )
    parser.add_argument("--size", type=int, default=704)
    parser.add_argument("--height", type=int, help="For perspective videos --size is the width")
    parser.add_argument("--training-depth", type=Path)
    parser.add_argument("--observations", type=Path)
    parser.add_argument("--detail-budget", type=int)
    parser.add_argument("--steps", type=int, default=5200)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Render and score the checkpoint on the same reserved camera views.",
    )
    parser.add_argument("--eval-count", type=int, default=24)
    parser.add_argument(
        "--full-train-metrics",
        action="store_true",
        help="Report pre/post training loss on all training views instead of a fixed sample",
    )
    parser.add_argument("--holdout-every", type=int, default=13)
    parser.add_argument(
        "--holdout-from",
        type=Path,
        help="Reuse all test timestamps from the earlier stage",
    )
    args = parser.parse_args()
    if args.eval_only and not args.checkpoint:
        parser.error("--eval-only requires --checkpoint")
    height = args.height if args.height is not None else args.size
    if min(args.size, height, args.steps, args.eval_count) <= 0 or args.holdout_every < 2:
        parser.error("Invalid render size, steps, evaluation count, or holdout interval")
    args.out.mkdir(parents=True, exist_ok=True)

    import mlx.core as mx
    import train_360_points_multiview_3dgs_mlx as trainer
    from train_preview_metal_ssim import metal_ssim

    trainer.ssim_index = metal_ssim
    install_masked_evaluator(trainer)
    mask_dir = args.masks or args.data / "masks"
    scene = trainer.load_colmap_scene(
        args.data,
        1,
        args.size,
        height,
        test_every=args.holdout_every,
        normalize_world_space=False,
    )

    if args.detail_budget and not args.checkpoint:
        parser.error("--detail-budget requires an initial checkpoint")
    if args.observations:
        scene = replace(scene, cameras=with_observations(
            scene.cameras, args.observations, (args.size, height)
        ))

    def mask_fraction(c):
        path = mask_dir / (c.image_name + ".png")
        return c.image_name, float(read_mask(path, args.size, height).mean())

    with ThreadPoolExecutor(max_workers=4) as pool:
        fractions = dict(pool.map(mask_fraction, scene.cameras))
    invalid = {name for name, valid in fractions.items() if valid == 0}
    fixed_times = (
        json.loads(args.holdout_from.read_text())["holdout_capture_indices"]
        if args.holdout_from
        else None
    )
    train, val, withheld = split_cameras(
        scene.cameras, args.holdout_every, args.eval_count, invalid, fixed_times
    )
    if not train or not val:
        raise ValueError("The masks leave no usable training or evaluation views")
    from x4.trajectory import growth_range

    limit = growth_range(train, scene.points)
    from verify_scene import digest

    settings = dict(
        size=args.size,
        height=height,
        masks=str(mask_dir),
        observations=str(args.observations.resolve()) if args.observations else None,
        observationManifest=digest(args.observations / "manifest.json") if args.observations else None,
        detailBudget=args.detail_budget,
        psnr_region="valid pixels only",
        ssim_region="excluded pixels match detached predictions; loss normalized by valid area",
        holdout_capture_indices=sorted({capture(c)[0] for c in withheld}),
        total_registered_views=len(scene.cameras),
        train_views=len(train),
        near_growth_range=limit,
        fully_masked_views=sorted(invalid),
        total_withheld_views=len(withheld),
        scored_views=len(val),
        split="All orientations at reserved capture times excluded from photometric training. "
        "SfM uses registered images across the sequence.",
        checkpoint=str(args.checkpoint) if args.checkpoint else None,
    )
    depth = None
    if args.training_depth and not args.eval_only:
        from x4.stereo_loss import TrainingDepth

        split = dict(settings, withheld=[c.image_name for c in withheld])
        sky = args.checkpoint.parent / "sky-evidence.npz" if args.checkpoint else None
        if sky is not None and not sky.is_file():
            sky = None
        depth = TrainingDepth(args.training_depth, scene.cameras, split, (args.size, height), sky)
        settings["stereoTrainingViews"] = len(depth.maps)
        if sky is not None:
            from verify_scene import digest

            settings["skyEvidence"] = digest(sky)
            settings["skyTrainingViews"] = len(depth.sky)
    (args.out / "split.json").write_text(
        json.dumps(
            dict(
                **settings,
                withheld=[c.image_name for c in withheld],
                scored=[c.image_name for c in val],
            ),
            indent=2,
        )
        + "\n"
    )
    print(json.dumps(settings), flush=True)
    start = time.monotonic()
    if args.eval_only:
        mx.set_cache_limit(2 * 1024**3)
        with np.load(args.checkpoint) as saved:
            degree = int(saved["active_sh_degree"])
        model = trainer.load_sh_checkpoint(args.checkpoint, degree)
        rows = []
        for c in val:
            rgba = image_rgba(c, args.size, height, mask_dir)
            ref = rgba[..., :3]
            target = mx.array(rgba[None, ...]).astype(mx.float32) / 255.0
            result = trainer.render_loss_stats(
                model, c, target, args.size, height, 16, degree, 0.2, 11, True
            )
            render = trainer.image_to_u8(result["image"])
            Image.fromarray(np.concatenate([ref, render], axis=1)).save(
                args.out / f"compare_eval_frame_{c.index:05d}.png"
            )
            rows.append(
                dict(
                    frame_index=c.index,
                    initial_psnr=result["psnr"],
                    final_psnr=result["psnr"],
                    initial_loss_components=result["loss_components"],
                    final_loss_components=result["loss_components"],
                )
            )
        settings["comparison_panels"] = ["reference", "checkpoint"]
    else:
        # Every direction at a capture time remains together across both stages.
        trainer.select_colmap_cameras = lambda cameras, subset, *options: (
            train if subset == "train" else val
        )
        trainer.load_colmap_scene = lambda *pos, **kw: scene
        flags = [
            "--data",
            str(args.data),
            "--out-dir",
            str(args.out),
            "--data-factor",
            "1",
            "--width",
            str(args.size),
            "--height",
            str(height),
            "--steps",
            str(args.steps),
            "--no-normalize-world-space",
            "--no-write-train-comparisons",
            "--test-every",
            str(args.holdout_every),
            "--eval-max-frames",
            str(args.eval_count),
            "--refine-every",
            "120",
            "--mlx-cache-limit-gb",
            "2",
            "--log-interval",
            "100",
        ]
        if args.checkpoint:
            flags.extend(
                [
                    "--init-model-npz",
                    str(args.checkpoint),
                    "--means-lr",
                    "0.000045",
                    "--scales-lr",
                    "0.0025",
                    "--opacities-lr",
                    "0.025",
                    "--sh0-lr",
                    "0.00125",
                    "--refine-start-iter",
                    "180",
                    "--refine-stop-iter",
                    str(max(181, round(args.steps * 0.60))),
                    "--refine-grow-grad2d",
                    ("0.00012" if limit else "0.000065") if args.detail_budget else "0.00015",
                    "--refine-reset-every",
                    str(args.steps + 1),
                ]
            )
        else:
            flags.extend(
                [
                    "--sh-degree-interval",
                    str(max(1, min(700, args.steps // 4))),
                    "--refine-start-iter",
                    "220",
                    "--refine-stop-iter",
                    str(max(221, round(args.steps * 0.82))),
                    "--refine-reset-every",
                    str(max(1400, round(args.steps * 0.55))),
                ]
            )
        sys.argv = [sys.argv[0], *flags]
        count = len(train) if args.full_train_metrics else min(32, len(train))
        diagnostics = np.linspace(0, len(train) - 1, count).round().astype(int)
        training_entry(trainer, args.out, mask_dir, diagnostics, limit, depth, args.detail_budget)()
        summary = json.loads((args.out / "training_summary.json").read_text())
        rows = summary["eval_frame_summaries"]
        settings.update(
            steps=args.steps,
            training_diagnostic_views=count,
            gaussian_count=summary["exported_gaussians"],
            comparison_panels=["reference", "before refinement", "after refinement"],
        )
    settings["wall_seconds"] = round(time.monotonic() - start, 2)
    check_quality(rows, val, args.out, settings, fractions)


if __name__ == "__main__":
    main()
