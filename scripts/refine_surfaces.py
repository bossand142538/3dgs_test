"""Fit existing splats to training photographs and measured stereo evidence."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache, partial
import json
from pathlib import Path
import shutil
from time import perf_counter

import cv2
import mlx.core as mx
from mlx.optimizers import Adam
import numpy as np

from refine_room import (FIELDS, FILE_FIELDS, load_colmap_scene, model_from, normalize_quats,
                         read_targets, save_model_parameters_npz, training_loss)
from surface_evidence import build_depth, free_space_mask, verify_training_evidence


def prefetch_rgba(cameras, order, size, reader, lookahead=3):
    """Decode a bounded number of upcoming photos on CPU, keeping MLX on the main thread."""
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = deque()
        for index in order:
            cam = cameras[index]
            pending.append((cam, pool.submit(reader, cam, *size)))
            if len(pending) >= lookahead:
                camera, frame = pending.popleft()
                yield camera, frame.result()
        for camera, frame in pending:
            yield camera, frame.result()


def refinement_targets(train, order, size, depth_dir, depth_names, rgba_reader, distribution=False):
    if rgba_reader is not None:
        for camera, rgba in prefetch_rgba(train, order, size, rgba_reader):
            yield read_targets([camera], size, depth_dir, depth_names, rgba_frames=[rgba], distribution=distribution)[0]
        return

    @lru_cache(maxsize=max(1, (384 * 1024**2) // (size[0] * size[1] * 4)))
    def target(index):
        return read_targets([train[index]], size, depth_dir, depth_names)[0]

    for index in order:
        yield target(index)


def fit(model, cameras, size, depth_dir, info, steps, active_degree, scene_scale, rgb_only,
        preview_phase="surface", step_offset=0, *, rgba_reader=None, depth_weight=.24,
        optimizer=Adam, coverage_weight=0.0, appearance_step=1.0, distribution_weight=0.0,
        sky_evidence=None):
    depth_names = {row["view"] for row in info["maps"]}
    train = [c for c in cameras if c.image_name not in info["holdout"]]

    # Alternate all training views with extra visits to views carrying trusted depth.
    rng = np.random.default_rng(42)
    def schedule(indices, count):
        return np.concatenate([rng.permutation(indices) for _ in range(1 + count // len(indices))])[:count]
    order = np.empty(steps, dtype=int)
    order[::2] = schedule(np.arange(len(train)), len(order[::2]))
    order[1::2] = schedule([i for i, c in enumerate(train) if c.image_name in depth_names], len(order[1::2]))
    proxy = mx.zeros((1, 1, model.means.shape[1], 2))
    grad = mx.value_and_grad(partial(training_loss, coverage_weight=coverage_weight, distribution_weight=distribution_weight))
    rates = (min(.0002, max(scene_scale, 1e-3) * .000012), .0007, .0016, .0018, .00009, .009)
    if not 0 < appearance_step <= 1:
        raise ValueError("Appearance update must be in (0, 1]")
    # When only a fraction of the cameras can be revisited during refinement,
    # preserve the well-trained colors and locations. Let opacity correct rays
    # in front of validated surfaces at the usual rate.
    rates = tuple(value * appearance_step for value in rates[:-1]) + rates[-1:]
    optimizers = [optimizer(learning_rate=rate) for rate in rates]
    targets = refinement_targets(train, order, size, depth_dir, () if rgb_only else depth_names, rgba_reader, distribution_weight > 0)
    for i, target in enumerate(targets):
        if sky_evidence and target.name in sky_evidence[0]:
            from x4.stereo_loss import sample_prior

            sky = sample_prior(sky_evidence[0][target.name], size, (0, 0, *size))
            target.open_sky = (mx.array(sky, mx.bool_), sky_evidence[1])
        params = tuple(getattr(model, key) for key in FIELDS)
        loss, grads = grad(params, target, *size, proxy, depth_weight, active_degree)
        for opt, rate, key, g in zip(optimizers, rates, FIELDS, grads, strict=True):
            opt.learning_rate = rate * .35 ** (i / max(1, steps - 1))
            opt.update(model, {key: g})
        model.quats = normalize_quats(model.quats)
        mx.eval(loss, *model.trainable_parameters().values())
        if i == 0 or (i + 1) % 100 == 0 or i + 1 == steps:
            from live_scene import training_snapshot
            training_snapshot(model, preview_phase, step_offset + i + 1)
        if i % 40 == 0 or i == steps - 1:
            val = loss.item()
            if not np.isfinite(val):
                raise FloatingPointError(f"Nonfinite loss at step {i + 1}")
            print(f"surface step={i + 1}/{steps} loss={val:.5f}", flush=True)


def refine(dataset, training, output, depth_dir, steps=160, rgb_only=False, reuse_depth=False):
    from complete_surfaces import place_surface_seeds

    start = perf_counter()
    if output.resolve() == training.resolve() or steps < 1:
        raise ValueError("Use a separate destination and positive refinement steps")
    source = json.loads((training / "training_summary.json").read_text())
    if source["normalize_world_space"] or source["dataset_type"] != "colmap":
        raise ValueError("Surface evidence requires the original calibrated camera coordinates")
    cv2.setNumThreads(4)
    mx.set_default_device(mx.gpu)
    mx.set_cache_limit(2 * 1024**3)
    interval = source["test_every"]
    if reuse_depth:
        info = json.loads((depth_dir / "summary.json").read_text())
    else:
        info = build_depth(dataset, depth_dir, test_every=interval)
    width, height = source["width"], source["height"]
    scene = load_colmap_scene(dataset, 1, width, height, test_every=interval, normalize_world_space=False)
    verify_training_evidence(scene.cameras, (width, height), interval, depth_dir, info)
    output.mkdir(exist_ok=True, parents=True)
    name = "trained_model_params.npz"
    meta = {"normalize_world_space": False, "width": width, "height": height, "steps": 0,
            "baseSteps": source["steps"], "depthMaps": len(info["maps"]), "testEvery": interval,
            "stereoSeeds": 0, "interpolatedSeeds": 0, "removedSplats": 0, "rgbOnly": rgb_only}
    if len(info["maps"]) < 3:
        shutil.copyfile(training / name, output / (name + ".tmp"))
        (output / (name + ".tmp")).replace(output / name)
        meta.update(reason="insufficient stereo support", applied=False,
                    sourceSplats=source["exported_gaussians"], splats=source["exported_gaussians"])
    else:
        with np.load(training / name) as data:
            arrays = [data[k] for k in FILE_FIELDS]
            active, maximum = int(data["active_sh_degree"]), int(data["max_sh_degree"])
        meta["sourceSplats"] = arrays[0].shape[1]
        if not rgb_only:
            opacity = 1 / (1 + np.exp(-np.clip(arrays[5][0].reshape(-1), -30, 30)))
            remove = free_space_mask(arrays[0][0], np.exp(arrays[2][0].max(axis=1)),
                                     opacity, depth_dir, info)
            arrays = [value[:, ~remove] for value in arrays]
            meta["removedSplats"] = int(remove.sum())
            small = load_colmap_scene(dataset, 1, *info["size"], normalize_world_space=False)
            arrays, inserted = place_surface_seeds(arrays, active, small.cameras, depth_dir, info)
            meta.update(inserted)
        print(f"Surface changes: {json.dumps(meta)}", flush=True)
        model = model_from(arrays)
        fit(model, scene.cameras, (width, height), depth_dir, info, steps, active, scene.scene_scale, rgb_only)
        meta.update(steps=steps, splats=int(model.means.shape[1]), applied=True)
        tmp = output / "pending.npz"
        save_model_parameters_npz(tmp, model, "sh", active, maximum, meta)
        tmp.replace(output / name)
    meta["seconds"] = round(perf_counter() - start, 3)
    pending = output / "training_summary.tmp"
    pending.write_text(json.dumps(meta, indent=2) + "\n")
    pending.replace(output / "training_summary.json")
    return meta


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--training", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--depth", dest="depth_dir", type=Path, required=True)
    p.add_argument("--steps", type=int, default=160)
    p.add_argument("--reuse-depth", action="store_true", help="Use training evidence generated from this exact dataset")
    p.add_argument("--rgb-control", dest="rgb_only", action="store_true",
                   help="Equal-step RGB-only comparison using the same camera order")
    print(json.dumps(refine(**vars(p.parse_args()))))
