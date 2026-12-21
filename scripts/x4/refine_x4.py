"""Reduce unsupported foreground opacity, then refit masked X4 images with stereo depth."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from surface_evidence import free_space_votes
from x4.stereo_seeds import capture, load_depth
from x4.train_x4 import image_rgba


def training_evidence(cameras, split, depth_dir, render_size):
    info = json.loads((depth_dir / "metrics.json").read_text())
    held = set(split["holdout_capture_indices"])
    withheld = {name for name in cameras if capture(name) in held}
    if (
        info["split"] != "train"
        or not info["depth_saved"]
        or held != set(info["holdout_times"])
        or withheld != set(split["withheld"])
        or {capture(name) for name in withheld} != held
    ):
        raise ValueError("X4 stereo and checkpoint must use the same training split")
    available = cameras.keys() - withheld - set(split["fully_masked_views"])
    checked = set()
    rows = []
    for row in info["maps"]:
        name, peers = row["name"], row["peers"]
        times = {capture(peer) for peer in peers}
        if (
            name not in available
            or name in checked
            or capture(name) in times
            or len(times) < 2
            or not set(peers) <= available
        ):
            raise ValueError(f"Expected independent X4 training cameras for {name}")
        load_depth(depth_dir, cameras[name], info["size"], render_size)
        checked.add(name)
        rows.append({"view": name, "peers": peers, "capture": capture(name)})
    return {"split": "train", "holdout": sorted(withheld), "maps": rows}


def soften_foreground(logits, front, seen):
    """Retain some opacity for uncertain surfaces, especially opaque thin structures."""
    alpha = 1 / (1 + np.exp(-np.clip(logits.reshape(-1), -30, 30)))
    required = np.where(alpha > 0.75, 6, 3)
    suspect = (front >= required) & (front >= seen * 0.65)
    # Multiply alpha, not logits. Leave unaffected parameters bit-for-bit intact.
    scale = np.maximum(0.08, 0.5 ** (front[suspect] - required[suspect] + 1))
    attenuated = alpha[suspect] * scale
    updated = logits.copy()
    updated.reshape(-1)[suspect] = np.log(attenuated / (1 - attenuated))
    return updated, int(suspect.sum())


def refine(work, training, output, steps):
    from functools import partial

    import mlx.core as mx
    from refine_room import (
        FILE_FIELDS,
        load_colmap_scene,
        model_from,
        save_model_parameters_npz,
    )
    from refine_surfaces import fit
    from x4.floor_support import fill_floor
    from x4.person_evidence import remove_residuals
    from x4.training_runtime import MetalAdam

    start = perf_counter()
    name = "trained_model_params.npz"
    if (
        steps < 0
        or (output / name).exists()
        or (output / "training_summary.json").exists()
    ):
        raise ValueError(
            "Use a fresh output directory and nonnegative refinement steps"
        )
    source = json.loads((training / "training_summary.json").read_text())
    split = json.loads((training / "split.json").read_text())
    size = source["width"]
    if (
        source["normalize_world_space"]
        or source["dataset_type"] != "colmap"
        or size != source["height"]
        or size != split["size"]
    ):
        raise ValueError(
            "Expected a calibrated X4 checkpoint in the original COLMAP coordinate system"
        )
    dataset, depth = work / "colmap", work / "stereo"
    scene = load_colmap_scene(dataset, 1, size, size, normalize_world_space=False)
    cameras = {c.image_name: c for c in scene.cameras}
    info = training_evidence(cameras, split, depth, size)
    maps = info["maps"]
    times = {row["capture"] for row in maps}
    report = {
        "width": size,
        "height": size,
        "normalize_world_space": False,
        "steps": steps,
        "depthMaps": len(maps),
        "depthCaptures": len(times),
        "applied": False,
    }
    output.mkdir(parents=True, exist_ok=True)
    if len(times) < 3:
        report.update(reason="insufficient independent stereo captures")
    else:
        mx.set_cache_limit(2 * 1024**3)
        with np.load(training / name) as data:
            arrays = [data[k] for k in FILE_FIELDS]
            active, maximum = int(data["active_sh_degree"]), int(data["max_sh_degree"])
        xyz, _, log_scales, _, _, logits = arrays
        radius = np.exp(log_scales[0].max(axis=1))
        front, seen = free_space_votes(xyz[0], radius, depth, info)
        arrays[-1], count = soften_foreground(logits, front, seen)
        report.update(splats=len(radius), softenedSplats=count)
        print(json.dumps(report), flush=True)
        if count > 0.12 * len(radius):
            report.update(reason="excessive free-space contradictions")
        elif not count and not steps:
            report.update(reason="no foreground contradictions")
        else:
            model = model_from(arrays)
            if steps:
                valid = [
                    c
                    for c in scene.cameras
                    if c.image_name not in split["fully_masked_views"]
                ]
                fit(
                    model,
                    valid,
                    (size, size),
                    depth,
                    info,
                    steps,
                    active,
                    scene.scene_scale,
                    False,
                    rgba_reader=partial(image_rgba, mask_dir=dataset / "masks"),
                    depth_weight=0.12,
                    optimizer=MetalAdam,
                )
                model, filled = fill_floor(
                    model, valid, depth, info, dataset / "masks", active, size
                )
                train_times = {capture(c.image_name) for c in valid} - set(
                    split["holdout_capture_indices"]
                )
                model, corrected = remove_residuals(work, model, train_times)
                report.update(
                    interpolatedSeeds=filled,
                    personColorsReplaced=corrected,
                    splats=int(model.means.shape[1]),
                )
            report.update(applied=True)
            tmp = output / "pending.npz"
            save_model_parameters_npz(tmp, model, "sh", active, maximum, report)
            tmp.replace(output / name)
    report["seconds"] = round(perf_counter() - start, 2)
    pending = output / "training_summary.tmp"
    pending.write_text(json.dumps(report, indent=2) + "\n")
    pending.replace(output / "training_summary.json")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "training", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--steps", type=int, default=600)
    print(json.dumps(refine(**vars(parser.parse_args()))), flush=True)
