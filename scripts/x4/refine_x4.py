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
from x4.train_x4 import image_rgba, with_observations


def training_evidence(cameras, split, depth_dir, render_size, on_depth=None):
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
        depth = load_depth(depth_dir, cameras[name], info["size"], render_size)
        if on_depth is not None:
            on_depth(name, depth)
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


def save_stage(folder, model, degree, maximum, report):
    """Publish a complete checkpoint and its summary only in a new directory."""
    from studio_checkpoint import save_checkpoint

    name = "trained_model_params.npz"
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / name).exists() or (folder / "training_summary.json").exists():
        raise ValueError(f"Refusing to replace a previous model at {folder}")
    if model is not None:
        tmp = folder / "pending.npz"
        save_checkpoint(tmp, model, "sh", degree, maximum, report)
        tmp.replace(folder / name)
    pending = folder / "training_summary.tmp"
    pending.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    pending.replace(folder / "training_summary.json")


def remove_people(work, model, valid, split):
    """Only subtract person geometry. RGB and geometry must come from training."""
    from x4.person_evidence import remove_residuals
    from x4.repair import repair

    original = int(model.means.shape[1])
    model, occlusions, removed = repair(work, model)
    if not occlusions["volumes"] and (work / "moving").is_dir():
        train_times = {capture(c.image_name) for c in valid} - set(split["holdout_capture_indices"])
        model, removed = remove_residuals(work, model, train_times)
        count = len(removed)
        occlusions["removed"] += count
        occlusions["residuals"] = count
    remaining = int(model.means.shape[1])
    if original - remaining != occlusions["removed"]:
        raise ValueError("Person filtering must be strictly subtractive")
    return model, removed, dict(
        interpolatedSeeds=0,
        personColorsReplaced=0,
        occlusionRepair=occlusions,
        splats=remaining,
    )


def refit(work, scene, model, info, valid, masks, active, report, sky_evidence=None):
    """Update existing splats in place without growing, dropping or reordering them."""
    from functools import partial

    import mlx.core as mx
    from refine_surfaces import fit
    from x4.training_runtime import MetalAdam
    from x4.trajectory import limit_veil, soften_haze, training_geometry

    if report["depthCaptures"] < 3:
        report.update(reason="insufficient independent stereo captures")
        return None
    rig = (work / "moving").is_dir()
    depth = work / "stereo"
    xyz = np.asarray(model.means)[0]
    logits = np.asarray(model.opacity_logits)
    radius = np.exp(np.asarray(model.log_scales)[0].max(axis=1))
    front, seen = free_space_votes(xyz, radius, depth, info)
    updated, count = soften_foreground(logits, front, seen)
    haze = 0
    geometry = None
    if rig:
        geometry = training_geometry(work, valid, info)
        adjusted, haze = soften_haze(xyz, radius, logits, geometry)
        # Do not apply both reductions to the same splat.
        updated = np.minimum(updated, adjusted)
        count = int(np.count_nonzero(updated < logits))
    report.update(softenedSplats=count, nearCameraSplats=haze)
    print(json.dumps(report), flush=True)
    if count > 0.12 * len(radius):
        report.update(reason="excessive free-space contradictions")
        return None
    if not count and not report["steps"]:
        report.update(reason="no foreground contradictions")
        return None
    model.opacity_logits = mx.array(updated)
    if report["steps"]:
        # Perspective ground at grazing angles needs extra coverage. On rigs,
        # preserve the appearance when only a subset of directions is revisited.
        high = not rig and max(report["width"], report["height"]) > 1600
        report.update(
            coverageWeight=0.0 if rig else 2.15,
            depthWeight=0.12 if rig else 0.115,
            appearanceStep=0.32 if rig else (0.55 if high else 1.0),
            distributionWeight=0.068 if high else 0.0,
        )
        fit(
            model,
            valid,
            (report["width"], report["height"]),
            depth,
            info,
            report["steps"],
            active,
            scene.scene_scale,
            False,
            rgba_reader=partial(image_rgba, mask_dir=masks),
            depth_weight=report["depthWeight"],
            optimizer=MetalAdam,
            coverage_weight=report["coverageWeight"],
            appearance_step=report["appearanceStep"],
            distribution_weight=report["distributionWeight"],
            sky_evidence=sky_evidence,
        )
    if geometry is not None:
        capped, report["limitedVeils"] = limit_veil(
            np.asarray(model.means[0]),
            np.exp(np.asarray(model.log_scales[0]).max(axis=1)),
            np.asarray(model.opacity_logits),
            geometry,
        )
        model.opacity_logits = mx.array(capped)
    if model.means.shape[1] != report["splats"]:
        raise ValueError("Depth fitting changed the number of repaired splats")
    report.update(applied=True)
    return model


def refine(work, training, output, steps, repair_output=None):
    import mlx.core as mx
    from refine_room import FILE_FIELDS, load_colmap_scene, model_from
    from verify_scene import digest

    start = perf_counter()
    name = "trained_model_params.npz"
    if steps < 0 or repair_output == output:
        raise ValueError("Expected non-negative steps and separate checkpoint paths")
    source = json.loads((training / "training_summary.json").read_text())
    split = json.loads((training / "split.json").read_text())
    size = source["width"]
    height = source["height"]
    if (
        source["normalize_world_space"]
        or source["dataset_type"] != "colmap"
        or height != split.get("height", split["size"])
        or size != split["size"]
    ):
        raise ValueError(
            "Expected a calibrated checkpoint in the original COLMAP coordinate system"
        )
    dataset = work / "colmap"
    scene = load_colmap_scene(dataset, 1, size, height, normalize_world_space=False)
    cameras = {c.image_name: c for c in scene.cameras}
    info = training_evidence(cameras, split, work / "stereo", (size, height))
    mx.set_cache_limit(2 * 1024**3)
    with np.load(training / name) as data:
        model = model_from([data[k] for k in FILE_FIELDS])
        active, maximum = int(data["active_sh_degree"]), int(data["max_sh_degree"])
    valid = [c for c in scene.cameras if c.image_name not in split["fully_masked_views"]]
    valid = with_observations(valid, split.get("observations"), (size, height))
    masks = work / "colmap-stereo/masks"
    if not masks.is_dir():
        masks = dataset / "masks"
    model, removed, repair = remove_people(work, model, valid, split)
    base = dict(
        width=size,
        height=height,
        normalize_world_space=False,
        steps=0,
        depthMaps=len(info["maps"]),
        depthCaptures=len({row["capture"] for row in info["maps"]}),
        softenedSplats=0,
        nearCameraSplats=0,
        onlyRepair=True,
        applied=True,
        **repair,
        seconds=round(perf_counter() - start, 2),
    )
    report = dict(base, steps=steps, onlyRepair=False, applied=False)
    if repair_output is not None:
        save_stage(repair_output, model, active, maximum, base)
        with (repair_output / "removed-indices.npy").open("xb") as stream:
            np.save(stream, removed, allow_pickle=False)
        report["orderedBaseSHA256"] = digest(repair_output / name)
    sky_evidence = None
    if split.get("skyEvidence"):
        from x4.sky_guard import load

        evidence = Path(split["checkpoint"]).parent / "sky-evidence.npz"
        if digest(evidence) != split["skyEvidence"]:
            raise ValueError("Training sky observations changed before refitting")
        sky_evidence = load(evidence, split)
        report["skyTrainingViews"] = len(sky_evidence[0])
    result = refit(work, scene, model, info, valid, masks, active, report, sky_evidence)
    report["seconds"] = round(perf_counter() - start, 2)
    save_stage(output, result, active, maximum, report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "training", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--repair-output", type=Path)
    print(json.dumps(refine(**vars(parser.parse_args()))), flush=True)
