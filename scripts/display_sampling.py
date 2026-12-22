"""Calibrate the projected splat footprint using only the selection exposures.

After model selection, test the same checkpoint against real masked references
at two display scales. Use the chosen setting for thumbnails, film and viewer.
Neither the training objective nor the saved 3D data depends on this pass.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from pixel_fidelity import score_regions, summarize_regions
from x4.active_region import display_variance, render_full
from x4.stereo_seeds import capture

STRENGTHS = (0.0, 0.5, 1.0)


def selection_views(split, limit=12):
    """Balance physical timestamps and directions without looking at image quality."""
    reserved = sorted(split["holdout_capture_indices"])[1::2]
    return spread_views(split, reserved, limit, minimum=2)


def spread_views(split, reserved, limit, minimum=1):
    """Spread views across the given times, with no access to rendered pixels."""
    names = sorted(set(split["withheld"]) - set(split["fully_masked_views"]))
    by_time = {t: [n for n in names if capture(n) == t] for t in reserved}
    by_time = {t: items for t, items in by_time.items() if items}
    if len(by_time) < minimum:
        return []
    if len(by_time) >= limit:
        chosen = np.linspace(0, len(by_time) - 1, limit).round().astype(int)
        return [list(by_time.values())[i][0] for i in chosen]
    # Each timestamp may have up to ten individually calibrated directions.
    quota, remaining = divmod(limit, len(by_time))
    selected = []
    for i, items in enumerate(by_time.values()):
        count = min(len(items), quota + int(i < remaining))
        step = len(items) / count
        indices = np.floor((np.arange(count) + i / len(by_time)) * step).astype(int)
        selected.extend(items[j] for j in indices)
    return selected


def scores(results):
    return {str(s): summarize_regions(results, s)["wholeFrame"] for s in STRENGTHS}


def choose_strength(grids):
    """Minimize pooled colour and gradient error without increasing false detail."""
    if not grids:
        return 0.0
    best, estimate = 0.0, float("inf")
    for s in STRENGTHS:
        errors = []
        for grid in grids:
            stats = grid["scores"][str(s)]
            extra = stats["false_edge_percent"]
            base = grid["scores"]["0.0"]["false_edge_percent"]
            if extra is not None and base is not None and extra > base + max(0.05, 0.10 * base):
                break
            errors.append(10 ** (-stats["psnr"] / 10) + 2 * stats["gradient_rmse"] ** 2)
        if len(errors) == len(grids) and sum(errors) < estimate:
            best, estimate = s, sum(errors)
    return best


def select_filter(work, checkpoint, split):
    import mlx.core as mx
    from refine_room import camera_batch_arrays, load_colmap_scene
    from train_360_points_multiview_3dgs_mlx import load_sh_checkpoint
    from x4.train_x4 import image_rgba, with_observations

    mx.set_cache_limit(768 * 1024**2)
    width, height = split["size"], split.get("height", split["size"])
    data = work / "colmap"
    scene = load_colmap_scene(data, 1, width, height, normalize_world_space=False)
    cameras = {c.image_name: c for c in scene.cameras}
    area = float(np.median([c.K[0, 0] * c.K[1, 1] for c in cameras.values()]))
    if not np.isfinite(area) or area <= 0:
        raise ValueError("Invalid fitted camera focal length")
    names = selection_views(split)
    spec = dict(focalArea=area, strength=0.0)
    report = dict(settings=spec, views=names, grids=[])
    if not names:
        return report
    selected = with_observations(
        [cameras[n] for n in names], split.get("observations"), (width, height)
    )
    with np.load(checkpoint) as saved:
        degree = int(saved["active_sh_degree"])
    model = load_sh_checkpoint(checkpoint, degree)
    proxy = mx.zeros((1, 1, model.means.shape[1], 2), dtype=mx.float32)
    edge = max(width, height)
    for length in sorted({min(960, round(0.6 * edge)), min(1920, edge)}):
        w, h = max(2, round(width * length / edge)), max(2, round(height * length / edge))
        scale = np.array([[w / width], [h / height], [1.0]])
        results = []
        for camera in selected:
            view, _ = camera_batch_arrays([camera], [0])
            k = camera.K * scale
            intrinsics = mx.array(k[None, None], dtype=mx.float32)
            target = image_rgba(camera, w, h, data / "masks")
            valid = target[..., 3] == 255
            if valid.sum() < 256:
                continue
            reference = target[..., :3] / np.float32(255)
            row = {}
            for strength in STRENGTHS:
                variance = display_variance(k, dict(spec, strength=strength))
                render = render_full(
                    model, proxy, view, intrinsics, w, h, 16, degree, preblur=variance
                )
                pixels = np.asarray(render["render_colors"][0])
                stats = score_regions(reference, pixels, valid)
                row[strength] = dict(semantic=stats)
            if stats:
                results.append(row)
        if results:
            report["grids"].append(dict(grid=[w, h], scores=scores(results)))
    spec["strength"] = choose_strength(report["grids"])
    return report


def measure(work, checkpoint, split, output):
    result = select_filter(work, checkpoint, split)
    with output.open("x") as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result["settings"]


def verify_report(work, split, settings):
    """Repeat the decision and check the split without re-rendering a single frame."""
    report = json.loads((work / "display.json").read_text())
    if (
        settings != report["settings"]
        or settings["strength"] != choose_strength(report["grids"])
        or not np.isfinite(settings["focalArea"])
        or settings["focalArea"] <= 0
        or report["views"] != selection_views(split)
    ):
        raise ValueError("Published display settings differ from the selection evidence")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "checkpoint", "split", "output"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--source-review", type=Path)
    args = cli.parse_args()
    split = json.loads(args.split.read_text())
    spec = measure(args.work, args.checkpoint, split, args.output)
    if args.source_review:
        from source_review import review

        review(args.work, args.checkpoint, split, spec, args.source_review)
    print(json.dumps(spec))
