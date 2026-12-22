"""Audit only visible surfaces next to masked people, on independent test exposures.

Never used during training or selection. No source crop, detection or modified
RGB leaves the temporary audit directory. A hidden surface has no ground truth.
"""

import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from inspection_views import Shot, transform
from region_quality import score_regions, summarize_regions
from verify_scene import digest, write_json
from x4.evaluate_cleanup import trajectory_alignment
from x4.human_volume import boundary_points, geometry_cameras, locate
from x4.occlusion_evidence import fixed_foreground, foreground_masks
from x4.occlusion_inputs import extract, read_sources, sensor_grid
from x4.occlusion_tracks import visible_photo
from x4.stereo_seeds import capture


def observations(work, frame, volumes, test, held, folder, side=576):
    source = read_sources(work)
    images = {im.name: im for im in source.images.values()}
    excluded = {capture(name) for name in images} - test
    views = extract(work, folder, frame, volumes, excluded, side)
    if not views:
        return []
    if not {p.time for p in views} <= test <= held:
        raise ValueError("Only common withheld test frames may be inspected")
    subprocess.run(
        [sys.executable, Path(__file__).with_name("person_edges.py"), "--observations", folder],
        check=True,
    )
    masks = foreground_masks(folder, views, side)
    carrier = fixed_foreground(work, held)
    pairs = []
    for pose in views:
        if pose.name not in masks:
            continue
        image = cv2.imread(str(folder / (pose.name + ".png")))
        valid = cv2.imread(str(folder / (pose.name + "-valid.png")), 0)
        key = pose.source.split("/")[0]
        im = images[pose.source]
        if carrier:
            path = work / "moving" / key / f"{pose.time:04d}.png"
        else:
            path = work / "feature-masks" / (pose.source + ".png")
        coarse = cv2.imread(str(path), 0)
        if coarse is None:
            raise FileNotFoundError(path)
        grid, inside = sensor_grid(pose, side, im, source.cameras[im.camera_id], coarse.shape)
        covered = cv2.remap(coarse, grid, None, cv2.INTER_NEAREST) > 0
        valid[~inside] = 0
        if carrier:
            fixed = cv2.remap(carrier[key], grid, None, cv2.INTER_NEAREST) > 0
            valid[fixed] = 0
        else:
            covered = ~covered
        hull = boundary_points(frame, volumes[pose.region])
        shot = visible_photo(pose, image, valid, masks[pose.name], hull, erosion=7)
        if shot is None:
            continue
        # Restrict to suspected false positives of the *original* mask.
        # Do not select pixels based on the rendered colour of either model.
        seen = shot.clear & shot.candidate & covered
        if seen.sum() < 256:
            continue
        view = Shot(
            pose.name,
            str(pose.region),
            pose.time,
            pose.center,
            pose.rotation,
            pose.intrinsic(side),
            (side, side),
        )
        pairs.append((view, image[:, :, ::-1].astype("f4") / 255.0, seen))
    return pairs


def score(checkpoint, pairs, alignment=None):
    import mlx.core as mx
    from refine_room import render
    from train_360_points_multiview_3dgs_mlx import load_sh_checkpoint

    with np.load(checkpoint) as data:
        degree = int(data["active_sh_degree"])
    model = load_sh_checkpoint(checkpoint, degree)
    proxy = mx.zeros((1, 1, model.means.shape[1], 2))
    by_region = {}
    for view, target, valid in pairs:
        eye, axes, _ = transform(view, alignment) if alignment else (view.eye, view.axes, 1.0)
        matrix = np.eye(4)
        matrix[:3, :3], matrix[:3, 3] = axes, -axes @ eye
        v = mx.array(matrix[None, None], mx.float32)
        k = mx.array(view.k[None, None], mx.float32)
        pixels, _, alpha = render(model, v, k, *view.size, proxy, True, degree, with_alpha=True)
        rendered = np.clip(np.asarray(pixels[0]), 0.0, 1.0)
        metrics = score_regions(target, rendered, valid, np.zeros(valid.shape, np.uint8))
        if not metrics:
            continue
        transparent = int(((np.asarray(alpha[0]) < 0.65) & valid).sum())
        row = dict(
            time=view.time,
            seen=int(valid.sum()),
            lowAlpha=transparent,
            model=dict(semantic=metrics),
        )
        by_region.setdefault(view.group, []).append(row)
    result = {}
    for group, rows in by_region.items():
        total = sum(r["seen"] for r in rows)
        result[group] = dict(
            **summarize_regions(rows, "model")["wholeFrame"],
            times=sorted({r["time"] for r in rows}),
            lowAlphaPercent=100 * sum(r["lowAlpha"] for r in rows) / total,
        )
    return result


def review_boundaries(old, work, before, after, output):
    selection = json.loads((output / "metrics.json").read_text())
    held = set(selection["holdout_times"])
    test = set(selection["test"]["times"])
    depth = json.loads((work / "stereo/metrics.json").read_text())
    if not test <= set(depth["holdout_times"]) or depth["split"] != "train":
        raise ValueError("Evaluation times overlap training")
    frame, volumes, _ = locate(work, depth)
    with TemporaryDirectory(dir=output) as tmp:
        pairs = (
            observations(work, frame, volumes, test, held, Path(tmp) / "crops") if volumes else []
        )

    def indexed(folder):
        return {c.image_name: c for c in geometry_cameras(folder, set())}

    summary = dict(
        rule="Clear pixels on both independent fine masks, originally covered by the person mask. Does not score surfaces hidden behind a person.",
        testTimes=sorted(test),
        regions=len(volumes),
        views=len(pairs),
        before=digest(before),
        after=digest(after),
    )
    if pairs:
        alignment = trajectory_alignment(indexed(old), indexed(work), held)
        summary.update(baseline=score(before, pairs, alignment), enhanced=score(after, pairs))
    write_json(output / "boundary-review.json", summary)
    return summary
