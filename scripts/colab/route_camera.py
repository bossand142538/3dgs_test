"""Choose a level, supported direction for X4 playback without changing fitted poses."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from train_data import capture


def guidance(views, data, prep, source):
    """Return a separate set of playback views. Training and test matrices are immutable."""
    times = prep.get("registered_timestamps")
    group = sorted(
        (v for v in views if capture(v)[1] == "a_mid"),
        key=lambda v: capture(v)[0],
    )
    if not times or len(group) < 8:
        return views, None
    import pycolmap
    from x4.flight_direction import guided_rotations
    from x4.flight_horizon import horizon

    ids = np.array([capture(v)[0] for v in group])
    clock = np.array([times[str(i)] for i in ids])
    poses = np.linalg.inv(np.stack([v.matrix for v in group]).astype(float))
    c2w, centers = poses[:, :3, :3], poses[:, :3, 3]
    down, sensor = horizon(source, clock, c2w)
    scene = pycolmap.Reconstruction(data / "sparse")
    aimed, report = guided_rotations(scene, ids, centers, c2w, clock, world_down=down)
    if report is None:
        return views, None
    if down is not None:
        pitch = np.degrees(np.arcsin(np.clip(c2w[:, :, 2] @ down, -1, 1)))
        report.update(
            horizon=sensor,
            up=(-down).tolist(),
            original_pitch_median=float(np.median(pitch)),
            pitch=2.0,
        )
    poses[:, :3, :3] = aimed
    matrices = np.linalg.inv(poses).astype("f4")
    by_name = {v.image_name: matrix for v, matrix in zip(group, matrices, strict=True)}
    oriented = [
        replace(v, matrix=by_name[v.image_name]) if v.image_name in by_name else v
        for v in views
    ]
    return oriented, report


def gallery(views, prep):
    core = set(prep["core_indices"])
    group = sorted(
        (v for v in views if capture(v)[1] == "a_mid" and capture(v)[0] in core),
        key=lambda v: capture(v)[0],
    )
    if not group:
        raise ValueError("No preview camera in the core interval")
    indices = np.linspace(0, len(group) - 1, min(8, len(group))).round().astype(int)
    return [group[i] for i in indices]


def render_views(splats, views, args, degree, source):
    """Render both the 24 fps movie and the eight thumbnails from the same path."""
    import math
    from pathlib import Path

    import torch
    from large_job import read_json
    from PIL import Image
    from train import make_preview, pixels, render

    prep = read_json(args.data.parent / "preparation.json")
    oriented, report = guidance(views, args.data, prep, source)
    result = make_preview(splats, oriented, args, degree)
    if report:
        result["guidance"] = report
    selected = gallery(oriented, prep)
    poses = {}
    # Match the square thumbnail's vertical field of view to the walk camera.
    side = 480
    f = side / (2 * math.tan(math.radians(76) / 2))
    k = torch.tensor(
        [[f, 0, side / 2], [0, f, side / 2], [0, 0, 1]],
        device="cuda",
        dtype=torch.float32,
    )
    with torch.no_grad():
        for view in selected:
            frame, _ = render(splats, torch.from_numpy(view.matrix).cuda(), k, side, side, degree)
            path = args.out / "viewer-thumbs" / Path(view.image_name).with_suffix(".webp")
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(pixels(frame)).save(path, quality=85)
            poses[view.image_name] = {
                "look": view.matrix[2, :3].tolist(),
                "up": (-view.matrix[1, :3]).tolist(),
            }
    result["gallery"] = poses
    return result
