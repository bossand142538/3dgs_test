"""Repair low-opacity patches below the rig only on a well-supported stereo plane."""

from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from x4.stereo_seeds import capture


def dominant_floor(points, centers, down, timestamps):
    """Find a dominant horizontal surface underneath a mostly level walk."""
    down = down / max(np.linalg.norm(down), 1e-8)
    center = np.median(centers, axis=0)
    height = np.percentile((points - center) @ down, 70)
    if height <= 0:
        return None
    rng = np.random.default_rng(33)
    best = None
    votes = 0
    for _ in range(100):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        normal /= max(np.linalg.norm(normal), 1e-12)
        normal *= np.sign(normal @ down)
        if normal @ down < 0.95 or (a - center) @ normal < 0.75 * height:
            continue
        inliers = abs(points @ normal - a @ normal) < height * 0.035
        if inliers.sum() > votes:
            votes, best = int(inliers.sum()), inliers
    if votes < 0.4 * len(points) or len(np.unique(timestamps[best])) < 6:
        return None
    cloud = points[best]
    origin = cloud.mean(axis=0)
    _, basis = np.linalg.eigh(np.cov(cloud.T))
    normal = basis[:, 0] * np.sign(basis[:, 0] @ down)
    distances = (origin - centers) @ normal
    height = np.median(distances)
    if (
        height <= 0
        or normal @ down < 0.95
        or np.mean(abs(distances / height - 1) < 0.15) < 0.9
    ):
        return None
    return origin, normal, height, cloud


def collect_floor(depth_dir, rows, cameras):
    samples = []
    times = []
    perspective = bool(cameras) and all("/" not in cam.image_name for cam in cameras)
    down_rows = [row for row in rows if perspective or "_down/" in row["view"]]
    mid = [cam.viewmat[1, :3] for cam in cameras if perspective or "_mid/" in cam.image_name]
    if not mid or len({row["capture"] for row in down_rows}) < 6:
        return None
    indices = (
        np.linspace(0, len(down_rows) - 1, min(len(down_rows), 192)).round().astype(int)
    )
    for i in indices:
        row = down_rows[i]
        with np.load(depth_dir / Path(row["view"]).with_suffix(".npz")) as field:
            z = field["depth"]
            y, x = np.nonzero(z)
            if perspective:
                # Perspective cameras have no dedicated nadir view. Restrict
                # floor hypotheses to downward-looking rays near the lower edge.
                keep = y > z.shape[0] * .75
                y, x = y[keep], x[keep]
                if not len(x):
                    continue
            choose = np.linspace(0, len(x) - 1, min(256, len(x)), dtype=int)
            y, x = y[choose], x[choose]
            ray = np.column_stack([x, y, np.ones(len(x))]) @ np.linalg.inv(field["K"]).T
            samples.append(
                (ray * z[y, x, None] - field["translation"]) @ field["rotation"]
            )
            times.extend([row["capture"]] * len(x))
    if len(samples) < 6:
        return None
    down = np.mean(mid, axis=0)
    if np.linalg.norm(down) < .75:
        return None
    centers = np.array([-cam.viewmat[:3, :3].T @ cam.viewmat[:3, 3] for cam in cameras])
    return dominant_floor(np.concatenate(samples), centers, down, np.asarray(times))


def fill_floor(model, cameras, depth_dir, info, masks, degree, size):
    import mlx.core as mx
    from refine_room import FIELDS, camera_batch_arrays, model_from, render

    train = [cam for cam in cameras if cam.image_name not in info["holdout"]]
    if not any("_down/" in cam.image_name for cam in train):
        return model, 0
    plane = collect_floor(depth_dir, info["maps"], train)
    if plane is None:
        return model, 0
    origin, normal, height, cloud = plane
    # Build a common grid in the fitted plane. Limit work for long recordings.
    axis = np.eye(3)[np.argmin(abs(normal))]
    axis = np.cross(axis, normal)
    axis /= np.linalg.norm(axis)
    basis = np.stack([axis, np.cross(normal, axis)])
    spacing = 0.012 * height
    down = [cam for cam in train if "_down/" in cam.image_name]
    indices = np.linspace(0, len(down) - 1, min(len(down), 192)).round().astype(int)
    views = sorted((down[i] for i in indices), key=lambda cam: capture(cam.image_name))
    proxy = mx.zeros((1, 1, model.means.shape[1], 2))
    samples = {}
    inverse = []
    side = 384
    for cam in views:
        k = cam.K.copy()
        k[:2] *= side / size
        view, _ = camera_batch_arrays([cam], [0])
        _, inv, alpha = render(
            model,
            view,
            mx.array(k[None, None]),
            side,
            side,
            proxy,
            with_depth=True,
            sh_degree=degree,
            with_alpha=True,
        )
        inverse.append(np.asarray(inv[0]).astype("f2"))
        y, x = np.nonzero(np.asarray(alpha[0]) < 0.68)
        if not len(x):
            continue
        rotation, translation = cam.viewmat[:3, :3], cam.viewmat[:3, 3]
        eye = -rotation.T @ translation
        rays = (
            np.column_stack([x + 0.5, y + 0.5, np.ones(len(x))])
            @ np.linalg.inv(k).T
            @ rotation
        )
        rays = rays[(rays @ normal) > 0.68 * np.linalg.norm(rays, axis=1)]
        xyz = eye + rays * (((origin - eye) @ normal) / (rays @ normal))[:, None]
        keys = np.rint((xyz - origin) @ basis.T / spacing).astype("i4")
        samples.setdefault(capture(cam.image_name), []).append(keys)
    if not samples:
        return model, 0
    cells = [np.unique(np.concatenate(group), axis=0) for group in samples.values()]
    keys, counts = np.unique(np.concatenate(cells), axis=0, return_counts=True)
    xyz = origin + (keys[counts >= 2] * spacing) @ basis
    xyz = xyz[cKDTree(cloud).query(xyz)[0] < 0.2 * height]
    if not len(xyz) or len(xyz) > 50000:
        return model, 0
    keep, rgb = floor_colors(xyz, views, inverse, masks, size, height)
    n = int(keep.sum())
    if not n or n > 0.12 * model.means.shape[1]:
        return model, 0
    # Sit behind the observed floor, preserving any existing fine texture.
    positions = xyz[keep] + (0.025 * height) * normal
    rotation = Rotation.from_matrix(np.vstack([basis, normal]).T).as_quat()[
        [3, 0, 1, 2]
    ]
    extra = (
        positions,
        np.tile(rotation, (n, 1)),
        np.tile(np.log(spacing * np.array([1.15, 1.15, 0.15])), (n, 1)),
        (rgb - 0.5) / 0.2820947918,
        np.zeros((n, *model.features_rest.shape[2:])),
        np.zeros(n),
    )
    return model_from(
        [
            np.concatenate(
                [np.asarray(getattr(model, key)), a.astype("f4")[None]], axis=1
            )
            for key, a in zip(FIELDS, extra, strict=True)
        ]
    ), n


def floor_colors(xyz, views, inverse, masks, size, height):
    """Require similar unmasked colors at distinct times and camera positions."""
    colors = np.zeros((len(xyz), 3), dtype=np.float32)
    anchor = np.zeros_like(xyz)
    last = np.full(len(xyz), -1)
    count = np.zeros(len(xyz), dtype=int)
    for cam, inv in zip(views, inverse, strict=True):
        time = capture(cam.image_name)
        r, t = cam.viewmat[:3, :3], cam.viewmat[:3, 3]
        eye = -r.T @ t
        z = (xyz @ r.T + t) @ cam.K.T
        uv = z[:, :2] / np.maximum(z[:, 2:], 1e-6)
        ids = np.flatnonzero(
            (z[:, 2] > 0)
            & (uv.min(1) > 2)
            & (uv.max(1) < size - 2)
            & (np.linalg.norm(xyz - eye, axis=1) < 2.3 * height)
            & (time != last)
            & ((count == 0) | (np.linalg.norm(anchor - eye, axis=1) > 0.06 * height))
        )
        if not len(ids):
            continue
        path = masks / (cam.image_name + ".png")
        valid = cv2.erode(cv2.imread(str(path), 0), np.ones((9, 9), np.uint8))
        x, y = (uv[ids] * valid.shape[0] / size).astype(int).T
        u, v = (uv[ids] * inv.shape[0] / size).astype(int).T
        # Avoid borrowing colors from closer furniture in front of the plane.
        ok = (valid[y, x] > 128) & (inv[v, u] * z[ids, 2] < 1.18)
        ids = ids[ok]
        if not len(ids):
            continue
        raw = cv2.imread(str(cam.image_path))
        rgb = raw[y[ok], x[ok], ::-1].astype("f4") / 255
        new = count[ids] == 0
        anchor[ids[new]] = eye
        agrees = new | (
            abs(rgb - colors[ids] / np.maximum(1, count[ids, None])).max(1) < 0.12
        )
        last[ids[agrees]] = time
        colors[ids[agrees]] += rgb[agrees]
        count[ids[agrees]] += 1
    keep = count >= 2
    return keep, colors[keep] / count[keep, None]
