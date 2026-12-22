"""Estimate a scale and orientation from stereo for locating people and floaters."""

from pathlib import Path

import numpy as np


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
