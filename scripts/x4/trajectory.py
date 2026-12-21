"""Suppress translucent, angularly large artifacts near a supported 360° walk."""

import numpy as np
from scipy.spatial import cKDTree
from x4.floor_support import collect_floor


def growth_range(cameras, points):
    """Estimate a near range from training positions and the observed 360° surfaces."""
    if len(points) < 32 or not any("_down/" in c.image_name for c in cameras):
        return 0.0
    centers = np.array([-c.viewmat[:3, :3].T @ c.viewmat[:3, 3] for c in cameras])
    centers = np.unique(np.round(centers, 5), axis=0)
    if len(centers) < 4:
        return 0.0
    radius = 1.1 * np.linalg.norm(centers - centers.mean(axis=0), axis=1).max()
    # On long walks, camera travel can dwarf the size of the room. Do not
    # let the near correction grow past repeatedly observed scene surfaces.
    distances = cKDTree(centers).query(points[:: max(1, len(points) // 20000)])[0]
    return float(min(0.37 * radius, np.percentile(distances, 10)))


def scale_growth(gradient, means, view, limit):
    """Adapt the Pixel-GS depth factor (Eq. 10) only to split/clone statistics."""
    import mlx.core as mx

    if limit <= 0:
        return gradient
    row = view[0, 0, 2]
    z = mx.sum(means * row[:3], axis=-1) + row[3]
    factor = mx.square(mx.clip(z / limit, 0.0, 1.0))
    return gradient * factor[:, None, :, None]


def haze_mask(xyz, sigma, logits, centers, height, evidence):
    """Protect observed or opaque surfaces and points far from the camera path."""
    clear = np.zeros(len(xyz), dtype=bool)
    if (
        not len(centers)
        or len(evidence) < 32
        or not np.isfinite(height)
        or height <= 0
        or not len(xyz)
    ):
        return clear
    # The most disruptive floaters are individually very faint, yet cover
    # large solid angles near the viewer. Ignore tiny or opaque structures.
    alpha = np.exp(-np.logaddexp(0.0, -logits.reshape(-1)))
    candidates = np.flatnonzero(alpha < 0.15)
    if not candidates.size:
        return clear
    dist = cKDTree(centers).query(xyz[candidates])[0]
    broad = sigma[candidates] > 0.15 * dist
    close = candidates[broad & (dist < 0.55 * height)]
    if not close.size:
        return clear
    # Keep splats anchored to a coloured track or a validated stereo surface.
    # Include only training evidence, irrespective of the virtual lens.
    separation = cKDTree(evidence).query(xyz[close])[0]
    clear[close[separation > 0.025 * height]] = True
    # An implausibly broad correction suggests unreliable scene scale.
    return clear if clear.sum() <= 0.01 * len(clear) else np.zeros_like(clear)


def soften_haze(work, xyz, sigma, logits, cameras, info):
    """Infer the near range from a reliable floor without assuming metric units."""
    import pycolmap

    train = [c for c in cameras if c.image_name not in info["holdout"]]
    sparse = work / "colmap-stereo/sparse"
    if not sparse.is_dir() or not any("_down/" in c.image_name for c in train):
        return logits, 0
    plane = collect_floor(work / "stereo", info["maps"], train)
    if plane is None:
        return logits, 0
    initial = pycolmap.Reconstruction(sparse)
    evidence = np.asarray([p.xyz for p in initial.points3D.values()])
    centers = np.array([-c.viewmat[:3, :3].T @ c.viewmat[:3, 3] for c in train])
    suspect = haze_mask(xyz, sigma, logits, centers, plane[2], evidence)
    updated = logits.copy()
    # Reduce odds by ~3x before refitting. Let the normal depth acceptance
    # checks back off this entire update if held-out quality suffers.
    updated.reshape(-1)[suspect] -= 1.15
    return updated, int(suspect.sum())
