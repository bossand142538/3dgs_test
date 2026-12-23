"""Suppress translucent, angularly large artifacts near a supported 360° walk."""

import numpy as np
from scipy.spatial import cKDTree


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


def training_geometry(work, cameras, info):
    """Infer the near range from a reliable floor without assuming metric units."""
    import pycolmap
    from x4.floor_support import collect_floor

    train = [c for c in cameras if c.image_name not in info["holdout"]]
    sparse = work / "colmap-stereo/sparse"
    if not sparse.is_dir() or not any("_down/" in c.image_name for c in train):
        return
    plane = collect_floor(work / "stereo", info["maps"], train)
    if plane is None:
        return
    initial = pycolmap.Reconstruction(sparse)
    evidence = np.asarray([p.xyz for p in initial.points3D.values()])
    centers = np.array([-c.viewmat[:3, :3].T @ c.viewmat[:3, 3] for c in train])
    return np.unique(np.round(centers, decimals=6), axis=0), plane[2], evidence


def soften_haze(xyz, sigma, logits, geometry):
    if geometry is None:
        return logits, 0
    suspect = haze_mask(xyz, sigma, logits, *geometry)
    updated = logits.copy()
    # Reduce odds by ~3x before refitting. Let the normal depth acceptance
    # checks back off this entire update if held-out quality suffers.
    updated.reshape(-1)[suspect] -= 1.15
    return updated, int(suspect.sum())


def limit_veil(xyz, sigma, logits, geometry):
    """Bound the optical mass of unsupported splats after geometric fitting.

    A very faint Gaussian near the lens can grow during refinement until it
    covers much of the viewport. At a fixed distance its projected area
    scales as (sigma / distance)^2. Cap this area times opacity. Also limit
    very wide off-axis splats, which project abnormally at grazing angles.
    Use training locations and surface anchors exclusively.
    """
    if geometry is None:
        return logits, 0
    centers, height, evidence = geometry
    if len(centers) < 4 or len(evidence) < 32 or not np.isfinite(height) or height <= 0:
        return logits, 0
    alpha = np.exp(-np.logaddexp(0.0, -logits.reshape(-1)))
    idx = np.flatnonzero((alpha < 0.16) & (sigma > 0.006 * height))
    if not len(idx):
        return logits, 0
    distance = cKDTree(centers).query(xyz[idx])[0] / height
    angle = (sigma[idx] / height) / np.maximum(distance, 1.0e-5)
    # Gradually taper the test beyond the immediate camera corridor.
    minimum = 0.115 + 0.145 * np.clip((distance - 0.48) / 0.55, 0.0, 1.0)
    possible = (distance < 1.10) & (angle > minimum)
    if not possible.any():
        return logits, 0
    angle, idx = angle[possible], idx[possible]
    detached = cKDTree(evidence).query(xyz[idx])[0] > 0.025 * height
    cap = np.clip(0.00077 / angle**2, 0.0015, 0.16)
    change = detached & (alpha[idx] > cap * (1 + 1e-6))
    count = int(change.sum())
    if not count or count > 0.01 * len(xyz):
        return logits, 0
    updated = logits.copy()
    updated.reshape(-1)[idx[change]] = np.log(cap[change] / (1 - cap[change]))
    return updated, count
