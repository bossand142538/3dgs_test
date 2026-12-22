"""Penalize near opacity where repeated camera rays observe open sky.

These are one-sided empty-space constraints. They neither prescribe a sky
colour nor create geometry or metric depths in unmeasured parts of the scene.
"""

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from scipy.spatial import cKDTree

from x4.background import open_sky
from x4.stereo_seeds import capture


def confirmed(photo, mask, k, rotation, eye, index, positions, colors):
    """Check the actual colour and direction of this exposure, clear of edges."""
    h, w = mask.shape
    safe = cv2.erode(open_sky(photo, mask).astype("u1"), np.ones((5, 5), "u1"))
    y, x = np.nonzero(safe)
    out = np.zeros_like(safe)
    if not len(x):
        return out
    rays = np.column_stack([x + 0.5, y + 0.5, np.ones(len(x))]) @ np.linalg.inv(k).T @ rotation
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    # Querying by bearing gives a candidate, but confirm in camera space.
    _, ids = index.query(rays)
    local = positions[ids] - eye
    local /= np.maximum(1e-9, np.linalg.norm(local, axis=1, keepdims=True))
    good = np.sum(local * rays, axis=1) > np.cos(0.0145)
    good &= np.max(abs(photo[y, x, ::-1] - colors[ids].astype(float)), axis=1) < 25
    out[y[good], x[good]] = 1
    return out


def record(path, work, cameras, held, samples, size, limit):
    """Store a compact, training-only support map independent of render size."""
    if (samples[:, 7] < 3).any() or not limit > 0:
        raise ValueError("Unsupported sky direction")
    index = cKDTree(samples[:, 8:11])
    source = work / "colmap-stereo"

    def read(camera):
        name = camera.image_name
        if capture(name) in held:
            raise ValueError("Sky constraint includes a withheld time")
        photo = cv2.imread(str(source / "images" / name), cv2.IMREAD_REDUCED_COLOR_4)
        raw = cv2.imread(str(source / "masks" / (name + ".png")), 0)
        if photo is None or raw is None:
            raise FileNotFoundError(name)
        valid = cv2.resize(raw, size, interpolation=cv2.INTER_AREA) == 255
        pixel = cv2.resize(photo, size, interpolation=cv2.INTER_AREA)
        k = camera.K * np.array([[size[0] / raw.shape[1]], [size[1] / raw.shape[0]], [1.0]])
        rotation = camera.viewmat[:3, :3]
        eye = -rotation.T @ camera.viewmat[:3, 3]
        seen = confirmed(pixel, valid, k, rotation, eye, index, samples[:, :3], samples[:, 3:6])
        return name, np.packbits(seen), int(seen.sum())

    with ThreadPoolExecutor(4) as pool:
        rows = [v for v in pool.map(read, cameras) if v[-1] >= 256]
    if len(rows) < 3:
        return None
    names, bits, counts = zip(*rows, strict=True)
    with path.open("xb") as stream:
        np.savez(
            stream, names=names, packed=np.stack(bits), grid=size, limit=limit, held=sorted(held)
        )
    return dict(views=len(rows), pixels=sum(counts), grid=tuple(map(int, size)), limit=float(limit))


def load(path, split):
    with np.load(path, allow_pickle=False) as data:
        names = data["names"].tolist()
        held = set(split["holdout_capture_indices"])
        if (
            len(set(names)) != len(names)
            or set(data["held"]) != held
            or any(capture(n) in held for n in names)
            or set(names) & set(split["fully_masked_views"])
        ):
            raise ValueError("Sky evidence and training split do not agree")
        w, h = map(int, data["grid"])
        minimum = float(data["limit"])
        if not np.isfinite(minimum) or minimum <= 0 or min(w, h) <= 0 or max(w, h) > 512:
            raise ValueError("Invalid sky constraint")
        masks = np.unpackbits(data["packed"], axis=1, count=w * h).reshape(len(names), h, w)
    return dict(zip(names, masks, strict=True)), minimum


def penalty(inverse, visible, limit):
    """Free space up to a conservative distance. Zero gradient farther away."""
    import mlx.core as mx

    excess = mx.maximum(0.0, inverse * limit - 1.0)
    return mx.sum(mx.log1p(excess * excess) * visible) / mx.maximum(
        mx.sum(visible), 0.12 * visible.size
    )
