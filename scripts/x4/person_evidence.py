"""Suppress clothing colors surviving inside persistent 3D silhouettes on X4."""

from pathlib import Path

import cv2
import mlx.core as mx
import numpy as np
import pycolmap
from scipy.spatial import cKDTree

from x4.stereo_seeds import capture


@mx.compile
def project(xyz, pose, k, image):
    """Sample packed mask/RGB with the calibrated OPENCV_FISHEYE model."""
    p = xyz @ pose[:, :3].T + pose[:, 3]
    r = mx.maximum(1e-7, mx.linalg.norm(p[:, :2], axis=-1))
    theta = mx.arctan2(r, p[:, 2])
    u = theta * theta
    gain = theta * (1 + u * (k[4] + u * (k[5] + u * (k[6] + u * k[7])))) / r
    uv = p[:, :2] * gain[:, None] * k[:2] + k[2:4]
    side = image.shape[0]
    valid = (theta < 1.63) & mx.all((uv >= 0) & (uv < side), axis=-1)
    x, y = mx.clip(uv, 0, side - 1).astype(mx.int32).T
    return valid, image[y, x]


@mx.compile
def accumulate(xyz, eye, hit, votes, rays):
    d = eye - xyz
    unit = d / mx.maximum(mx.linalg.norm(d, axis=-1, keepdims=True), 1e-7)
    return votes + hit, rays + mx.where(hit[:, None], unit, 0)


def candidates(core, rays, support, n):
    # A point on the background behind a person may project into the mask
    # repeatedly along one ray. Require parallax and veto observed colors.
    coherence = np.linalg.norm(rays, axis=1) / np.maximum(core, 1)
    return (
        (core >= max(8, n / 3))
        & (coherence < np.cos(np.deg2rad(12)))
        & (support < n / 10)
    )


def training_pairs(raw, times):
    by_time = {}
    for im in raw.images.values():
        t = capture(im.name)
        if t in times:
            by_time.setdefault(t, {})[Path(im.name).parent.name] = im
    paired = [pair for _, pair in sorted(by_time.items()) if pair.keys() == {"a", "b"}]
    indices = np.linspace(0, len(paired) - 1, min(64, len(paired))).round().astype(int)
    return [paired[i] for i in indices]


def remove_residuals(work, model, times):
    """Interpolate only a small, strongly supported subset after fitting."""
    from refine_room import FIELDS, model_from

    models = [
        pycolmap.Reconstruction(d)
        for d in (work / "sfm/sparse").glob("*")
        if (d / "images.bin").is_file()
    ]
    if not models or not (work / "moving").is_dir():
        return model, 0
    raw = max(models, key=lambda m: m.num_reg_frames())
    pairs = training_pairs(raw, times)
    n = len(pairs)
    if n < 16:
        return model, 0
    masks, fixed = {}, {}
    for lens in "ab":
        for pair in pairs:
            t = capture(pair[lens].name)
            path = work / "moving" / lens / f"{t:04}.png"
            mask = cv2.imread(str(path), 0)
            if mask is None:
                return model, 0
            masks[lens, t] = mask
        # Exclude the operator, who stays fixed relative to the lens.
        counts = sum(
            (m > 128).astype(np.uint8) for (side, _), m in masks.items() if side == lens
        )
        fixed[lens] = cv2.dilate(np.uint8(counts > n / 2), np.ones((23, 23), np.uint8))

    xyz = model.means[0]
    size = len(xyz)
    rgb = model.features_dc[0] * 0.2820947918 + 0.5
    core, support, masked = [mx.zeros(size, mx.int32) for _ in range(3)]
    rays = mx.zeros((size, 3))
    vertical = []
    for pair in pairs:
        hit, seen, inside = [mx.zeros(size, mx.bool_) for _ in range(3)]
        for lens, im in pair.items():
            cam = raw.cameras[im.camera_id]
            mask = masks[lens, capture(im.name)]
            photo = cv2.imread(
                str(work / "sfm/images" / im.name), cv2.IMREAD_REDUCED_COLOR_2
            )
            if (
                cam.model_name != "OPENCV_FISHEYE"
                or cam.width != cam.height
                or photo is None
                or photo.shape[:2] != mask.shape
            ):
                return model, 0
            k = cam.params.copy()
            k[:4] *= mask.shape[0] / cam.width
            interior = cv2.erode(mask, np.ones((9, 9), np.uint8))
            flag = np.where(
                (interior > 128) & (fixed[lens] == 0), 2, mask > 128
            ).astype(np.uint8)
            packed = np.dstack([photo[:, :, ::-1], flag])
            pose = im.cam_from_world().matrix()
            valid, pixel = project(
                xyz,
                mx.array(pose, mx.float32),
                mx.array(k, mx.float32),
                mx.array(packed),
            )
            delta = mx.mean(mx.abs(rgb - pixel[:, :3] / 255.0), axis=1)
            hit |= valid & (pixel[:, 3] == 2)
            inside |= valid & (pixel[:, 3] > 0)
            seen |= valid & (pixel[:, 3] == 0) & (delta < 0.08)
        vertical.append(pair["a"].cam_from_world().rotation.matrix()[1])
        # Treat the two physical lenses as a single observation at the rig center.
        center = (pair["a"].projection_center() + pair["b"].projection_center()) * 0.5
        eye = mx.array(center, mx.float32)
        core, rays = accumulate(xyz, eye, hit, core, rays)
        support, masked = support + seen, masked + inside
        mx.eval(core, rays, support, masked)
    support = np.asarray(support)
    hit = candidates(np.asarray(core), np.asarray(rays), support, n)
    count = int(hit.sum())
    if not count or count > min(size * 0.02, 10000):
        return model, 0
    up = np.mean(vertical, axis=0)
    if np.linalg.norm(up) < 0.8:
        return model, 0
    up /= np.linalg.norm(up)
    pos = np.asarray(xyz)
    # Prefer opaque neighbors at the same elevation outside the silhouette.
    coords = pos + 3 * (pos @ up)[:, None] * up
    donors = np.flatnonzero(
        (~hit)
        & (np.asarray(model.opacity_logits[0]) > 0)
        & ((np.asarray(masked) < n / 10) | (support > n / 6))
    )
    if len(donors) < 128:
        return model, 0
    dist, indices = cKDTree(coords[donors]).query(coords[hit], k=128)
    eyes = np.array([pair["a"].projection_center() for pair in pairs])
    span = np.median(np.linalg.norm(eyes - np.median(eyes, axis=0), axis=1))
    close = dist[:, -1] < span * 0.5
    affected = np.flatnonzero(hit)[close]
    if not len(affected):
        return model, 0
    arrays = [getattr(model, key) for key in FIELDS]
    color = np.median(np.asarray(arrays[3][0])[donors[indices[close]]], axis=1)
    idx = mx.array(affected.astype(np.int32))
    for field in (3, 4, 5):
        arrays[field] = mx.array(arrays[field])
    arrays[3][0, idx] = mx.array(color)
    arrays[4][0, idx] = 0
    arrays[5][0, idx] -= 0.5
    return model_from(arrays), int(len(affected))
