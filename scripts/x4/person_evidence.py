"""Remove strongly supported residual occluders from paired fisheye views."""

from pathlib import Path

import cv2
import mlx.core as mx
import numpy as np
import pycolmap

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
    """Only remove points. Never copy colours from neighbours."""
    from refine_room import FIELDS, model_from

    models = [
        pycolmap.Reconstruction(d)
        for d in (work / "sfm/sparse").glob("*")
        if (d / "images.bin").is_file()
    ]
    if not models or not (work / "moving").is_dir():
        return model, np.empty(0, dtype=np.int64)
    raw = max(models, key=lambda m: m.num_reg_frames())
    pairs = training_pairs(raw, times)
    n = len(pairs)
    if n < 16:
        return model, np.empty(0, dtype=np.int64)
    masks, fixed = {}, {}
    for lens in "ab":
        for pair in pairs:
            t = capture(pair[lens].name)
            path = work / "moving" / lens / f"{t:04}.png"
            mask = cv2.imread(str(path), 0)
            if mask is None:
                return model, np.empty(0, dtype=np.int64)
            masks[lens, t] = mask
        # Exclude the operator, who stays fixed relative to the lens.
        counts = sum(
            (m > 128).astype(np.uint8) for (side, _), m in masks.items() if side == lens
        )
        fixed[lens] = cv2.dilate(np.uint8(counts > n / 2), np.ones((23, 23), np.uint8))

    xyz = model.means[0]
    size = len(xyz)
    rgb = model.features_dc[0] * 0.2820947918 + 0.5
    core, support = [mx.zeros(size, mx.int32) for _ in range(2)]
    rays = mx.zeros((size, 3))
    for pair in pairs:
        hit, seen = [mx.zeros(size, mx.bool_) for _ in range(2)]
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
                return model, np.empty(0, dtype=np.int64)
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
            seen |= valid & (pixel[:, 3] == 0) & (delta < 0.08)
        # Treat the two physical lenses as a single observation at the rig center.
        center = (pair["a"].projection_center() + pair["b"].projection_center()) * 0.5
        eye = mx.array(center, mx.float32)
        core, rays = accumulate(xyz, eye, hit, core, rays)
        support = support + seen
        mx.eval(core, rays, support)
    support = np.asarray(support)
    hit = candidates(np.asarray(core), np.asarray(rays), support, n)
    count = int(hit.sum())
    if not count or count > min(size * 0.02, 10000):
        return model, np.empty(0, dtype=np.int64)
    return model_from(
        [np.asarray(getattr(model, field))[:, ~hit] for field in FIELDS]
    ), np.flatnonzero(hit)
