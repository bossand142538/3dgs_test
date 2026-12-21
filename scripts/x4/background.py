"""Seed distant open sky only where unmasked training rays agree.

The shell is an approximation at large distance. It is never a stereo surface,
a depth observation, an overlay, or a replacement for any scene geometry.
"""

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np


def open_sky(bgr, valid):
    """Require smooth blue regions reaching the top edge of the current view."""
    b, g, r = bgr.astype(np.int16).transpose(2, 0, 1)
    bright = (b > 95) & (b > r + 16) & (b >= g + 3) & (g > r + 5)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    rough = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    possible = (bright & (rough < 14) & valid).astype("uint8")
    _, labels = cv2.connectedComponents(possible)
    top = np.unique(labels[: max(1, len(labels) // 30)])
    region = np.isin(labels, top[top > 0])
    return cv2.erode(np.uint8(region), np.ones((3, 3), np.uint8)) > 0


def intersect_sphere(directions, eye, center, radius):
    """Intersect normalized world rays cast from inside the capture sphere."""
    offset = eye - center
    dot = directions @ offset
    distance = np.sqrt(np.maximum(0, dot**2 + radius**2 - offset @ offset)) - dot
    return offset + directions * distance[:, None]


def sky_shell(data, scene, training, points):
    if len(training) < 6 or any("/" in im.name for im in training):
        return None
    cv2.setNumThreads(1)
    selection = np.linspace(0, len(training) - 1, min(len(training), 96)).round().astype(int)
    cameras = np.stack([im.projection_center() for im in training])
    center = np.median(cameras, axis=0)
    extent = np.linalg.norm(cameras - center, axis=1).max()
    depth = np.percentile(np.linalg.norm(points - center, axis=1), 96)
    # The MLX renderer uses a far plane of 100 COLMAP units.
    radius = min(88 - extent, max(4.5 * extent, 2.4 * depth))
    if not (1.5 * extent < radius and depth < radius):
        return None

    def sample(i):
        im = training[i]
        photo = cv2.imread(str(data / "images" / im.name), cv2.IMREAD_REDUCED_COLOR_4)
        mask = cv2.imread(str(data / "masks" / (im.name + ".png")), 0)
        if photo is None or mask is None:
            raise FileNotFoundError(im.name)
        h, w = photo.shape[:2]
        valid = cv2.resize(mask, (w, h), interpolation=cv2.INTER_AREA) == 255
        sky = open_sky(photo, valid)
        if sky.mean() < 0.035:
            return None
        y, x = np.nonzero(sky)
        indices = np.linspace(0, len(x) - 1, min(len(x), 4500), dtype=int)
        y, x = y[indices], x[indices]
        cam = scene.cameras[im.camera_id]
        uv = (np.column_stack([x, y]) + 0.5) * [cam.width / w, cam.height / h]
        rays = np.column_stack([cam.cam_from_img(uv), np.ones(len(x))])
        rays = rays @ im.cam_from_world().rotation.matrix()
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        xyz = intersect_sphere(rays, im.projection_center(), center, radius)
        return xyz, photo[y, x, ::-1], np.full(len(y), i), float(sky.mean())

    with ThreadPoolExecutor(4) as pool:
        views = [v for v in pool.map(sample, selection) if v is not None]
    if len(views) < max(4, 0.16 * len(selection)):
        return None
    xyz, colors, ids, areas = zip(*views, strict=True)
    xyz, colors, ids = map(np.concatenate, (xyz, colors, ids))
    # Keep at most one vote per capture per cell. Require at least two
    # observations and suppress inconsistent colors at silhouettes.
    bins = np.floor(xyz / (0.013 * radius)).astype(np.int32)
    _, cell = np.unique(bins, axis=0, return_inverse=True)
    _, keep = np.unique(cell * len(training) + ids, return_index=True)
    cell = cell[keep]
    count = np.bincount(cell)

    def mean(a):
        return np.column_stack([np.bincount(cell, c) for c in a[keep].T]) / count[:, None]

    pos = mean(xyz)
    rgb = mean(colors)
    var = np.maximum(0, mean(colors.astype(float) ** 2) - rgb**2)
    good = (count >= 2) & (np.max(var, axis=1) < 38**2)
    if good.sum() < 200:
        return None
    return (
        center + pos[good],
        np.uint8(rgb[good].round()),
        dict(
            evidenceViews=len(views),
            radius=float(radius),
            seeds=int(good.sum()),
            medianSkyFraction=float(np.median(areas)),
        ),
    )
