"""Reconstruct only low-opacity gaps left behind supported person volumes."""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from x4.human_volume import boundary_points, geometry_cameras, within_volumes
from x4.stereo_seeds import capture


@dataclass
class View:
    eye: np.ndarray
    axes: np.ndarray
    focal: float
    distance: float
    time: int
    color: np.ndarray | None = None
    alpha: np.ndarray | None = None
    z: np.ndarray | None = None

    def project(self, xyz, side):
        rays = (xyz - self.eye) @ self.axes.T
        return rays[:, :2] * self.focal / np.maximum(rays[:, 2:], 1e-5) + 0.5 * (side - 1), rays[
            :, 2
        ]


def viewpoints(cameras, frame, v, side):
    center = frame.world(np.r_[v.center, 0.52 * v.top])
    up = frame.axes[2]
    candidates = []
    span = frame.height * max(1.12, v.top * 1.35, v.radii.max() * 4.5)
    for cam in cameras:
        name = cam.image_name
        if "/" in name and "_mid/" not in name:
            continue
        mat = cam.viewmat
        eye = -mat[:3, :3].T @ mat[:3, 3]
        r = center - eye
        d = np.linalg.norm(r)
        if d < 0.85 * frame.height or d > 5.0 * frame.height:
            continue
        look = r / d
        alignment = look @ mat[2, :3]
        if alignment < 0.60 or abs(look @ up) > 0.86:
            continue
        right = np.cross(-up, look)
        right /= np.linalg.norm(right)
        axes = np.stack([right, np.cross(look, right), look])
        candidates.append(
            (d * (1.3 - alignment * 0.3), View(eye, axes, d * side / span, d, capture(name)))
        )
    chosen = []
    for _, view in sorted(candidates, key=lambda item: item[0]):
        if all(view.time != p.time and p.axes[2] @ view.axes[2] < 0.995 for p in chosen):
            chosen.append(view)
            if len(chosen) >= 12:
                break
    return chosen


def observe(model, views, side, degree):
    import mlx.core as mx
    from refine_room import render

    proxy = mx.zeros((1, 1, model.means.shape[1], 2))
    for v in views:
        m = np.eye(4)
        m[:3, :3] = v.axes
        m[:3, 3] = -v.axes @ v.eye
        k = np.array([[v.focal, 0, side / 2], [0, v.focal, side / 2], [0, 0, 1]])
        col, inv, alpha = render(
            model,
            mx.array(m[None, None], mx.float32),
            mx.array(k[None, None], mx.float32),
            side,
            side,
            proxy,
            True,
            degree,
            with_alpha=True,
        )
        mx.eval(col, inv, alpha)
        v.alpha = np.asarray(alpha[0])
        v.z = 1 / np.maximum(np.asarray(inv[0]), 1.0e-6)
        v.color = np.clip(
            (np.asarray(col[0]) - 0.025 * (1 - v.alpha[:, :, None]))
            / np.maximum(0.10, v.alpha[:, :, None]),
            0,
            1,
        )


def donors(view, x, y):
    """Only interpolate when at least two opposing pairs support similar surfaces."""
    alpha, z, rgb = view.alpha, view.z, view.color
    side = len(alpha)
    solid = (alpha > 0.91) & (z > 0.87 * view.distance) & (z < 4.8 * view.distance)
    solid &= rgb.mean(2) > 0.065
    stride = np.arange(2, side // 3, 2)

    def nearest(scale):
        xx = x[:, None] + np.rint(stride * scale[0]).astype(int)
        yy = y[:, None] + np.rint(stride * scale[1]).astype(int)
        valid = (xx >= 0) & (xx < side) & (yy >= 0) & (yy < side)
        xx = np.clip(xx, 0, side - 1)
        yy = np.clip(yy, 0, side - 1)
        votes = solid[yy, xx] & valid
        first = np.argmax(votes, axis=1)
        idx = np.arange(len(first))
        u, v = xx[idx, first], yy[idx, first]
        return votes.sum(1) >= 2, stride[first], rgb[v, u], z[v, u]

    total = np.zeros((len(x), 4))
    weights = np.zeros(len(x))
    count = np.zeros(len(x))
    for theta in np.arange(12) * np.pi / 12:
        delta = np.array([np.cos(theta), np.sin(theta)])
        left, dl, cl, zl = nearest(delta)
        right, dr, cr, zr = nearest(-delta)
        color = np.max(np.abs(cl - cr), axis=1)
        angle = abs(np.log(zl / zr))
        ok = left & right & (angle < 0.38) & (color < 0.26) & (dl + dr < side * 0.49)
        weight = ok / (0.1 + angle + color + (dl + dr) / side)
        total[:, :3] += weight[:, None] * (cl * dr[:, None] + cr * dl[:, None]) / (dl + dr)[:, None]
        total[:, 3] += weight * (dr / zl + dl / zr) / (dl + dr)
        weights += weight
        count += ok
    out = total / np.maximum(weights[:, None], 1.0e-8)
    return count >= 2, out[:, :3], 1 / np.maximum(out[:, 3], 1.0e-8)


def proposals(view, others, outline, side, frame, v):
    polygon, depth = view.project(outline, side)
    if depth.min() <= 0:
        return None
    mask = np.zeros((side, side), np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(np.rint(polygon).astype(np.int32)), 1)
    mask = cv2.dilate(mask, np.ones((13, 13), np.uint8))
    y, x = np.nonzero((mask[::2, ::2] > 0) & (view.alpha[::2, ::2] < 0.84))
    if len(x) < 6:
        return None
    x *= 2
    y *= 2
    ok, colors, z = donors(view, x, y)
    if not ok.any():
        return None
    x, y, z, colors = (a[ok] for a in (x, y, z, colors))
    # Bias interpolated support just behind the occluded person.
    z = np.maximum(z * 1.026, view.distance + 0.16 * frame.height)
    rays = np.column_stack(
        (x - 0.5 * (side - 1), y - 0.5 * (side - 1), np.full(len(x), view.focal))
    )
    xyz = view.eye + (rays @ view.axes) * (z / view.focal)[:, None]
    support = np.zeros(len(z), int)
    conflicts = np.zeros(len(z), int)
    for other in others:
        if other.time == view.time:
            continue
        uv, d = other.project(xyz, side)
        i, j = np.rint(uv).astype(int).T
        inside = (i >= 0) & (j >= 0) & (i < side) & (j < side) & (d > 0)
        i = np.clip(i, 0, side - 1)
        j = np.clip(j, 0, side - 1)
        a = other.alpha[j, i]
        similar = np.max(abs(other.color[j, i] - colors), axis=1) < 0.22
        support += inside & ((a < 0.86) | (similar & (abs(other.z[j, i] - d) < d * 0.23)))
        conflicts += inside & (a > 0.91) & (d < other.z[j, i] * 0.95) & ~similar
    visible = (support > 0) & (conflicts == 0) & ~within_volumes(xyz, frame, [v])
    if not visible.any():
        return None
    sigma = z * 1.82 / view.focal
    scale = np.log(sigma[:, None] * np.array([1.0, 1.0, 0.22]))
    rot = Rotation.from_matrix(view.axes.T).as_quat()[[3, 0, 1, 2]]
    return np.column_stack([xyz, colors, scale, np.tile(rot, (len(z), 1))])[visible]


def complete(work, model, frame, volumes, held, degree=3, side=208):
    from refine_room import FIELDS, model_from

    cameras = geometry_cameras(work, held)
    extras = []
    for v in volumes:
        views = viewpoints(cameras, frame, v, side)
        if len(views) < 3:
            continue
        observe(model, views, side, degree)
        outline = boundary_points(frame, v)
        rows = [proposals(view, views, outline, side, frame, v) for view in views]
        extras.extend(a for a in rows if a is not None)
    if not extras:
        return model, 0
    pts = np.concatenate(extras)
    keys = np.rint(pts[:, :3] / (0.009 * frame.height)).astype("i4")
    _, ids = np.unique(keys, axis=0, return_index=True)
    pts = pts[ids]
    n = len(pts)
    if n > min(30000, model.means.shape[1] * 0.06):
        return model, 0
    new = (
        pts[:, :3],
        pts[:, 9:13],
        pts[:, 6:9],
        (pts[:, 3:6] - 0.5) / 0.2820947918,
        np.zeros((n, *model.features_rest.shape[2:])),
        np.full((n, *model.opacity_logits.shape[2:]), -0.15),
    )
    return model_from(
        [
            np.concatenate([np.asarray(getattr(model, k)), a.astype("f4")[None]], axis=1)
            for k, a in zip(FIELDS, new, strict=True)
        ]
    ), n
