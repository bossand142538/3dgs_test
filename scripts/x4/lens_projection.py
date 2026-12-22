"""Shared angular grid for registration and high-resolution appearance fitting."""

import json

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

SIDE = 1152
F = SIDE / (2 * np.tan(np.deg2rad(100 / 2)))
# Each rotation maps the virtual optical frame into the physical lens frame.
ROTS = {
    "mid": np.eye(3),
    "left": Rotation.from_euler("y", -62, degrees=True).as_matrix(),
    "right": Rotation.from_euler("y", 62, degrees=True).as_matrix(),
    "up": Rotation.from_euler("x", 62, degrees=True).as_matrix(),
    "down": Rotation.from_euler("x", -62, degrees=True).as_matrix(),
}


def recorded_side(work):
    """Older and Colab workspaces explicitly expanded both lenses to 3840."""
    sampling = work / "sampling.json"
    meta = json.loads(sampling.read_text()) if sampling.is_file() else {}
    return meta.get("sensorSide") or 3840


def make_maps(params, side=SIDE, *, sensor_side=3840):
    """Map the common 1600px calibration into the decoded lens and its mask."""
    if sensor_side < 8:
        raise ValueError("Invalid physical sensor dimensions")
    ratio = sensor_side / 1600.0
    fx, fy, cx, cy, *ks = params
    focal = F * side / SIDE
    y, x = np.mgrid[:side, :side].astype(np.float32)
    dirs = np.stack(
        ((x + 0.5 - side / 2) / focal, (y + 0.5 - side / 2) / focal, np.ones_like(x)), axis=-1
    )
    out = {}
    for key, r in ROTS.items():
        d = dirs @ r.T.astype(np.float32)
        radial = np.hypot(d[:, :, 0], d[:, :, 1])
        theta = np.arctan2(radial, d[:, :, 2])
        poly = 1 + sum(k * theta ** (2 + 2 * i) for i, k in enumerate(ks))
        scale = theta * poly / np.maximum(radial, 1e-10)
        u = ((cx + scale * fx * d[:, :, 0]) * ratio - 0.5).astype(np.float32)
        v = ((cy + scale * fy * d[:, :, 1]) * ratio - 0.5).astype(np.float32)
        valid = (
            (theta < np.deg2rad(93.5))
            & (u >= 2)
            & (v >= 2)
            & (u < sensor_side - 3)
            & (v < sensor_side - 3)
        )
        out[key] = (
            cv2.convertMaps(u, v, cv2.CV_16SC2),
            cv2.convertMaps(
                (u + 0.5) / (sensor_side / 800) - 0.5,
                (v + 0.5) / (sensor_side / 800) - 0.5,
                cv2.CV_16SC2,
                nninterpolation=True,
            )[0],
            valid,
        )
    return out
