"""Diagnostic viewpoints directed at occlusion regions, used only for evaluation."""

from dataclasses import dataclass

import numpy as np
from x4.stereo_seeds import capture


@dataclass
class View:
    eye: np.ndarray
    axes: np.ndarray
    focal: float
    distance: float
    time: int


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
