"""Compare two recalibrations on the same original perspective video frames."""

import json

import cv2
import numpy as np
import pycolmap
from x4.train_x4 import image_rgb, read_mask


def raw_camera(root):
    selected = json.loads((root / "registration.json").read_text())["selected"]
    folder = (root / selected).resolve()
    if not folder.is_relative_to(root.resolve()):
        raise ValueError("Registration must be local to its run")
    scene = pycolmap.Reconstruction(folder)
    if len(scene.cameras) != 1:
        raise ValueError("A sensor comparison needs a single perspective lens")
    return next(iter(scene.cameras.values()))


def coordinates(lens, k, size, target_lens=None, target_k=None):
    """Sample a render either at sensor pixel centres or along the new stereo rays."""
    w, h = size
    result = np.empty((h, w, 2), np.float32)
    for start in range(0, h, 64):
        y, x = np.mgrid[start : min(h, start + 64), :w]
        pixels = np.column_stack([x.ravel(), y.ravel()]) + 0.5
        if target_lens is None:
            raw = pixels * np.array([lens.width / w, lens.height / h])
        else:
            rays = np.column_stack([pixels, np.ones(len(pixels))]) @ np.linalg.inv(target_k).T
            raw = target_lens.img_from_cam(rays)
        xy = lens.cam_from_img(raw)
        uv = xy @ k[:2, :2].T + k[:2, 2] - 0.5
        result[start : start + len(y)] = uv.reshape(*x.shape, 2)
    if not np.isfinite(result).all():
        raise ValueError("Invalid perspective calibration")
    return result


class SensorComparison:
    """Use the intersection of both masks. No resampling of production outputs on disk."""

    def __init__(self, previous, current, size, stereo_size):
        self.roots = {"baseline": previous[0], "enhanced": current[0]}
        self.size = size
        self.color = {}
        self.depth = {}
        target = raw_camera(current[0])
        k = current[1] * np.array([[stereo_size[0] / size[0]], [stereo_size[1] / size[1]], [1]])
        for label, (root, intrinsic) in zip(self.roots, [previous, current], strict=True):
            camera = raw_camera(root)
            if (camera.width, camera.height) != (target.width, target.height):
                raise ValueError("Raw sensor dimensions differ")
            self.color[label] = coordinates(camera, intrinsic, size)
            self.depth[label] = coordinates(camera, intrinsic, stereo_size, target, k)

    def target(self, name):
        if "/" in name:
            raise ValueError("Sensor comparison requires perspective frames")
        left, right = [folder / "frames" / name for folder in self.roots.values()]
        if left.read_bytes() != right.read_bytes():
            raise ValueError(f"Sensor exposure differs for {name}")
        ref = image_rgb(right, *self.size)
        color_masks = []
        depth_masks = []
        for label, root in self.roots.items():
            path = root / "colmap/masks" / (name + ".png")
            mask = read_mask(path, *self.size).astype(np.float32)
            color_masks.append(cv2.remap(mask, self.color[label], None, cv2.INTER_LINEAR) >= 1)
            depth_masks.append(cv2.remap(mask, self.depth[label], None, cv2.INTER_LINEAR) >= 1)
        valid = np.logical_and(*color_masks)
        if not valid.any():
            raise ValueError(f"No common unmasked sensor pixels for {name}")
        return np.dstack([ref, valid.astype("u1") * 255]), np.logical_and(*depth_masks)

    def project(self, label, pixels, depth=False):
        uv = (self.depth if depth else self.color)[label]
        return cv2.remap(np.asarray(pixels), uv, None, cv2.INTER_LINEAR)
