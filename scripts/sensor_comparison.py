"""Compare two calibrations on the same exposures from one physical sensor."""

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

    z_ratio = None

    def __init__(self, previous, current, size, stereo_size, *, observations=None):
        self.roots = {"baseline": previous[0], "enhanced": current[0]}
        self.observations = observations
        self.size = size
        self.color = {}
        self.depth = {}
        target = raw_camera(current[0])
        k = current[1] * np.array([[stereo_size[0] / size[0]], [stereo_size[1] / size[1]], [1]])
        for label, (root, intrinsic) in zip(self.roots, [previous, current], strict=True):
            camera = raw_camera(root)
            if (camera.width, camera.height) != (target.width, target.height):
                raise ValueError("Raw sensor dimensions differ")
            # A directly decoded reference has already been rectified onto the
            # current camera grid. Map the earlier calibration onto these rays.
            self.color[label] = (
                coordinates(camera, intrinsic, size, target, current[1])
                if observations
                else coordinates(camera, intrinsic, size)
            )
            self.depth[label] = coordinates(camera, intrinsic, stereo_size, target, k)

    def target(self, name):
        if "/" in name:
            raise ValueError("Sensor comparison requires perspective frames")
        left, right = [folder / "frames" / name for folder in self.roots.values()]
        if left.read_bytes() != right.read_bytes():
            raise ValueError(f"Sensor exposure differs for {name}")
        photo = self.observations / "images" / name if self.observations else right
        return self.common_pixels(name, photo)

    def common_pixels(self, name, photo):
        ref = image_rgb(photo, *self.size)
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


def rig_coordinates(current, earlier, current_k, earlier_k, size, rotation):
    """Map current virtual pixels through the same raw fisheye sensor to an earlier fit.

    Use angular radii for inversion. A pinhole intermediary would lose the
    outer part of a fisheye sensor beyond 90 degrees.
    """
    w, h = size
    result = np.empty((h, w, 2), "f4")
    ratio = np.ones((h, w), "f4")
    new, old = np.asarray(current), np.asarray(earlier)
    angles = np.linspace(0.0, np.deg2rad(96), 16385)

    def radial(theta, params):
        return theta * np.polynomial.polynomial.polyval(theta**2, np.r_[1, params[4:]])

    reference = radial(angles, old)
    if np.min(np.diff(reference)) <= 0:
        raise ValueError("Non-monotonic fisheye calibration")
    world = rotation @ np.linalg.inv(current_k)
    for start in range(0, h, 80):
        y, x = np.mgrid[start : min(h, start + 80), :w]
        rays = np.stack([x + 0.5, y + 0.5, np.ones_like(x)], axis=-1) @ world.T
        norm = np.linalg.norm(rays[..., :2], axis=-1)
        theta = np.arctan2(norm, rays[..., 2])
        gain = radial(theta, new) / np.maximum(norm, 1e-12)
        raw = rays[..., :2] * gain[..., None] * new[:2] + new[2:4]
        xy = (raw - old[2:4]) / old[:2]
        r = np.linalg.norm(xy, axis=-1)
        original = np.interp(r, reference, angles)
        s = np.sin(original) / np.maximum(r, 1e-12)
        old_ray = np.dstack([s[..., None] * xy, np.cos(original)]) @ rotation
        projected = old_ray @ earlier_k.T
        valid = (theta < np.deg2rad(93.5)) & (original < np.deg2rad(93.5)) & (old_ray[..., 2] > 0)
        z = np.maximum(projected[..., 2], 1e-8)
        part = slice(start, start + len(y))
        result[part] = np.where(valid[..., None], projected[..., :2] / z[..., None] - 0.5, -5)
        # A measured radial distance has a different optical-axis Z for each fit.
        ratio[part] = np.where(valid, z * np.linalg.norm(rays, axis=-1), 1.0)
    if not np.isfinite(result).all() or not np.isfinite(ratio).all():
        raise ValueError("Invalid calibrated fisheye mapping")
    return result, ratio


class RigComparison(SensorComparison):
    """Evaluate the two calibrated virtual views on common raw lens pixels."""

    def __init__(self, previous, current, size, stereo_size, *, observations=None):
        self.roots = {"baseline": previous[0], "enhanced": current[0]}
        self.earlier, self.current = previous[1], current[1]
        self.observations = observations
        self.size, self.stereo = size, stereo_size
        self.heading = None
        self.same_color_grid = False
        self.lenses = {}
        for label, root in self.roots.items():
            source = json.loads((root / "sfm/calibrated-rig.json").read_text())
            self.lenses[label] = {
                c["image_prefix"].rstrip("/"): c["camera_params"] for c in source[0]["cameras"]
            }
        self.color, self.depth = {}, {}
        for maps, (w, h) in ((self.color, size), (self.depth, stereo_size)):
            y, x = np.mgrid[:h, :w].astype("f4")
            maps["enhanced"] = (np.stack([x, y], axis=-1) + 0.5) * np.float32(
                [size[0] / w, size[1] / h]
            ) - 0.5

    def target(self, name):
        from x4.lens_projection import ROTS
        from x4.stereo_seeds import capture

        heading = name.split("/")[0]
        lens, direction = heading.split("_")
        if heading != self.heading:
            left = self.lenses["baseline"][lens]
            right = self.lenses["enhanced"][lens]
            # Inverting an identical lens and resampling it with cubic filtering
            # can move a value across an 8-bit boundary. Keep the ray validity
            # maps for masks/depth, but avoid filtering already aligned colour.
            self.same_color_grid = np.array_equal(left, right) and np.array_equal(
                self.earlier, self.current
            )
            for maps, size in ((self.color, self.size), (self.depth, self.stereo)):
                k = self.current * np.array(
                    [[size[0] / self.size[0]], [size[1] / self.size[1]], [1.0]]
                )
                maps["baseline"], ratio = rig_coordinates(
                    right, left, k, self.earlier, size, ROTS[direction]
                )
            self.z_ratio = ratio
            self.heading = heading
        left, right = [
            root / "raw" / lens / f"{capture(name):04d}.jpg" for root in self.roots.values()
        ]
        if left.read_bytes() != right.read_bytes():
            raise ValueError(f"Fisheye sensor exposure differs for {name}")
        space = self.observations or self.roots["enhanced"] / "colmap"
        return self.common_pixels(name, space / "images" / name)

    def project(self, label, pixels, depth=False):
        if not depth and (label == "enhanced" or self.same_color_grid):
            return np.asarray(pixels)
        if not depth:
            return cv2.remap(np.asarray(pixels), self.color[label], None, cv2.INTER_CUBIC)
        inverse = super().project(label, pixels, True)
        return inverse * self.z_ratio if label == "baseline" else inverse
