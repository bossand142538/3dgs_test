"""Reproject the recorded pixels around confirmed occluders for mask refinement.

All coordinates come from the current reconstruction. Each physical exposure
and region contributes at most one observation, even on a dual-lens camera.
"""

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np
from x4.stereo_seeds import capture


@dataclass
class Crop:
    name: str
    time: int
    region: int
    center: np.ndarray
    rotation: np.ndarray
    distance: float
    focal: float
    source: str

    def intrinsic(self, side):
        c = side * 0.5
        return np.array([[self.focal, 0, c], [0, self.focal, c], [0, 0, 1.0]])

    def rays(self, side):
        v, u = np.mgrid[:side, :side].astype("f4") + (0.5 - 0.5 * side)
        local = np.stack((u, v, np.full_like(u, self.focal)), -1)
        return local @ self.rotation.astype("f4")

    def project(self, xyz, side):
        v = (xyz - self.center) @ self.rotation.T
        return self.focal * v[..., :2] / np.maximum(v[..., 2:], 1e-6) + (side - 1) / 2, v[..., 2]


def region_cameras(images, frame, volume, index, held, side, limit=72):
    """Choose registered poses whose sensor covers the projected silhouette."""
    center = frame.world(np.r_[volume.center, 0.50 * volume.top])
    span = frame.height * max(0.87, volume.top * 1.32, volume.radii.max() * 4.8)
    up = frame.axes[2]
    candidates = {}
    for im in images:
        t = capture(im.name)
        if t in held:
            continue
        eye = im.projection_center()
        look = center - eye
        distance = float(np.linalg.norm(look))
        if not 0.68 * frame.height < distance < 4.6 * frame.height:
            continue
        look /= distance
        alignment = float(look @ im.cam_from_world().rotation.matrix()[2])
        if alignment < 0.20 or abs(up @ look) > 0.80:
            continue
        if t in candidates and alignment <= candidates[t][0]:
            continue
        right = np.cross(-up, look)
        right /= np.linalg.norm(right)
        axes = np.stack([right, np.cross(look, right), look])
        crop = Crop(
            f"r{index}-{t:06d}", t, index, eye, axes, distance, distance * side / span, im.name
        )
        candidates[t] = (alignment, crop)
    if not candidates:
        return []
    groups = np.array_split(sorted(candidates), min(len(candidates), limit))
    return [
        candidates[max(g, key=lambda t: (0.6 + candidates[t][0]) / candidates[t][1].distance)][1]
        for g in groups
    ]


def sensor_grid(crop, side, im, camera, shape):
    """Map pixel centres into the original physical sensor, respecting calibration."""
    rays = crop.rays(side) @ im.cam_from_world().rotation.matrix().T.astype("f4")
    h, w = shape
    if camera.model_name == "OPENCV_FISHEYE":
        x, y, z = rays.transpose(2, 0, 1)
        length = np.hypot(x, y)
        theta = np.arctan2(length, z)
        fx, fy, cx, cy, *k = camera.params.astype("f4")
        radial = 1 + sum(v * theta ** (2 * i + 2) for i, v in enumerate(k))
        gain = theta * radial / np.maximum(length, 1e-7)
        uv = np.stack([fx * x * gain + cx, fy * y * gain + cy], axis=2)
        valid = theta < np.deg2rad(93.5)
    elif camera.model_name in ("PINHOLE", "SIMPLE_PINHOLE"):
        uvz = rays @ camera.calibration_matrix().astype("f4").T
        uv = uvz[:, :, :2] / np.maximum(uvz[:, :, 2:], 1e-6)
        valid = uvz[:, :, 2] > 0
    else:
        # Perspective crops come from the recorded distorted frame. A
        # rectified training photo may contain padding, even inside its bounds.
        valid = rays[:, :, 2] > 1e-6
        uv = np.full((*valid.shape, 2), -1.0, dtype="f4")
        uv[valid] = camera.img_from_cam(rays[valid].astype(float))
    uv = uv * np.array([w / camera.width, h / camera.height], dtype="f4") - 0.5
    valid &= ((uv > 2) & (uv < [w - 3, h - 3])).all(2)
    uv[~valid] = -1
    return uv, valid


def read_sources(work):
    import pycolmap

    if (work / "moving").is_dir():
        paths = [p for p in (work / "sfm/sparse").glob("*") if (p / "images.bin").is_file()]
        return max(map(pycolmap.Reconstruction, paths), key=lambda m: m.num_reg_frames())
    return pycolmap.Reconstruction(work / (work / "sparse-model.txt").read_text().strip())


def source_path(work, pose):
    if (work / "moving").is_dir():
        return work / "raw" / pose.source.split("/")[0] / f"{pose.time:04d}.jpg"
    return work / "frames" / pose.source


def extract(work, output, frame, volumes, held, side=576, limit=72):
    """Train-only observations from the same surface and same exposure."""
    scene = read_sources(work)
    images = {im.name: im for im in scene.images.values()}
    jobs = [
        crop
        for i, v in enumerate(volumes)
        for crop in region_cameras(images.values(), frame, v, i, held, side, limit)
    ]
    output.mkdir()
    cv2.setNumThreads(1)

    def save(crop):
        if crop.time in held:
            raise ValueError("A reserved image cannot be used to refine a person mask")
        im = images[crop.source]
        camera = scene.cameras[im.camera_id]
        path = source_path(work, crop)
        photo = cv2.imread(str(path))
        if photo is None:
            raise FileNotFoundError(path)
        uv, valid = sensor_grid(crop, side, im, camera, photo.shape[:2])
        if valid.mean() < 0.66:
            return
        pixels = cv2.remap(photo, uv, None, cv2.INTER_CUBIC)
        for suffix, image in ((".png", pixels), ("-valid.png", np.uint8(valid) * 255)):
            if not cv2.imwrite(
                str(output / (crop.name + suffix)), image, [cv2.IMWRITE_PNG_COMPRESSION, 1]
            ):
                raise OSError(crop.name)
        return crop

    with ThreadPoolExecutor(3) as pool:
        views = [v for v in pool.map(save, jobs) if v is not None]
    record = [dict(vars(c), center=c.center.tolist(), rotation=c.rotation.tolist()) for c in views]
    info = dict(side=side, withheld=sorted(held), views=record)
    (output / "views.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    return views
