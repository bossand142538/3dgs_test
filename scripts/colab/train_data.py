"""Read the calibrated pinhole scene shared by the Metal and CUDA trainers."""

import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation, Slerp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from x4.train_x4 import capture, split_cameras

__all__ = ["capture", "flight", "load_rgba", "load_scene", "split_cameras"]


@dataclass(eq=False)
class View:
    index: int
    image_name: str
    matrix: np.ndarray
    intrinsics: np.ndarray
    native_width: int = 1
    native_height: int = 1

    def dimensions(self, size):
        """Scale the long edge; regular videos must retain their camera aspect."""
        scale = size / max(self.native_width, self.native_height)
        return max(1, round(scale * self.native_width)), max(1, round(scale * self.native_height))


def load_scene(data, size, seeds):
    import pycolmap

    sparse = data / "sparse"
    if not (sparse / "images.bin").is_file():
        sparse /= "0"
    model = pycolmap.Reconstruction(str(sparse))
    views = []
    for item in sorted(model.images.values(), key=lambda im: im.name):
        if not item.has_pose:
            continue
        cam = model.cameras[item.camera_id]
        if cam.model_name != "PINHOLE":
            raise ValueError(f"Expected an undistorted pinhole camera, got {cam}")
        k = cam.calibration_matrix().astype(np.float32)
        matrix = np.eye(4, dtype=np.float32)
        matrix[:3] = item.cam_from_world().matrix()
        view = View(len(views), item.name, matrix, k, cam.width, cam.height)
        width, height = view.dimensions(size)
        k[0] *= width / cam.width
        k[1] *= height / cam.height
        views.append(view)

    if not views or len({v.dimensions(size) for v in views}) != 1:
        raise ValueError("Expected registered cameras with a common image aspect ratio")

    points = list(model.points3D.values())
    xyz = np.asarray([p.xyz for p in points], dtype=np.float32)
    rgb = np.asarray([p.color for p in points], dtype=np.uint8)
    paths = sorted(sparse.glob("*.bin"))
    if seeds:
        paths.append(seeds)
        with np.load(seeds) as extra:
            xyz = np.concatenate([xyz, extra["xyz"].astype(np.float32)])
            rgb = np.concatenate([rgb, extra["rgb"].astype(np.uint8)])
    if len(xyz) < 4 or not np.isfinite(xyz).all():
        raise ValueError("Insufficient finite sparse 3D points for initialization")
    digest = hashlib.sha256()
    for path in paths:
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    return views, xyz, rgb, digest


def load_rgba(data, view, size):
    width, height = view.dimensions(size)
    rgba = np.empty((height, width, 4), dtype=np.uint8)
    with Image.open(data / "images" / view.image_name) as im:
        rgba[..., :3] = im.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
    if (data / "masks").is_dir():
        with Image.open(data / "masks" / (view.image_name + ".png")) as mask:
            rgba[..., 3] = (
                np.asarray(
                    mask.convert("L").resize((width, height), Image.Resampling.NEAREST)
                )
                >= 128
            ) * 255
    else:
        rgba[..., 3] = 255
    return rgba


def flight(views, capture_fps, output_fps=24, timestamps=None, *, time_range=None):
    """Interpolate the longest continuous run for the camera facing forward."""
    group = [v for v in views if capture(v)[1] == "a_mid"]
    if len(group) < 2:
        from collections import Counter

        most_common = Counter(capture(v)[1] for v in views).most_common(1)[0][0]
        group = [v for v in views if capture(v)[1] == most_common]
    group.sort(key=lambda v: capture(v)[0])
    ids = np.array([capture(v)[0] for v in group])
    cuts = np.flatnonzero(np.diff(ids) > max(3, round(2 * capture_fps))) + 1
    segment = max(np.split(np.arange(len(ids)), cuts), key=len)
    if len(segment) < 2:
        raise ValueError("No continuous camera path for the preview")
    ids = ids[segment]
    poses = np.linalg.inv(np.stack([group[i].matrix for i in segment]))
    clock = (np.asarray([timestamps[str(i)] for i in ids], dtype=float)
             if timestamps else (ids - 1) / capture_fps)
    if not np.isfinite(clock).all() or np.any(np.diff(clock) <= 0):
        raise ValueError("Camera timestamps must be strictly increasing")
    duration = clock[-1] - clock[0]
    if time_range is None:
        frames = min(1440, max(2, round(duration * output_fps) + 1))
        positions = np.linspace(clock[0], clock[-1], frames)
    else:
        # Use the original clock so overlapping windows do not repeat the seam in playback.
        first, last = time_range
        if not 0 <= first < last or first > clock[-1] or last < clock[0]:
            raise ValueError("Preview does not intersect the registered camera path")
        first = max(first, clock[0] - 1 / capture_fps)
        last = min(last, clock[-1] + 1 / capture_fps)
        positions = np.arange(round(first * output_fps), round(last * output_fps)) / output_fps
        positions = np.clip(positions, clock[0], clock[-1])
        frames = len(positions)
        if not frames:
            raise ValueError("No movie frames in the registered interval")
    c2w = np.tile(np.eye(4), (frames, 1, 1))
    c2w[:, :3, 3] = np.column_stack(
        [np.interp(positions, clock, axis) for axis in poses[:, :3, 3].T]
    )
    c2w[:, :3, :3] = Slerp(clock, Rotation.from_matrix(poses[:, :3, :3]))(
        positions
    ).as_matrix()
    return (
        np.linalg.inv(c2w).astype(np.float32),
        capture(group[segment[0]])[1],
        ids[[0, -1]].tolist(),
    )
