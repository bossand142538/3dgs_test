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
        if cam.model_name != "PINHOLE" or cam.width != cam.height:
            raise ValueError(
                f"Expected square pinhole views from X4 projection, got {cam}"
            )
        k = cam.calibration_matrix().astype(np.float32)
        k[:2] *= size / cam.width
        matrix = np.eye(4, dtype=np.float32)
        matrix[:3] = item.cam_from_world().matrix()
        views.append(View(len(views), item.name, matrix, k))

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
    rgba = np.empty((size, size, 4), dtype=np.uint8)
    with Image.open(data / "images" / view.image_name) as im:
        rgba[..., :3] = im.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
    if (data / "masks").is_dir():
        with Image.open(data / "masks" / (view.image_name + ".png")) as mask:
            rgba[..., 3] = (
                np.asarray(
                    mask.convert("L").resize((size, size), Image.Resampling.NEAREST)
                )
                >= 128
            ) * 255
    else:
        rgba[..., 3] = 255
    return rgba


def flight(views, capture_fps, output_fps=24):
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
    duration = (ids[-1] - ids[0]) / capture_fps
    frames = min(1440, max(2, round(duration * output_fps) + 1))
    positions = np.linspace(ids[0], ids[-1], frames)
    c2w = np.tile(np.eye(4), (frames, 1, 1))
    c2w[:, :3, 3] = np.column_stack(
        [np.interp(positions, ids, axis) for axis in poses[:, :3, 3].T]
    )
    c2w[:, :3, :3] = Slerp(ids, Rotation.from_matrix(poses[:, :3, :3]))(
        positions
    ).as_matrix()
    return (
        np.linalg.inv(c2w).astype(np.float32),
        capture(group[segment[0]])[1],
        ids[[0, -1]].tolist(),
    )
