"""Check a regenerated CUDA background against the actual Mac target pixels."""

import hashlib
import json
import math
from dataclasses import dataclass

import numpy as np
from colab.route_seed_export import camera_digest
from colab.train_data import capture
from scipy.spatial import cKDTree


def _rows(xyz, rgb):
    # Preserve row multiplicity and the pairing of each point with its colour.
    raw = np.concatenate((xyz.view(np.uint8), rgb), axis=1)
    return np.sort(np.ascontiguousarray(raw).view("V15").ravel())


def _check_arrays(xyz, rgb, count):
    if (
        xyz.dtype != np.float32
        or rgb.dtype != np.uint8
        or xyz.shape != (count, 3)
        or rgb.shape != xyz.shape
        or not count
        or not np.isfinite(xyz).all()
    ):
        raise ValueError("Invalid seed positions or colours")


def _normalize(directions):
    return directions / np.linalg.norm(directions, axis=-1, keepdims=True)


def project_training_colors(train, cached, size, radius):
    """Independent CPU projection. A float64 reference avoids atomic sum ordering.

    Recover the input shell with the same lower median as Torch, then trace
    pixel-centre rays using the calibrated pinholes. Only the training split
    contributes RGB or masks. Other cached images are never sampled.
    """
    cols, rows = 512, 256
    matrices = np.stack([v.matrix for v in train]).astype(np.float64)
    inverse = np.linalg.inv(np.stack([v.intrinsics for v in train]).astype(np.float64))
    rotation = matrices[:, :3, :3]
    centers = -(matrices[:, :3, 3:4].transpose(0, 2, 1) @ rotation)[:, 0]
    middle = (len(centers) - 1) // 2
    center = np.partition(centers, middle, axis=0)[middle]
    stride = max(1, size // 40)
    s = slice(stride // 2, size, stride)
    y, x = np.mgrid[s, s].reshape(2, -1)
    ray = np.stack([x + 0.5, y + 0.5, np.ones_like(x)], axis=1)
    sums = np.zeros((rows * cols, 10))
    early = np.full(len(sums), np.iinfo(np.int64).max, dtype=np.int64)
    late = np.zeros_like(early)
    for start in range(0, len(train), 32):
        group = slice(start, start + 32)
        colors = np.stack([cached[v.image_name][s, s] for v in train[group]])
        colors = colors.reshape(len(colors), -1, 4)
        active = colors[..., 3] > 0
        rgb = colors[active][:, :3].astype(np.float64) / 255
        origin = centers[group, None] - center
        directions = _normalize(
            ray @ inverse[group].transpose(0, 2, 1) @ rotation[group]
        )
        offset = (directions * origin).sum(-1)
        distance = np.sqrt(offset**2 + radius**2 - (origin**2).sum(-1)) - offset
        unit = (origin + directions * distance[..., None])[active] / radius
        theta = np.arctan2(unit[:, 0], unit[:, 2])
        col = ((theta / (2 * np.pi) + 0.5) * cols).astype(int) % cols
        row = np.clip(((0.5 - unit[:, 1] / 2) * rows).astype(int), 0, rows - 1)
        bins = row * cols + col
        times = np.array([capture(v)[0] for v in train[group]])
        ids = np.broadcast_to(times[:, None], active.shape)[active]
        np.minimum.at(early, bins, ids)
        np.maximum.at(late, bins, ids)
        values = np.column_stack((rgb, rgb**2, unit, np.ones(len(unit))))
        np.add.at(sums, bins, values)
    count = sums[:, -1]
    mean = sums[:, :9] / np.maximum(count[:, None], 1)
    variance = (mean[:, 3:6] - mean[:, :3] ** 2).clip(0).mean(axis=1)
    valid = (count >= 6) & (late - early >= 5) & (variance <= 0.09**2)
    points = center + radius * _normalize(mean[valid, 6:9])
    color = np.rint(255 * mean[valid, :3]).astype(np.uint8)
    return points, color, int(count.sum())


@dataclass
class Distant:
    xyz: np.ndarray
    rgb: np.ndarray
    train_order: list
    metadata: dict
    scene_sha256: str
    evidence: dict

    @classmethod
    def load(cls, path, views, size, xyz, rgb, sparse):
        """Restore the exact row order after checking equality with local geometry."""
        matrices = np.stack([v.matrix for v in views])
        intrinsics = np.stack([v.intrinsics for v in views])
        centers = np.linalg.inv(matrices)[:, :3, 3]
        scale = 1.1 * float(
            np.percentile(
                np.linalg.norm(centers - np.median(centers, axis=0), axis=1), 95
            )
        )
        digest = camera_digest(matrices, intrinsics)
        with np.load(path, allow_pickle=False) as seeds:
            if int(seeds["size"]) != size or str(seeds["camera_sha256"]) != digest:
                raise ValueError("The distant calibration or image size differs")
            if not math.isclose(scale, float(seeds["scene_scale"]), rel_tol=1e-5):
                raise ValueError("The calibrated path scale differs")
            metadata = json.loads(str(seeds["metadata"]))
            points, color = seeds["xyz"], seeds["rgb"]
            _check_arrays(points, color, metadata["seeds"])
            order = seeds["train_order"].tolist()
            if (
                metadata["source"] != "training views only"
                or metadata["grid"] != [512, 256]
                or metadata["views"] != len(order)
                or len(set(order)) != len(order)
                or not math.isfinite(metadata["radius"])
                or not metadata["radius"] > 0
            ):
                raise ValueError("Invalid distant seed metadata or training order")
            a, b = seeds["sparse_xyz"], seeds["sparse_rgb"]
            _check_arrays(a, b, sparse)
            if not np.array_equal(_rows(xyz[:sparse], rgb[:sparse]), _rows(a, b)):
                raise ValueError("Sparse point and colour rows differ")
            changed = int(np.count_nonzero(np.any(a != xyz[:sparse], axis=1)))
            xyz[:sparse], rgb[:sparse] = a, b
            with path.open("rb") as stream:
                file_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
            evidence = {
                "origin": "Rebuilt on CUDA from the prepared block after fitting",
                "device": str(seeds["device"]),
                "camera_sha256": digest,
                "file_sha256": file_sha256,
                "reordered_sparse_rows": changed,
                "scene_scale": float(seeds["scene_scale"]),
            }
            return cls(
                points, color, order, metadata, str(seeds["scene_sha256"]), evidence
            )

    def validate(self, views, cached, size, split, digest):
        if digest != self.scene_sha256:
            raise ValueError("The distant file was built from different inputs")
        exclude = set(split["withheld"]) | set(split["fully_masked_views"])
        train = [v for v in views if v.image_name not in exclude]
        if self.train_order != [v.image_name for v in train] or any(
            capture(v)[0] % 13 == 7 for v in train
        ):
            raise ValueError("Unexpected training order or held-out distant sample")
        radius = self.metadata["radius"]
        xyz, rgb, pixels = project_training_colors(train, cached, size, radius)
        if pixels != self.metadata["sampled_pixels"] or not len(xyz):
            raise ValueError("Different training pixels for the distant initialisation")
        # Floating point trigonometry near a bin boundary can change occupancy.
        # Match in world space, require one-to-one positions and 8-bit colour.
        distance, indices = cKDTree(xyz).query(self.xyz)
        error = np.abs(self.rgb.astype(np.int16) - rgb[indices]).max(axis=1)
        shared = (distance / radius <= 1e-5) & (error <= 1)
        matched = len(np.unique(indices[shared]))
        ratio = matched / max(len(self.xyz), len(xyz))
        if ratio < 0.99:
            raise ValueError(
                f"Insufficient distant position/colour agreement {ratio:.5f}"
            )
        return {
            **self.evidence,
            "cpu_seeds": len(xyz),
            "cuda_seeds": len(self.xyz),
            "paired_seeds": matched,
            "position_color_agreement": ratio,
            "p99_position_error_over_radius": float(
                np.percentile(distance / radius, 99)
            ),
            "p99_rgb_error_u8": float(np.percentile(error, 99)),
        }
