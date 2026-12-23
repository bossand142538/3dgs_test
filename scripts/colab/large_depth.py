"""Sparse camera-depth supervision using COLMAP feature tracks at training times only."""

from pathlib import Path

import numpy as np
from train_data import capture


def triangulate(point, ray, center, time_id, num_points):
    """Intersect independent training rays using a least-squares perpendicular-distance fit."""
    counts = np.bincount(point, minlength=num_points)
    a = np.zeros((num_points, 3, 3), dtype=np.float64)
    b = np.zeros((num_points, 3), dtype=np.float64)
    centered = center - ray * (center * ray).sum(1, keepdims=True)
    for i in range(3):
        b[:, i] = np.bincount(point, weights=centered[:, i], minlength=num_points)
        for j in range(3):
            a[:, i, j] = (counts if i == j else 0) - np.bincount(
                point, weights=ray[:, i] * ray[:, j], minlength=num_points
            )
    eig = np.linalg.eigvalsh(a)
    spread = np.sqrt(np.maximum(eig[:, 0], 0) / np.maximum(counts, 1))
    times = np.unique(point * (int(time_id.max()) + 1) + time_id)
    distinct = np.bincount(times // (int(time_id.max()) + 1), minlength=num_points)
    good = (distinct >= 2) & (spread >= np.sin(np.deg2rad(1.0)))
    xyz = np.zeros((num_points, 3), dtype=np.float64)
    if good.any():
        xyz[good] = np.linalg.solve(a[good], b[good, :, None])[:, :, 0]
    return xyz, good, spread


def balanced(uv, quality, size, limit):
    """Take the strongest point in each occupied square first, then make further passes."""
    cells = np.clip(np.floor(uv / size * 12), 0, 11).astype(int)
    tile = cells[:, 1] * 12 + cells[:, 0]
    by_cell = np.lexsort((-quality, tile))
    cell = tile[by_cell]
    starts = np.maximum.accumulate(
        np.where(np.r_[True, cell[1:] != cell[:-1]], np.arange(len(cell)), 0)
    )
    round_index = np.arange(len(cell)) - starts
    return by_cell[np.lexsort((-quality[by_cell], round_index))[:limit]]


class SparseDepthGuide:
    """Precompute SfM depth observations on the stage's uncropped image grid."""

    def __init__(self, data, train_views, size, max_samples=384, device=None):
        import pycolmap

        if size < 1 or max_samples < 1:
            raise ValueError("Expected a positive image size and depth sample count")
        self.size = int(size)
        names = [v.image_name for v in train_views]
        if len(set(names)) != len(names) or any(
            capture(v)[0] % 13 == 7 for v in train_views
        ):
            raise ValueError(
                "Depth supervision requires unique training views outside the 043 held-out times"
            )
        self.index = {name: i for i, name in enumerate(names)}
        self.active = set()
        self.metadata = {
            "training_views": len(names),
            "stage_size": self.size,
            "sample_cap": int(max_samples),
            "views_with_depth": 0,
            "selected_observations": 0,
            "triangulated_points": 0,
            "agreement_px_at_1152": 2.0,
            "minimum_rms_ray_spread_deg": 1.0,
            "minimum_distinct_training_times": 2,
        }
        samples = np.zeros((len(names), max_samples, 4), dtype=np.float32)
        samples[..., 2] = 1
        sparse = Path(data) / "sparse"
        if not (sparse / "images.bin").is_file():
            sparse = sparse / "0"
        model = pycolmap.Reconstruction(str(sparse))
        images = {
            im.name: im
            for im in model.images.values()
            if im.name in self.index and im.has_pose
        }
        # The XYZ positions from the global reconstruction can include held-out observations.
        # Use its track IDs for correspondence and fit the actual targets from training rays.
        point_ids = np.array(sorted(model.points3D.keys()), dtype=np.int64)
        views = []
        ids = []
        xy = []
        rays = []
        centers = []
        ts = []
        physical = []
        rotations = []
        translations = []
        intrinsics = []
        native_sizes = []
        for v in train_views:
            im = images.get(v.image_name)
            if im is None:
                raise ValueError(f"Unregistered training camera {v.image_name}")
            cam = model.cameras[im.camera_id]
            if cam.model_name != "PINHOLE" or cam.width != cam.height:
                raise ValueError(
                    "Depth guide requires square projected PINHOLE cameras"
                )
            k = cam.calibration_matrix()
            transform = im.cam_from_world()
            r = transform.rotation.matrix()
            t = transform.translation
            rotations.append(r)
            translations.append(t)
            intrinsics.append(k)
            native_sizes.append(cam.width)
            observations = im.get_observation_points2D()
            if not observations:
                continue
            uv = np.array([o.xy for o in observations], dtype=np.float64)
            pid = np.array([o.point3D_id for o in observations], dtype=np.int64)
            usable = (
                np.isfinite(uv).all(axis=1)
                & (uv >= 0).all(axis=1)
                & (uv <= cam.width).all(axis=1)
            )
            if not usable.any():
                continue
            uv, pid = uv[usable], pid[usable]
            idx = np.searchsorted(point_ids, pid)
            # get_observation_points2D only returns registered points.
            if np.any(idx >= len(point_ids)) or np.any(point_ids[idx] != pid):
                raise ValueError("Invalid sparse point association")
            unit = (
                np.column_stack(
                    (
                        (uv[:, 0] - k[0, 2]) / k[0, 0],
                        (uv[:, 1] - k[1, 2]) / k[1, 1],
                        np.ones(len(uv)),
                    )
                )
                @ r
            )
            unit /= np.linalg.norm(unit, axis=1, keepdims=True)
            timestamp, direction = capture(v)
            lens = direction.split("_", 1)[0]
            if lens not in ("a", "b"):
                raise ValueError("Unknown Insta360 physical lens")
            views.append(np.full(len(uv), self.index[v.image_name], dtype=np.int32))
            ids.append(idx)
            xy.append(uv)
            rays.append(unit)
            centers.append(np.broadcast_to(-r.T @ t, (len(uv), 3)))
            ts.append(np.full(len(uv), timestamp, dtype=np.int64))
            physical.append(np.full(len(uv), lens == "b", dtype=np.int8))
        if ids:
            owner, point, uv, ray, ctr, times, lens = (
                np.concatenate(items)
                for items in (views, ids, xy, rays, centers, ts, physical)
            )
            # Neighboring virtual headings from one capture/lens reuse a true detector measurement.
            # Count it once when triangulating; retain its projection in each supervised target.
            key = (point * (times.max() + 1) + times) * 2 + lens
            unique = np.unique(key, return_index=True)[1]
            xyz, good, spread = triangulate(
                point[unique], ray[unique], ctr[unique], times[unique], len(point_ids)
            )
            self.metadata["triangulated_points"] = int(good.sum())
            self.metadata["independent_training_rays"] = len(unique)
            pos = (
                np.einsum("nij,nj->ni", np.asarray(rotations)[owner], xyz[point])
                + np.asarray(translations)[owner]
            )
            z = pos[:, 2]
            karr = np.asarray(intrinsics)[owner]
            width = np.asarray(native_sizes)[owner]
            with np.errstate(divide="ignore", invalid="ignore"):
                projected = (
                    pos[:, :2] / z[:, None] * karr[:, (0, 1), (0, 1)] + karr[:, :2, 2]
                )
                err = np.linalg.norm(projected - uv, axis=1) * 1152 / width
            valid = good[point] & (z > 0) & np.isfinite(err) & (err <= 2.0)
            # Reject a track if most duplicate-free training rays disagree after the fit.
            support = np.bincount(
                point[unique], weights=valid[unique], minlength=len(point_ids)
            )
            count = np.bincount(point[unique], minlength=len(point_ids))
            accepted = unique[valid[unique]]
            time_range = int(times.max()) + 1
            surviving_time_ids = np.unique(
                point[accepted] * time_range + times[accepted]
            )
            surviving_times = np.bincount(
                surviving_time_ids // time_range, minlength=len(point_ids)
            )
            valid &= surviving_times[point] >= 2
            valid &= (support[point] >= 2) & (support[point] >= 0.75 * count[point])
            self.metadata["supported_points"] = len(np.unique(point[valid]))
            self.metadata["eligible_observations"] = int(valid.sum())
            scaled = uv * (self.size / width[:, None])
            valid &= np.all((scaled >= 0.5) & (scaled <= self.size - 0.5), axis=1)
            quality = np.minimum(1, spread[point] / np.sin(np.deg2rad(5))) * np.exp(
                -0.5 * np.square(err / 1.5)
            )
            # Observations were appended in view order.
            edges = np.searchsorted(owner, np.arange(len(names) + 1))
            for i, name in enumerate(names):
                ix = np.flatnonzero(valid[edges[i] : edges[i + 1]]) + edges[i]
                if not len(ix):
                    continue
                keep = ix[balanced(scaled[ix], quality[ix], self.size, max_samples)]
                samples[i, : len(keep), :2] = scaled[keep]
                samples[i, : len(keep), 2] = z[keep]
                samples[i, : len(keep), 3] = quality[keep]
                self.active.add(name)
            self.metadata["selected_observations"] = int(
                np.count_nonzero(samples[..., 3])
            )
            self.metadata["views_with_depth"] = len(self.active)
            if self.active:
                depth = samples[..., 2][samples[..., 3] > 0]
                self.metadata["depth_quantiles_01_50_99"] = [
                    float(x) for x in np.percentile(depth, [1, 50, 99])
                ]
        # The MLX benchmark shares this triangulation. Avoid importing PyTorch
        # alongside the independently linked OpenMP in macOS PyCOLMAP.
        if device == "numpy":
            self.samples = samples
            return
        import torch

        self.samples = torch.as_tensor(
            samples, device=device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

    def loss(
        self, view, depth, alpha, crop_xy=(0, 0), mask=None, far_weight=0.0, stats=False
    ):
        """Return a dimensionless scalar and optional detached tensor diagnostics.

        depth and alpha each have shape [1,H,W,1]. depth is camera-z from gsplat's
        RGB+ED mode. mask is the corresponding photometric crop with positive valid pixels.
        crop_xy is the top-left on the uncropped stage grid, in pixel units.
        """
        import torch
        import torch.nn.functional as F

        if (
            depth.ndim != 4
            or depth.shape[0] != 1
            or depth.shape[-1] != 1
            or alpha.shape != depth.shape
        ):
            raise ValueError("Expected single-camera [1,H,W,1] ED and alpha images")
        if self.samples.device != depth.device:
            raise ValueError("Depth targets and renderer must share a device")
        name = view.image_name if hasattr(view, "image_name") else str(view)
        if name not in self.index:
            raise ValueError("Depth guide received a view outside its training split")
        if name not in self.active:
            return depth.reshape(-1)[:0].sum(), {}
        h, w = depth.shape[1:3]
        x0, y0 = crop_xy
        sample = self.samples[self.index[name]]
        u = sample[:, 0] - x0
        v = sample[:, 1] - y0
        # COLMAP measures a pixel center at (x+.5, y+.5).
        grid = torch.stack((2 * u / w - 1, 2 * v / h - 1), -1).view(1, 1, -1, 2)

        def at(image):
            return F.grid_sample(
                image.permute(0, 3, 1, 2),
                grid,
                mode="bilinear",
                padding_mode="zeros",
                align_corners=False,
            ).flatten()

        observed = at(depth)
        opacity = at(alpha.detach())
        valid = (
            (u >= 0.5)
            & (v >= 0.5)
            & (u <= w - 0.5)
            & (v <= h - 0.5)
            & torch.isfinite(observed)
            & torch.isfinite(opacity)
        )
        if mask is not None:
            valid = valid & (at(mask.detach().float()) > 0.995)
        # Detached visibility prevents an opacity shortcut. Low-opacity rays contribute weakly.
        opacity = torch.nan_to_num(opacity).clamp(0, 1)
        weights = sample[:, 3] * valid * opacity / (opacity + 0.12)
        target = sample[:, 2]
        ratio = (
            torch.nan_to_num(observed, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0)
            / target
        )
        # A relative offset bounds d(log depth)/d(depth) for a camera-enclosing Gaussian.
        log_ratio = torch.log((ratio + 0.03) / 1.03)
        residual = F.relu(-0.15 - log_ratio)
        penalty = F.smooth_l1_loss(
            residual, torch.zeros_like(residual), beta=0.15, reduction="none"
        )
        if far_weight:
            far = F.relu(log_ratio - 0.33)
            penalty = penalty + far_weight * F.smooth_l1_loss(
                far, torch.zeros_like(far), beta=0.15, reduction="none"
            )
        divisor = (sample[:, 3] * valid).sum().clamp_min(1.0)
        value = (weights * penalty).sum() / divisor
        if not stats:
            return value, {}
        count = (sample[:, 3] > 0) & valid
        return value, {
            "samples": count.sum().detach(),
            "too_near_fraction": (
                (count & (residual > 0)).sum() / count.sum().clamp_min(1)
            ).detach(),
            "mean_depth_ratio": (
                (weights * ratio).sum() / weights.sum().clamp_min(1)
            ).detach(),
            "mean_alpha": ((count * opacity).sum() / count.sum().clamp_min(1)).detach(),
        }
