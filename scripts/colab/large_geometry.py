"""Keep opaque Gaussian support out of the measured X4 camera path."""

import math
import os
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def _capture(name):
    folder, filename = name.split("/", 1)
    return folder.split("_")[0], int(Path(filename).stem.split("_")[-1])


def _observations(model, images):
    xyz = {k: np.asarray(p.xyz) for k, p in model.points3D.items()}
    depth = []
    point_ids = []
    for im in images.values():
        # Bound sampling per view so texture-rich views do not dominate the clip plane.
        obs = im.get_observation_points2D()
        if not obs:
            continue
        obs = obs[:: max(1, math.ceil(len(obs) / 128))]
        points = np.stack([xyz[o.point3D_id] for o in obs])
        xy = np.stack([o.xy for o in obs])
        pose = im.cam_from_world()
        coords = points @ pose.rotation.matrix().T + pose.translation
        uv = model.cameras[im.camera_id].img_from_cam(coords)
        valid = (coords[:, 2] > 0) & (np.linalg.norm(uv - xy, axis=1) < 3)
        depth.extend(coords[valid, 2])
        point_ids.extend(o.point3D_id for o, ok in zip(obs, valid) if ok)
    result = np.array(depth)
    if len(result) < 16:
        raise ValueError(
            "Too few positive, reprojected observations to bound the near plane"
        )
    ids = np.asarray(point_ids)
    # A collapsed, single-time track can have small reprojection error in several
    # co-located virtual views. Confirm real triangulation in the tail setting
    # the near plane, using independent training times and angular parallax.
    close = np.unique(ids[result <= np.percentile(result, 1)])
    rejected = [
        pid
        for pid in close
        if not _valid_close_track(model.points3D[int(pid)], model, images)
    ]
    valid = ~np.isin(ids, rejected)
    if not np.any(valid):
        raise ValueError("No independently triangulated near-depth sample")
    return result[valid], len(rejected)


def _path(images):
    centers = {}
    for im in images:
        key = _capture(im.name)
        center = im.projection_center()
        if key in centers and not np.allclose(
            center, centers[key], rtol=1e-5, atol=1e-6
        ):
            raise ValueError("Virtual views of the same lens disagree on camera center")
        centers[key] = center
    pairs = [
        (point, centers[(lens, i + 1)])
        for (lens, i), point in centers.items()
        if (lens, i + 1) in centers
    ]
    spacing = np.array([np.linalg.norm(b - a) for a, b in pairs])
    regular = spacing[spacing > 1e-8]
    step = np.median(regular) if len(regular) else 0.0
    # Endpoints remain included even across missing captures or large jumps.
    pairs = [(a, b) for (a, b), gap in zip(pairs, spacing) if 1e-8 < gap <= 2.5 * step]
    pairs.extend((p, p) for p in centers.values())
    return np.array(pairs), len(centers), float(step)


class Geometry:
    def __init__(self, segments, near, step, report):
        self.near_plane = float(near)
        self.report = report
        self.segments = np.asarray(segments, np.float32)
        self.start = self.segments[:, 0]
        self.delta = self.segments[:, 1] - self.start
        self.length2 = np.einsum("ij,ij->i", self.delta, self.delta)
        positions = []
        segment_ids = []
        spacing = 0.0
        for j, (a, b) in enumerate(self.segments):
            length = np.linalg.norm(b - a)
            if length == 0:
                positions.append(a[None])
                segment_ids.append(np.array([j]))
                continue
            divisions = max(1, math.ceil(length / max(near, step / 5, 1e-10)))
            # Segment endpoints are already represented by the point segments.
            t = (np.arange(divisions) + 0.5) / divisions
            positions.append(a[None] + t[:, None] * (b - a))
            segment_ids.append(np.full(divisions, j))
            spacing = max(spacing, length / divisions / 2)
        self.tree = cKDTree(np.concatenate(positions))
        self.sample_segments = np.concatenate(segment_ids)
        self.max_sample_error = float(spacing)
        self.support = None
        self.report["training"] = {
            "calls": 0,
            "scale_reductions": 0,
            "opacity_suppressions": 0,
        }

    def path_distance(self, xyz):
        # Upper bound from a point on a measured segment. Every segment is covered
        # within max_sample_error, so subtracting this error is a conservative cull.
        _, which = self.tree.query(xyz, workers=4)
        seg = self.sample_segments[which]
        v = xyz - self.start[seg]
        direction = self.delta[seg]
        fraction = np.divide(
            np.einsum("ij,ij->i", v, direction), np.maximum(self.length2[seg], 1e-30)
        ).clip(0, 1)
        return np.linalg.norm(v - fraction[:, None] * direction, axis=1)

    def limit_initial_(self, splats):
        import torch

        with torch.no_grad():
            xyz = splats["means"].detach().cpu().numpy()
            distance = self.path_distance(xyz)
            # Limit only an isotropic seed's initial footprint; centers and colors stay exact.
            ceiling = torch.as_tensor(
                np.log(np.maximum(distance / 3, 1e-15)),
                dtype=splats["scales"].dtype,
                device=splats["scales"].device,
            )[:, None]
            original = splats["scales"]
            count = int(torch.any(original > ceiling, dim=1).sum().item())
            original.copy_(torch.minimum(original, ceiling))
        self.report["initial_sigma_capped"] = count
        return count

    def _decisions(self, splats):
        import torch

        means = splats["means"]
        maximum = splats["scales"].detach().max(1).values.exp()
        if means.is_cuda and len(means) >= 65_536 and os.getenv("SPLAT_PATH_FILTER") != "cpu":
            from gpu_train_path import select

            ix = select(self, means.detach(), maximum)
        else:
            nearest = self.path_distance(means.detach().cpu().numpy())
            ix = np.flatnonzero(
                nearest - self.max_sample_error
                <= np.maximum(2 * self.near_plane, 2.5 * maximum.cpu().numpy())
            )
        if not len(ix):
            return ix, np.empty(0, np.float32), np.empty(0, bool)
        index = torch.as_tensor(ix, device=means.device)
        q = splats["quats"].detach()[index]
        norm = torch.linalg.vector_norm(q, dim=1)
        if (norm < 1e-12).any().item():
            raise ValueError("Zero quaternion in camera-volume validation")
        w, x, y, z = (q / norm[:, None]).unbind(1)
        rotations = torch.stack(
            (
                1 - 2 * (y * y + z * z),
                2 * (x * y - z * w),
                2 * (x * z + y * w),
                2 * (x * y + z * w),
                1 - 2 * (x * x + z * z),
                2 * (y * z - x * w),
                2 * (x * z - y * w),
                2 * (y * z + x * w),
                1 - 2 * (x * x + y * y),
            ),
            dim=1,
        ).reshape(-1, 3, 3)
        sigmas = splats["scales"].detach()[index].exp().clamp_min_(1e-15)
        alphas = splats["opacities"].detach()[index].sigmoid()
        positions = means.detach()[index]
        start = torch.as_tensor(self.start, device=means.device)
        delta = torch.as_tensor(self.delta, device=means.device)
        length2 = torch.as_tensor(self.length2, device=means.device).clamp_min(1e-25)
        factors = []
        drops = []
        # Bound temporary NxSx3 tensors on CUDA as well as on CPU. Rotation and
        # Mahalanobis arithmetic stay on the same device that stores the splats.
        batch = max(
            1, min(2048, (262144 if means.is_cuda else 65536) // len(self.start))
        )
        for first in range(0, len(ix), batch):
            sl = slice(first, min(first + batch, len(ix)))
            points = positions[sl]
            sigma = sigmas[sl]
            rot = rotations[sl]
            vec = start[None] - points[:, None]
            frac = (-(vec * delta).sum(2) / length2).clamp_(0, 1)
            dvec = vec + frac[:, :, None] * delta
            d2, closest = dvec.square().sum(2).min(1)
            n = torch.arange(len(points), device=means.device)
            distance = d2.sqrt_()
            ray = dvec[n, closest] / distance[:, None].clamp_min(1e-15)
            local = torch.bmm(vec, rot) / sigma[:, None]
            motion = torch.matmul(delta, rot) / sigma[:, None]
            frac = (
                -(local * motion).sum(2) / motion.square().sum(2).clamp_min_(1e-25)
            ).clamp_(0, 1)
            md = (local + frac[:, :, None] * motion).square().sum(2).amin(1).sqrt_()
            reaches = (md < 2) & (alphas[sl] * (-0.5 * md.square()).exp() > 0.08)
            factors.append(torch.where(reaches, (md / 3).clamp_(1e-4, 1), 1))
            # Minor transverse sigma rejects billboards filling a nearby camera
            # without penalizing a narrow edge solely because its major axis is long.
            ax = torch.zeros_like(ray)
            ax.scatter_(1, ray.abs().argmin(1, keepdim=True), 1)
            u = torch.linalg.cross(ray, ax)
            u = u / torch.linalg.vector_norm(u, dim=1, keepdim=True).clamp_min_(1e-15)
            v = torch.linalg.cross(ray, u)
            us = torch.bmm(u[:, None], rot)[:, 0] * sigma
            vs = torch.bmm(v[:, None], rot)[:, 0] * sigma
            a = us.square().sum(1)
            b = vs.square().sum(1)
            c = (us * vs).sum(1)
            minor = (0.5 * (a + b - torch.hypot(a - b, 2 * c))).clamp_min_(0).sqrt_()
            drops.append(
                (distance < 0.5 * self.near_plane)
                | (
                    (distance < 2 * self.near_plane)
                    & (minor > 0.2 * distance.clamp_min(self.near_plane / 2))
                )
            )
        factor = torch.cat(factors).cpu().numpy()
        drop = torch.cat(drops).cpu().numpy()
        if drop.any() and self.support is not None:
            # Preserve close surfaces with actual seed support in this same volume.
            hit = np.flatnonzero(drop)
            candidates = positions[torch.as_tensor(hit, device=means.device)]
            d = self.support.query(candidates.cpu().numpy(), workers=4)[0]
            drop[hit[d < self.near_plane]] = False
        return ix, factor, drop

    def _apply(self, splats, export):
        import torch

        with torch.no_grad():
            ix, factor, drop = self._decisions(splats)
            device = splats["means"].device
            scale_rows = (factor < 0.99999) & ~drop
            if scale_rows.any():
                rows = torch.as_tensor(ix[scale_rows], device=device)
                correction = torch.as_tensor(np.log(factor[scale_rows]), device=device)
                splats["scales"][rows] += correction[:, None]
            if drop.any() and not export:
                rows = torch.as_tensor(ix[drop], device=device)
                current = splats["opacities"][rows]
                splats["opacities"][rows] = torch.clamp(current, max=-8.0)
            changed = {
                "scale_reductions": int(scale_rows.sum()),
                "opacity_suppressions": int(drop.sum()),
            }
            if export:
                keep = torch.ones(len(splats["means"]), dtype=torch.bool, device=device)
                keep[torch.as_tensor(ix[drop], device=device)] = False
                self.report["export"] = {
                    **changed,
                    "removed": int(drop.sum()),
                    "rows_before": len(keep),
                }
                return keep
            stats = self.report["training"]
            stats["calls"] += 1
            for k, v in changed.items():
                stats[k] += v
            return changed

    def training_guard_(self, splats):
        return self._apply(splats, False)

    def export_mask(self, splats):
        return self._apply(splats, True)


def _valid_close_track(pt, model, images):
    rays = []
    captures = set()
    for el in pt.track.elements:
        im = images.get(int(el.image_id))
        if im is None:
            continue
        key = _capture(im.name)[1]
        if key in captures:
            continue
        c = im.cam_from_world() * pt.xyz
        if c[2] <= 0:
            continue
        xy = model.cameras[im.camera_id].img_from_cam(c)
        if np.linalg.norm(xy - im.points2D[el.point2D_idx].xy) > 3:
            continue
        vec = pt.xyz - im.projection_center()
        if np.linalg.norm(vec) > 0:
            ray = vec / np.linalg.norm(vec)
            if rays and np.min(np.asarray(rays) @ ray) < np.cos(np.deg2rad(1.5)):
                return True
            rays.append(ray)
            captures.add(key)
    return False


def prepare(data, xyz, rgb):
    import pycolmap

    sparse = Path(data) / "sparse"
    model = pycolmap.Reconstruction(
        str(sparse if (sparse / "images.bin").is_file() else sparse / "0")
    )
    images = {int(im.image_id): im for im in model.images.values() if im.has_pose}
    segments, physical, step = _path(images.values())
    # Thresholds are estimated using training-camera geometry before Gaussian optimization.
    training = {i: im for i, im in images.items() if (_capture(im.name)[1] - 7) % 13}
    depth, untrusted = _observations(model, training)
    points = list(model.points3D.values())
    sparse_xyz = np.float32([p.xyz for p in points])
    near = min(0.125 * float(np.percentile(depth, 0.1)), 0.25 * float(np.min(depth)))
    if near <= 0 or not np.isfinite(near):
        raise ValueError("Invalid calibrated near plane")
    report = {
        "physical_camera_centers": physical,
        "registered_virtual_views": len(images),
        "positive_track_depth_count": len(depth),
        "unverified_low_depth_tracks_excluded": untrusted,
        "optical_depth_min": float(depth.min()),
        "optical_depth_p001": float(np.percentile(depth, 0.1)),
        "median_capture_spacing": step,
        "near_plane": near,
        "thresholds": {
            "depth_fraction_p001": 0.125,
            "depth_fraction_min": 0.25,
            "maximum_optical_weight_at_camera": 0.08,
            "penetration_mahalanobis": 2.0,
            "post_shrink_mahalanobis": 3.0,
            "unsupported_near_radius_fraction": 0.5,
            "unsupported_sheet_near_fraction": 2.0,
            "minimum_transverse_slope": 0.2,
        },
        "seed_rows_before": len(xyz),
        "sparse_input_count": len(points),
    }
    guard = Geometry(segments, near, step, report)
    dist = guard.path_distance(xyz)
    check = np.flatnonzero(dist - guard.max_sample_error < 2 * near)
    bad = np.zeros(len(xyz), bool)
    if len(check):
        sparse_tree = cKDTree(sparse_xyz)
        tree = cKDTree(xyz)
        for i in check:
            # Exact Euclidean clearance to the closest point of any measured segment.
            delta = xyz[i] - guard.start
            frac = np.clip(
                np.sum(delta * guard.delta, axis=1) / np.maximum(guard.length2, 1e-25),
                0,
                1,
            )
            d = np.linalg.norm(delta - frac[:, None] * guard.delta, axis=1).min()
            if d >= 2 * near:
                continue
            s, k = sparse_tree.query(xyz[i])
            if s <= max(1e-8, near * 1e-5):
                bad[i] = not _valid_close_track(points[k], model, images)
            else:
                neighbours = tree.query(xyz[i], k=min(5, len(xyz)))[0]
                bad[i] = s > max(0.25 * d, 0.2 * near) and neighbours[-1] > max(
                    0.35 * d, 0.15 * near
                )
    keep = ~bad
    if keep.sum() < 4:
        raise ValueError("Insufficient camera-safe seed points")
    guard.support = cKDTree(xyz[keep])
    report.update(
        seed_rows_after=int(keep.sum()),
        unsupported_close_seeds_removed=int(bad.sum()),
        nearest_initial_point_to_sampled_path=float(dist[keep].min()),
    )
    return xyz[keep], rgb[keep], guard
