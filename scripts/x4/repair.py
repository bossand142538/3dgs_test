"""Suppress residual person geometry and interpolate locally supported planes."""

import json

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from scipy.spatial.transform import Rotation
from x4.human_volume import locate, votes


def classified(local, volumes, core, seen, masked, support, angle):
    """Reject points only where multiple independent views agree on a human."""
    remove = np.zeros(len(local), bool)
    height = local[:, 2]
    for v in volumes:
        distance = v.distance(local[:, :2])
        standing = v.profile[0] > 0.32
        # With seated people retain low surfaces when the silhouettes stop
        # above the floor. A strong vote on a protruding limb still qualifies.
        main = (distance < 1.25) & (height > (-0.012 if standing else 0.235))
        limb = (distance < 1.72) & (height > 0.01) & (core >= 0.34 * seen) & (support < 0.25 * seen)
        confirmed = (core >= 6) & (angle >= 10) & (masked >= 0.32 * seen)
        person = (main | limb) & confirmed & (height <= v.top)
        # A wide lower outline can be visible in fewer masks than the torso.
        if standing:
            person |= (
                (height > -0.05)
                & (height < 0.48)
                & (distance < 1.25)
                & (masked >= 0.18 * seen)
                & (core >= 5)
                & (angle >= 9)
            )
        else:
            # Below a seated torso, part of a leg can be split off by the
            # foreground object. Require parallax and independent interior
            # votes, preserving surfaces with repeated clear observations.
            person |= (
                (height > 0.016)
                & (height < 0.27)
                & (distance < 1.55)
                & (core >= 8)
                & (angle >= 10)
                & (masked >= 0.25 * seen)
                & (support < 0.38 * seen)
                & (core >= 0.52 * support)
            )
        remove |= person
    return remove


def planes(xyz, radius, floor):
    """Fit horizontal planes from histogram peaks using only local exterior donors."""
    heights = xyz[:, 2]
    if floor and np.sum(np.abs(heights) < 0.026) >= 60:
        yield np.array([0.0, 0.0, 0.0]), True
    hist, edges = np.histogram(heights, bins=np.arange(0.12, 0.91, 0.012))
    smoothed = gaussian_filter1d(hist.astype(float), 1.0)
    peaks, _ = find_peaks(smoothed, distance=6, prominence=max(18, len(heights) * 0.004))
    for k in sorted(peaks, key=lambda j: -smoothed[j])[:4]:
        height = (edges[k] + edges[k + 1]) / 2
        select = np.abs(heights - height) < 0.023
        if select.sum() < 100:
            continue
        matrix = np.column_stack((xyz[:, :2], np.ones(len(xyz))))
        for threshold in (0.015, 0.011):
            coeff = np.linalg.lstsq(matrix[select], heights[select], rcond=None)[0]
            select = np.abs(matrix @ coeff - heights) < threshold
        if (
            np.linalg.norm(coeff[:2]) > 0.09
            or select.sum() < 90
            or np.median(abs(heights[select] - matrix[select] @ coeff)) > 0.006
        ):
            continue
        footprint = np.unique(np.floor(xyz[select, :2] / 0.032), axis=0)
        if len(footprint) >= 34 and np.min(np.ptp(footprint, axis=0)) * 0.032 >= radius:
            yield coeff, False


def bilateral_fill(sites, colors, queries):
    """Fill only between opposing patches of similar material on the same plane."""
    import cv2

    # Rasterize the donor support once. Search pairs of rays around each
    # proposed sample instead of extrapolating a connected convex hull.
    scale = 100
    padding = 150
    shape = (2 * padding + 1,) * 2
    x, y = np.rint(sites * scale + padding).astype(int).T
    total = np.zeros((*shape, 4), np.float32)
    np.add.at(total, (y, x), np.column_stack([colors, np.ones(len(x))]))
    total = cv2.boxFilter(total, -1, (9, 9), normalize=False)
    image = total[:, :, :3] / np.maximum(1, total[:, :, 3:])
    eligible = total[:, :, 3] >= 3
    sums = np.zeros((len(queries), 3))
    weight = np.zeros(len(queries))
    tests = np.zeros(len(queries))
    origin = queries * scale + padding
    steps = np.arange(3, 66, 3)

    def first(delta):
        pos = np.rint(origin[:, None, :] + delta).astype(int)
        xx, yy = pos.transpose(2, 0, 1)
        present = eligible[yy, xx]
        hit = present.argmax(axis=1)
        ix = np.arange(len(queries))
        rgb = image[yy[ix, hit], xx[ix, hit]]
        return present.sum(axis=1) >= 2, steps[hit], rgb

    for angle in np.arange(24) * np.pi / 24:
        offset = steps[:, None] * np.array([np.cos(angle), np.sin(angle)])
        ok1, d1, c1 = first(offset)
        ok2, d2, c2 = first(-offset)
        accept = ok1 & ok2 & (np.max(abs(c1 - c2), axis=1) < 0.20) & (d1 + d2 <= 84)
        quality = accept / (1.0 + (d1 + d2) / 20)
        tests += accept
        sums += quality[:, None] * (c1 * d2[:, None] + c2 * d1[:, None]) / (d1 + d2)[:, None]
        weight += quality
    return tests >= 2, sums / np.maximum(weight[:, None], 1e-8)


def supported_colors(material):
    """Do not propagate black unobserved seeds or unconstrained SH coefficients."""
    intensity = material.mean(axis=1)
    # A valid shadow can be much darker than the rest of the material. Use
    # relative bounds except for clipped / unobserved black and white seeds.
    valid = np.isfinite(material).all(axis=1) & (intensity > 0.016) & (intensity < 0.99)
    valid &= (material.min(axis=1) > -0.05) & (material.max(axis=1) < 1.08)
    if valid.any():
        typical = np.median(intensity[valid])
        valid &= (intensity >= 0.45 * typical) & (intensity <= 1.65 * typical)
    return valid


def patch_samples(local, rgb, volumes, opaque, removed):
    """Return small planar patches behind supported floor and furniture only."""
    spacing = 0.010
    patches = []
    for v in volumes:
        xy = local[:, :2] - v.center
        d = np.linalg.norm(xy, axis=1)
        extent = v.distance(local[:, :2])
        donors = (d <= 0.80) & (extent > 1.16) & opaque & (~removed)
        if donors.sum() < 100:
            continue
        points = local[donors] - np.r_[v.center, 0.0]
        colors = rgb[donors]
        around = np.arange(-0.42, 0.42 + spacing / 2, spacing)
        grid = np.stack(np.meshgrid(around, around), axis=-1).reshape(-1, 2)
        grid = grid[v.distance(grid + v.center) < 1.53]
        candidates = []
        for coeff, floor in planes(points, v.radii.max(), True):
            error = np.abs(points[:, 2] - points[:, :2] @ coeff[:2] - coeff[2])
            strong = error < (0.029 if floor else 0.014)
            strong[strong] = supported_colors(colors[strong])
            if strong.sum() < 60:
                continue
            sites = points[strong, :2]
            material = colors[strong]
            if floor:
                from scipy.spatial import cKDTree

                distance, indices = cKDTree(sites).query(grid, k=48)
                valid = distance[:, -1] < 0.55
                tint = np.median(material[indices], axis=1)
            else:
                valid, tint = bilateral_fill(sites, material, grid)
            if valid.sum() < 20:
                continue
            coords = grid[valid]
            luminance = tint[valid]
            z = coords @ coeff[:2] + coeff[2] - (0.014 if floor else 0.006)
            patch = (np.column_stack([coords + v.center, z]), np.clip(luminance, 0, 1), floor)
            if floor:
                patches.append(patch)
            else:
                # Prefer a continuous material bridging the occluder over
                # a denser but spatially isolated histogram peak.
                candidates.append((np.sqrt(strong.sum()) * valid.sum(), patch))
        if candidates:
            patches.append(max(candidates, key=lambda entry: entry[0])[1])
    return patches, spacing


def repair(work, model, degree=3):
    from refine_room import FIELDS, model_from

    depth = json.loads((work / "stereo/metrics.json").read_text())
    if depth["split"] != "train":
        raise ValueError("Expected training-only depth")
    frame, volumes, observations = locate(work, depth)
    report = dict(
        observations=len(observations),
        volumes=[v.report() for v in volumes],
        removed=0,
        interpolatedFloor=0,
        interpolatedSurfaces=0,
        interpolatedBackground=0,
    )
    if not volumes:
        report["reason"] = (
            "no supported stationary person volume" if frame else "insufficient floor evidence"
        )
        return model, report
    xyz = np.asarray(model.means[0])
    rgb = np.asarray(model.features_dc[0]) * 0.2820947918 + 0.5
    local = frame.local(xyz)
    close = np.zeros(len(xyz), bool)
    for volume in volumes:
        close |= (
            (volume.distance(local[:, :2]) < 1.8) & (local[:, 2] > -0.02) & (local[:, 2] < volume.top)
        )
    if not close.any():
        report["reason"] = "no residual geometry inside detected volumes"
        return model, report
    core, seen, masked, support, angle = votes(xyz[close], observations, frame.height, rgb[close])
    bad = classified(local[close], volumes, core, seen, masked, support, angle)
    removed = np.zeros(len(xyz), bool)
    removed[close] = bad
    if removed.sum() > min(25000, 0.035 * len(xyz)):
        report["reason"] = "uncertain silhouette extent"
        return model, report
    report["removed"] = int(removed.sum())
    opaque = np.asarray(model.opacity_logits[0]).reshape(-1) > -1.7
    # Reject upright or isotropic splats as donors for horizontal patches.
    scales = np.asarray(model.log_scales[0])
    near = np.zeros(len(xyz), bool)
    for volume in volumes:
        near |= np.linalg.norm(local[:, :2] - volume.center, axis=1) < 0.81
    ids = np.flatnonzero(near & opaque)
    if len(ids):
        rotations = Rotation.from_quat(np.asarray(model.quats[0])[ids][:, [1, 2, 3, 0]]).as_matrix()
        alignment = np.take_along_axis(
            frame.axes[2] @ rotations, scales[ids].argmin(1)[:, None], axis=1
        )[:, 0]
        opaque[ids] = (abs(alignment) > 0.83) & (np.ptp(scales[ids], axis=1) > 0.30)
    patches, spacing = patch_samples(local, rgb, volumes, opaque, removed)
    arrays = [np.asarray(getattr(model, key))[:, ~removed] for key in FIELDS]
    if patches and sum(len(p[0]) for p in patches) < min(60000, 0.14 * len(xyz)):
        pos = frame.world(np.concatenate([p[0] for p in patches]))
        n = len(pos)
        rotation = Rotation.from_matrix(frame.axes.T).as_quat()[[3, 0, 1, 2]]
        report["interpolatedFloor"] = sum(len(p[0]) for p in patches if p[2])
        report["interpolatedSurfaces"] = n - report["interpolatedFloor"]
        extra = (
            pos,
            np.tile(rotation, (n, 1)),
            np.tile(np.log(spacing * frame.height * np.array([1.08, 1.08, 0.12])), (n, 1)),
            (np.concatenate([p[1] for p in patches]) - 0.5) / 0.2820947918,
            np.zeros((n, *model.features_rest.shape[2:])),
            np.zeros((n, *arrays[-1].shape[2:])),
        )
        arrays = [
            np.concatenate((a, b.astype("f4")[None]), axis=1)
            for a, b in zip(arrays, extra, strict=True)
        ]
    # Clear silhouettes can still leave see-through patches. Repair only
    # low-alpha gaps with bilateral support and independent reprojections.
    from x4.completion import complete

    fitted, report["interpolatedBackground"] = complete(
        work, model_from(arrays), frame, volumes, set(depth["holdout_times"]), degree
    )
    return fitted, report
