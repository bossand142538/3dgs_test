"""Check changes in an estimated two-lens path in units of the measured motion."""

from pathlib import Path

import numpy as np
import pycolmap as pc
from scipy.spatial.transform import Rotation
from x4.rig_pairs import STEPS


def paired_frames(model):
    frames = {}
    sides = {}
    for im in model.images.values():
        if not im.has_pose:
            continue
        lens, name = im.name.split("/")
        idx = int(Path(name).stem.split("_")[1])
        if frames.setdefault(idx, im.frame_id) != im.frame_id or lens in sides.setdefault(
            idx, set()
        ):
            raise ValueError("The stereo exposures belong to different rig frames")
        sides[idx].add(lens)
    if (
        len(set(frames.values())) != model.num_reg_frames()
        or len(frames) != model.num_reg_frames()
        or any(s != {"a", "b"} for s in sides.values())
    ):
        raise ValueError("Expected a complete lens pair at every registered instant")
    return frames


def support(model):
    values = {f: 0 for f in model.reg_frame_ids()}
    for im in model.images.values():
        if im.has_pose:
            values[im.frame_id] += im.num_points3D
    return values


def minimum_support(before):
    """Filter weak additions using exactly the same threshold as the acceptance test."""
    return max(18, min(40, int(np.ceil(before["minSupport"] * 0.6))))


def keep_measured(model, count, minimum):
    """Remove all temporary observations, then prune poses that depended on them."""
    manager = pc.ObservationManager(model)
    manager.filter_all_points3D(3.0, 1.5)
    for index, frame in paired_frames(model).items():
        if index > count:
            manager.deregister_frame(frame)
    while True:
        weak = [k for k, n in support(model).items() if n < minimum]
        if not weak:
            break
        for frame in weak:
            manager.deregister_frame(frame)
    model.update_point_3d_errors()


def path(model, seq):
    frame = paired_frames(model)
    poses = [model.frames[frame[idx]].rig_from_world for idx in seq]
    xyz = np.array([pose.inverse().translation for pose in poses])
    rotation = Rotation.from_matrix(np.stack([pose.rotation.matrix() for pose in poses]))
    return xyz, rotation


def quality(model, timestamps):
    seq = sorted(paired_frames(model))
    if len(seq) < 3 or seq[0] < 1 or seq[-1] > len(timestamps) or model.num_points3D() < 1:
        raise ValueError("Insufficient physical frames for checking a path")
    xyz, rot = path(model, seq)
    dt = np.diff(np.asarray(timestamps)[np.array(seq) - 1])
    if not np.all(np.isfinite(dt)) or np.any(dt <= 0):
        raise ValueError("Expected a strictly increasing rig clock")
    speed = np.linalg.norm(np.diff(xyz, axis=0), axis=1) / dt
    spin = np.degrees((rot[1:] * rot[:-1].inv()).magnitude()) / dt
    return dict(
        captures=len(seq),
        points=model.num_points3D(),
        error=model.compute_mean_reprojection_error(),
        minSupport=min(support(model).values()),
        longestGap=int(np.diff([0] + seq + [len(timestamps) + 1]).max() - 1),
        relativePeakSpeed=float(speed.max() / max(float(np.percentile(speed, 70)), 1e-10)),
        peakDegreesPerSecond=float(spin.max()),
    )


def deviation(base, candidate):
    """Measure common poses after fitting just one global similarity, never editing a pose."""
    seq = sorted(paired_frames(base).keys() & paired_frames(candidate).keys())
    if len(seq) < 3:
        raise ValueError("Not enough shared poses")
    p, r = path(base, seq)
    q, a = path(candidate, seq)
    p -= p.mean(0)
    q -= q.mean(0)
    baseline = np.percentile(np.linalg.norm(np.diff(p, axis=0), axis=1), 70)
    if baseline < 1e-10 or np.linalg.norm(q) < 1e-10:
        raise ValueError("No measurable displacement")
    u, s, vt = np.linalg.svd(q.T @ p)
    sign = np.sign(np.linalg.det(u @ vt))
    rotation = u @ np.diag([1.0, 1.0, sign]) @ vt
    scale = (s[0] + s[1] + sign * s[2]) / (q * q).sum()
    change = np.linalg.norm(p - q @ rotation * scale, axis=1) / baseline
    angles = np.degrees((a * Rotation.from_matrix(rotation) * r.inv()).magnitude())
    return dict(
        shared=len(seq),
        p90Steps=float(np.percentile(change, 90)),
        p90Degrees=float(np.percentile(angles, 90)),
    )


def acceptable(before, after, difference):
    """An apparent registration gain may hide a reflected solution, a jump or a weak tail."""
    return bool(
        np.isfinite(list(before.values()) + list(after.values()) + list(difference.values())).all()
        and difference["shared"] == before["captures"]
        and after["captures"] > before["captures"]
        and after["longestGap"] <= before["longestGap"]
        and after["points"] >= before["points"] * 0.95
        and after["minSupport"] >= minimum_support(before)
        and after["error"] <= min(1.6, before["error"] + 0.1)
        and after["relativePeakSpeed"] <= min(8.0, max(4.0, 1.1 * before["relativePeakSpeed"]))
        and after["peakDegreesPerSecond"] <= max(300.0, 1.15 * before["peakDegreesPerSecond"])
        and difference["p90Steps"] <= 1.5
        and difference["p90Degrees"] <= 5.0
    )


def probe(before, after, limit=200):
    """Unseen nearby exposures with the same lens. No pair is used to estimate the path."""
    existing = set(paired_frames(before))
    extra = set(paired_frames(after)) - existing
    groups = [[], []]
    for i in sorted(existing | extra):
        for gap in (4, 6, 7):
            j = i + gap
            if j not in existing | extra or gap in STEPS:
                continue
            group = groups[int(i in extra or j in extra)]
            for lens in "ab":
                group.append((f"{lens}/frame_{i:05d}.jpg", f"{lens}/frame_{j:05d}.jpg"))
    rng = np.random.default_rng(3878)
    return [
        sorted(g[i] for i in rng.choice(len(g), size=min(limit, len(g)), replace=False))
        for g in groups
    ]


def score(model, pairs):
    """Symmetric epipolar error on the sphere and positive depth for nonparallel rays."""
    by_name = {im.name: im for im in model.images.values() if im.has_pose}

    def rays(name, xy):
        im = by_name[name]
        camera = model.cameras[im.camera_id]
        ray = camera.cam_ray_from_img(xy)
        return (
            im.projection_center(),
            ray @ im.cam_from_world().rotation.matrix(),
            camera.mean_focal_length(),
        )

    agreements = []
    for a, b, lhs, rhs, _ in pairs:
        if a not in by_name or b not in by_name:
            agreements.append(0.0)
            continue
        c, l, f = rays(a, lhs)
        d, r, g = rays(b, rhs)
        dist = np.linalg.norm(d - c)
        if dist < 1e-10:
            agreements.append(0.0)
            continue
        delta = (d - c) / dist
        cross = np.cross(l, r)
        nl, nr = np.cross(l, delta), np.cross(r, delta)
        scale = np.sqrt(np.sum((nl / g) ** 2 + (nr / f) ** 2, axis=1))
        error = np.abs(cross @ delta) / np.maximum(scale, 1.0e-10)
        forward = (np.sum(cross * nl, axis=1) < 0) & (np.sum(cross * nr, axis=1) < 0)
        parallel = np.linalg.norm(l - r, axis=1) < 0.006
        agreements.append(float(np.mean((error < 2.5) & (scale > 1e-10) & (forward | parallel))))
    return dict(pairs=len(agreements), agreement=float(np.mean(agreements)) if agreements else None)


def validated(measurements):
    """Require the new segment to agree with held-out pairs and preserve existing accuracy."""
    common, trial, added = (measurements[k] for k in ("original", "candidate", "added"))
    return bool(
        common["pairs"] == trial["pairs"]
        and common["pairs"] >= 6
        and added["pairs"] >= 2
        and all(0.0 <= v["agreement"] <= 1.0 for v in (common, trial, added))
        and trial["agreement"] >= max(0.70, common["agreement"] - 0.025)
        and added["agreement"] >= 0.65
    )
