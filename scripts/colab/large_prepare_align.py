"""Estimate scale, rotation and translation from camera poses in a window overlap."""

from itertools import combinations

import numpy as np
from scipy.spatial.transform import Rotation


def identity():
    return {
        "scale": 1.0,
        "rotation": np.eye(3).tolist(),
        "translation": [0.0, 0.0, 0.0],
    }


def compose(a, b):
    r = np.asarray(a["rotation"])
    return {
        "scale": a["scale"] * b["scale"],
        "rotation": (r @ b["rotation"]).tolist(),
        "translation": (
            a["scale"] * (r @ b["translation"]) + a["translation"]
        ).tolist(),
    }


def inverse(t):
    r = np.asarray(t["rotation"]).T
    return {
        "scale": 1 / t["scale"],
        "rotation": r.tolist(),
        "translation": (-r @ t["translation"] / t["scale"]).tolist(),
    }


def align(source, target):
    common = sorted(source.keys() & target.keys(), key=int)
    if len(common) < 6:
        return None
    a, b = [np.asarray([d[k] for k in common]) for d in (source, target)]
    rotation_samples = Rotation.from_matrix(
        b[:, :3, :3] @ a[:, :3, :3].transpose(0, 2, 1)
    )
    angles = (rotation_samples.mean().inv() * rotation_samples).magnitude()
    keep = angles < np.deg2rad(5)
    if keep.sum() < max(6, 0.7 * len(common)):
        return None
    r = rotation_samples[keep].mean().as_matrix()
    p = a[keep, :, 3] @ r.T
    q = b[keep, :, 3]
    i, j = np.triu_indices(len(p), 1)
    da = np.linalg.norm(p[i] - p[j], axis=1)
    db = np.linalg.norm(q[i] - q[j], axis=1)
    baseline = np.percentile(db, 85)
    informative = (da > max(1e-8, np.percentile(da, 45))) & (db > baseline * 0.20)
    if not informative.any() or baseline < 1e-7:
        return None
    scale = float(np.median(db[informative] / da[informative]))
    t = np.median(q - scale * p, axis=0)
    residual = np.linalg.norm(scale * p + t - q, axis=1) / baseline
    active = residual < 0.09
    if active.sum() < max(6, 0.70 * len(common)):
        return None
    # Refit similarity using camera orientations to handle nearly collinear trajectories.
    r = rotation_samples[keep][active].mean().as_matrix()
    p = a[keep, :, 3][active] @ r.T
    q = q[active]
    centered = p - p.mean(0)
    scale = float(np.sum(centered * (q - q.mean(0))) / np.sum(centered**2))
    t = q.mean(0) - scale * p.mean(0)
    err = float(np.median(np.linalg.norm(scale * p + t - q, axis=1)) / baseline)
    if not 0 < scale < 1e6 or not np.isfinite(err) or err > 0.06:
        return None
    return (
        {"scale": scale, "rotation": r.tolist(), "translation": t.tolist()},
        {
            "shared": len(common),
            "inliers": int(active.sum()),
            "relative_median_error": err,
        },
    )


def assign_components(blocks):
    graph = {b["id"]: [] for b in blocks}
    links = []
    for a, b in combinations(blocks, 2):
        if abs(a["window_index"] - b["window_index"]) > 1:
            continue
        fit = align(b["poses"], a["poses"])
        if fit is None:
            continue
        transform, stats = fit
        graph[a["id"]].append((b["id"], transform, stats["inliers"]))
        graph[b["id"]].append((a["id"], inverse(transform), stats["inliers"]))
        links.append({"from": b["id"], "to": a["id"], **stats})
    transforms = {}
    component = -1
    for block in blocks:
        first = block["id"]
        if first in transforms:
            continue
        component += 1
        transforms[first] = (component, identity())
        queue = [first]
        while queue:
            current = queue.pop(0)
            for other, transform, _ in sorted(graph[current], key=lambda e: -e[2]):
                if other not in transforms:
                    transforms[other] = (
                        component,
                        compose(transforms[current][1], transform),
                    )
                    queue.append(other)
    for b in blocks:
        b["component"], b["world_from_block"] = transforms[b["id"]]
    return links
