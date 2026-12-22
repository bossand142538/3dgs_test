"""Image-only revisits for difficult perspective videos.

The visual vocabulary is fitted to masked SIFT observations in the current
capture. VLAD proposes pairs only. Registration, its independent pair check
and triangulation all use measured image points. Timing never creates a pose.
"""

import sqlite3
from contextlib import closing

import numpy as np

LOCAL_LIMIT = 34
PAIR_BASE = 2**31 - 1


def unit(matrix):
    return matrix / np.maximum(np.linalg.norm(matrix, axis=-1, keepdims=True), 1e-8)


def vocabulary(sets, rng, words=96):
    samples = np.vstack([p[:: max(1, len(p) // 120)] for p in sets])
    if len(samples) < words:
        return None
    centers = samples[rng.choice(len(samples), words, replace=False)].copy()
    for _ in range(4):
        assignment = np.argmax(samples @ centers.T, axis=1)
        order = np.argsort(assignment)
        ids, starts = np.unique(assignment[order], return_index=True)
        centers[ids] = unit(np.add.reduceat(samples[order], starts, axis=0))
    return centers


def embeddings(sets, centers):
    residuals = np.zeros((len(sets), *centers.shape), "f4")
    for i, points in enumerate(sets):
        if not len(points):
            continue
        assignment = np.argmax(points @ centers.T, axis=1)
        order = np.argsort(assignment)
        words, starts, sizes = np.unique(assignment[order], return_index=True, return_counts=True)
        residuals[i, words] = (
            np.add.reduceat(points[order], starts, axis=0) - centers[words] * sizes[:, None]
        )
    features = unit(residuals).reshape(len(sets), -1)
    usable = np.any(features != 0, axis=1)
    if np.any(usable):
        features[usable] = unit(features[usable] - features[usable].mean(axis=0))
    return features


def retrieve(database, names):
    """Bound the number of anchors and descriptors even for unusually long inputs."""
    if len(names) <= LOCAL_LIMIT:
        return []
    positions = np.arange(0, len(names), max(3, (len(names) + 383) // 384))
    sets = []
    rng = np.random.default_rng(3345)
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        for i in positions:
            entry = db.execute(
                "SELECT cols, data FROM descriptors JOIN images USING(image_id) WHERE name=?",
                (names[i],),
            ).fetchone()
            if entry is None or entry[0] != 128:
                raise ValueError("VLAD requires masked SIFT descriptors for each image")
            descriptors = np.frombuffer(entry[1] or b"", "u1").reshape(-1, 128)
            if len(descriptors) > 2700:
                descriptors = descriptors[rng.choice(len(descriptors), 2700, replace=False)]
            sets.append(unit(descriptors.astype("f4")))
    centers = vocabulary(sets, rng)
    if centers is None:
        return []
    vectors = embeddings(sets, centers)
    similarity = vectors @ vectors.T
    pairs = set()
    for i, frame in enumerate(positions):
        chosen = []
        for j in np.argsort(-similarity[i]):
            if similarity[i, j] < 0.017:
                break
            peer = positions[j]
            if abs(peer - frame) <= LOCAL_LIMIT or any(abs(n - peer) < 10 for n in chosen):
                continue
            pairs.add(tuple(sorted((names[frame], names[peer]))))
            chosen.append(peer)
            if len(chosen) == 5:
                break
    return sorted(pairs)


def dynamics(model, names, times):
    """Measure real elapsed-time velocity changes, normalized for unknown scene scale."""
    if len(names) != len(times):
        return {}
    timestamps = dict(zip(names, times, strict=True))
    images = sorted((im for im in model.images.values() if im.has_pose), key=lambda im: im.name)
    if len(images) < 4:
        return {}
    dt = np.diff([timestamps[im.name] for im in images])
    if not np.isfinite(dt).all() or dt.min() <= 0:
        return {}
    velocity = np.diff([im.projection_center() for im in images], axis=0) / dt[:, None]
    speed = np.linalg.norm(velocity, axis=1)
    typical = np.percentile(speed, 70)
    if typical < 1e-10 or not np.isfinite(speed).all():
        return {}
    change = np.linalg.norm(np.diff(velocity, axis=0), axis=1) / typical
    return dict(
        peakSpeed=float(speed.max() / typical),
        peakVelocityChange=float(change.max()),
        p95VelocityChange=float(np.percentile(change, 95)),
        p10Landmarks=float(np.percentile([im.num_points3D for im in images], 10)),
    )


def needs_review(stats, movement):
    if not stats:
        return True
    return (
        stats["coverage"] < 0.97
        or stats["largestGap"] > 4
        or stats["peakRelativeMotion"] >= 6
        or movement.get("peakVelocityChange", 0) > 2.6
        or movement.get("p95VelocityChange", 0) > 0.8
        or (stats["minimumLandmarks"] < 75 and movement.get("p10Landmarks", 0) < 220)
    )


def checks(names, proposals, used, database):
    """Unseen time pairs around verified revisits, plus evenly spaced local checks."""
    position = {name: i for i, name in enumerate(names)}
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        ids = {name: key for key, name in db.execute("SELECT image_id,name FROM images")}
        distant = set()
        for a, b in proposals:
            first, second = sorted((ids[a], ids[b]))
            row = db.execute(
                "SELECT rows FROM two_view_geometries WHERE pair_id=?",
                (first * PAIR_BASE + second,),
            ).fetchone()
            if row and row[0] >= 25:
                i, j = position[a], position[b]
                if i + 1 < len(names) and j + 1 < len(names):
                    distant.add((names[i + 1], names[j + 1]))
        local = {
            (names[i], names[i + (4, 7, 11)[k % 3]])
            for k, i in enumerate(range(0, len(names) - 11, max(1, len(names) // 120)))
        }
    excluded = {tuple(sorted(p)) for p in used}
    distant = sorted(distant - excluded)
    return sorted(local - excluded) + distant[:: max(1, (len(distant) + 159) // 160)]


def observed_pairs(database, names, pairs):
    """Read only matches confirmed by geometry in the unused pairs."""
    position = {name: i for i, name in enumerate(names)}
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        ids = {name: key for key, name in db.execute("SELECT image_id,name FROM images")}

        def image_points(name, indices):
            cols, data = db.execute(
                "SELECT cols,data FROM keypoints WHERE image_id=?", (ids[name],)
            ).fetchone()
            return np.frombuffer(data, "<f4").reshape(-1, cols)[indices, :2].astype("f8")

        for a, b in pairs:
            first, second = sorted((ids[a], ids[b]))
            row = db.execute(
                "SELECT data FROM two_view_geometries WHERE pair_id=? AND rows>=25",
                (first * PAIR_BASE + second,),
            ).fetchone()
            if row is None:
                continue
            indices = np.frombuffer(row[0], "<u4").reshape(-1, 2)
            if ids[a] != first:
                indices = indices[:, ::-1]
            indices = indices[:: max(1, len(indices) // 256)]
            yield (
                a,
                b,
                image_points(a, indices[:, 0]),
                image_points(b, indices[:, 1]),
                position[b] - position[a] > LOCAL_LIMIT,
            )


def consistency(model, pairs):
    """Sampson distance in pixels and forward-ray agreement on unused pairs.

    Depth sign is unconstrained when the two rays are effectively parallel.
    A missing camera or zero baseline gives no positive evidence.
    """
    by_name = {im.name: im for im in model.images.values() if im.has_pose}
    scores = {"local": [], "revisits": []}

    def rays(im, xy):
        camera = model.cameras[im.camera_id]
        uv = camera.cam_from_img(xy)
        local = np.column_stack((uv, np.ones(len(uv))))
        return (
            im.projection_center(),
            local @ im.cam_from_world().rotation.matrix(),
            camera.mean_focal_length(),
        )

    for a, b, lhs, rhs, distant in pairs:
        bucket = scores["revisits" if distant else "local"]
        if a not in by_name or b not in by_name:
            bucket.append(0.0)
            continue
        c, l, f = rays(by_name[a], lhs)
        d, r, g = rays(by_name[b], rhs)
        if np.linalg.norm(c - d) < 1e-10:
            bucket.append(0.0)
            continue
        baseline = (d - c) / np.linalg.norm(d - c)
        left = np.cross(l, baseline) @ by_name[b].cam_from_world().rotation.matrix().T
        right = np.cross(r, baseline) @ by_name[a].cam_from_world().rotation.matrix().T
        scale = np.sqrt(np.sum((left[:, :2] / g) ** 2 + (right[:, :2] / f) ** 2, axis=1))
        cross = np.cross(l, r)
        error = np.abs(cross @ baseline) / np.maximum(scale, 1e-10)
        parallel = np.linalg.norm(np.cross(unit(l), unit(r)), axis=1) < 0.006
        forward = (np.sum(cross * np.cross(l, baseline), axis=1) < 0) & (
            np.sum(cross * np.cross(r, baseline), axis=1) < 0
        )
        bucket.append(float(np.mean((error < 2) & (scale > 1e-10) & (parallel | forward))))
    return {
        k: dict(pairs=len(v), agreement=float(np.mean(v)) if v else None) for k, v in scores.items()
    }


def prefer_revisit(current, trial):
    """Guard continuity and local precision even when a loop scores very well."""
    before, after = current["geometry"], trial["geometry"]
    if not trial["reliable"] or after["coverage"] < before["coverage"] - 0.01:
        return False
    if after["reprojectionPixels"] > min(1.1, before["reprojectionPixels"] + 0.13):
        return False
    if after["points"] < before["points"] * 0.8:
        return False
    old_motion, new_motion = current["motion"], trial["motion"]
    if not new_motion or not old_motion:
        return False
    change = new_motion["peakVelocityChange"]
    if change > max(2.2, 1.1 * old_motion["peakVelocityChange"]) or change > 4:
        return False
    if new_motion["p95VelocityChange"] > max(0.6, 1.15 * old_motion["p95VelocityChange"]):
        return False
    old, new = current["validation"], trial["validation"]
    if new["local"]["pairs"] < 8:
        return False
    local = new["local"]["agreement"]
    if local < max(0.60, old["local"]["agreement"] - 0.035):
        return False
    gain = 0
    if new["revisits"]["pairs"] >= 6:
        gain = new["revisits"]["agreement"] - old["revisits"]["agreement"]
        if gain < -0.02:
            return False
    # A smoother trajectory alone is insufficient. Also require independently
    # verified revisits, increased coverage, or more measured support.
    support = new_motion["p10Landmarks"] >= 1.15 * old_motion["p10Landmarks"]
    stable = change <= 0.7 * old_motion["peakVelocityChange"]
    return bool(
        gain >= 0.045 or (stable and support) or (after["coverage"] >= before["coverage"] + 0.02)
    )


def parallax_subset(left, right):
    """Bound rotationally explained inliers only with enough translational support.

    The norm of the difference of two unit rays is 2 sin(theta/2). Views
    with little translation need all their bearings. Preserve a sample of
    low-parallax bearings to constrain orientation even on a strong baseline.
    """
    if left.shape != right.shape or not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("Invalid corresponding camera bearings")
    far = np.flatnonzero(np.linalg.norm(left - right, axis=1) < 0.006)
    close = len(left) - len(far)
    limit = max(12, round(close * 0.30))
    if close < 22 or len(far) <= limit:
        return None
    keep = np.ones(len(left), dtype=bool)
    keep[far] = False
    keep[far[np.linspace(0, len(far) - 1, limit).astype(int)]] = True
    return keep


def balance_parallax(database, baseline):
    """Downweight near-infinite bearings only in a scratch camera graph.

    Use the preceding registration to express keypoints as unit rays in
    world axes. Never edit source photographs, training observations, the
    original correspondence database, or matches used to audit the result.
    """
    images = {im.name: im for im in baseline.images.values() if im.has_pose}
    with closing(sqlite3.connect(database)) as conn, conn:
        names = dict(conn.execute("SELECT image_id,name FROM images"))
        indices = {name: i for i, name in enumerate(sorted(names.values()))}
        bearings = {}
        for idx, cols, data in conn.execute(
            "SELECT image_id,cols,data FROM keypoints WHERE rows>0"
        ):
            if names[idx] not in images:
                continue
            frame = images[names[idx]]
            xy = np.frombuffer(data, "<f4").reshape(-1, cols)[:, :2]
            uv = baseline.cameras[frame.camera_id].cam_from_img(xy)
            bearings[idx] = unit(
                np.column_stack((uv, np.ones(len(uv)))) @ frame.cam_from_world().rotation.matrix()
            )
        updates = []
        dropped = 0
        # Only local calibrated/uncalibrated F/E pairs. Leave homographies
        # and distant revisit links alone.
        for key, data in conn.execute(
            "SELECT pair_id,data FROM two_view_geometries WHERE rows>=45 AND config IN (2,3)"
        ):
            a, b = divmod(key, PAIR_BASE)
            if a not in bearings or b not in bearings:
                continue
            if abs(indices[names[a]] - indices[names[b]]) > LOCAL_LIMIT:
                continue
            rows = np.frombuffer(data, "<u4").reshape(-1, 2)
            keep = parallax_subset(bearings[a][rows[:, 0]], bearings[b][rows[:, 1]])
            if keep is not None:
                kept = rows[keep]
                dropped += len(rows) - len(kept)
                updates.append((len(kept), kept.tobytes(), key))
        conn.executemany("UPDATE two_view_geometries SET rows=?,data=? WHERE pair_id=?", updates)
    return dict(pairs=len(updates), downweightedObservations=dropped)
