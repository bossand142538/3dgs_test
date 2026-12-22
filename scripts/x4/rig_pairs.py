"""Bound long 360 capture pairing without weakening short temporal links."""

from contextlib import closing
import json
import sqlite3

import numpy as np

FULL_GRID_UNTIL = 240
MAX_ANCHORS = 1200
LOCAL_RANGE = 34
STEPS = (1, 2, 3, 5, 8, 13, 21, 34, 55, 89)


def anchors(count):
    return [
        np.arange(0, count, max(step, (count + MAX_ANCHORS - 1) // MAX_ANCHORS)) for step in (5, 7)
    ]


def temporal_pairs(names):
    return {
        (sensor + "/" + name, sensor + "/" + names[i + gap])
        for i, name in enumerate(names)
        for gap in STEPS
        if i + gap < len(names)
        for sensor in ("a", "b")
    }


def nearby_grid(a, b):
    """Keep nearby opposing views for turns, plus a sparse long-range scaffold."""
    pairs = set()
    for i, t in enumerate(a):
        low, high = b.searchsorted([t - LOCAL_RANGE, t + LOCAL_RANGE + 1])
        for j in range(low, high):
            if abs(t - b[j]) > 5:
                pairs.add((i, j))
        for j in np.linspace(0, len(b) - 1, min(len(b), 5), dtype=int):
            if abs(t - b[j]) > 5:
                pairs.add((i, int(j)))
    return pairs


def storage_pairs(names):
    a, b = anchors(len(names))
    if len(names) <= FULL_GRID_UNTIL:
        grid = {(i, j) for i, u in enumerate(a) for j, v in enumerate(b) if abs(u - v) > 5}
    else:
        grid = nearby_grid(a, b)
    return temporal_pairs(names) | rig_names(names, a, b, grid)


def rig_names(names, a, b, pairs):
    return {("a/" + names[a[i]], "b/" + names[b[j]]) for i, j in pairs}


def write_pairs(path, pairs):
    path.write_text("".join(f"{a} {b}\n" for a, b in sorted(pairs)))


def representations(database, names, words=96, limit=2200):
    """Intra-normalized VLAD plus word counts using the current rig's masked SIFT."""
    from loop_closure import unit, vocabulary
    from masked_features import ordered_observations

    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as c:

        def read(i):
            name = names[i]
            row = c.execute(
                "SELECT keypoints.cols,keypoints.data,descriptors.cols,descriptors.data FROM images "
                "JOIN keypoints USING(image_id) JOIN descriptors USING(image_id) WHERE name=?",
                (name,),
            ).fetchone()
            if row is None or row[0] not in (4, 6) or row[2] != 128:
                raise ValueError("Missing paired masked SIFT")
            points = np.frombuffer(row[1] or b"", "<f4").reshape(-1, row[0])
            descriptors = np.frombuffer(row[3] or b"", "u1").reshape(-1, 128)
            if len(points) != len(descriptors):
                raise ValueError("Misaligned rig descriptors")
            _, descriptors = ordered_observations(points, descriptors)
            if len(descriptors) > limit:
                rng = np.random.default_rng(3327 + i)
                descriptors = descriptors[rng.choice(len(descriptors), limit, replace=False)]
            return unit(descriptors.astype("f4"))

        sample_indices = np.linspace(0, len(names) - 1, min(144, len(names)), dtype=int)
        # Hold just the vocabulary sample, then encode in small blocks.
        pool = [read(i)[::14] for i in sample_indices]
        centers = vocabulary(pool, np.random.default_rng(3327), words=words)
        if centers is None:
            raise ValueError("Too few masked points for a vocabulary")
        residuals = np.zeros((len(names), words, 128), dtype="f4")
        counts = np.zeros((len(names), words), dtype="f4")
        for i in range(len(names)):
            x = read(i)
            if not len(x):
                continue
            assignment = np.argmax(x @ centers.T, axis=1)
            order = np.argsort(assignment)
            ids, start, n = np.unique(assignment[order], return_index=True, return_counts=True)
            residuals[i, ids] = np.add.reduceat(x[order], start, axis=0) - centers[ids] * n[:, None]
            counts[i, ids] = n

    def center(x):
        valid = np.any(x != 0, axis=1)
        if np.any(valid):
            x[valid] = unit(x[valid] - x[valid].mean(axis=0))
        return x

    vlad = center(unit(residuals).reshape(len(names), -1))
    hist = center(unit(np.sqrt(counts)))
    return vlad, hist


def rank_pairs(vlad, hist, a, b, top=12):
    k = len(a)
    similarity = vlad[:k] @ vlad[k:].T + 0.08 * (hist[:k] @ hist[k:].T)
    available = np.abs(a[:, None] - b[None, :]) > 5
    similarity[~available] = -np.inf
    keep = np.zeros_like(available)
    for scores, chosen in ((similarity, keep), (similarity.T, keep.T)):
        np.put_along_axis(chosen, np.argsort(-scores, axis=1, kind="stable")[:, :top], True, axis=1)
    return set(zip(*np.nonzero(available & keep), strict=True))


def selected_cross(database, names, top=12):
    a, b = anchors(len(names))
    labels = ["a/" + names[i] for i in a] + ["b/" + names[i] for i in b]
    vlad, hist = representations(database, labels)
    rows = rank_pairs(vlad, hist, a, b, top=top) | nearby_grid(a, b)
    return rig_names(names, a, b, rows)


def optimize(sfm):
    names = sorted(p.name for p in (sfm / "images/a").glob("*.jpg"))
    if len(names) <= FULL_GRID_UNTIL:
        return
    pairs = temporal_pairs(names)
    try:
        cross = selected_cross(sfm / "features.db", names)
    except (ValueError, sqlite3.Error) as exc:
        # The bounded file from set_rig remains valid without retrieval.
        print(f"Using regular rig pairs after {exc}", flush=True)
        return
    output = sfm / "scored-pairs.tmp"
    write_pairs(output, pairs | cross)
    output.replace(sfm / "pairs.txt")
    (sfm / "pair-selection.json").write_text(
        json.dumps(dict(captures=len(names), temporal=len(pairs), cross=len(cross)), indent=2)
        + "\n"
    )
