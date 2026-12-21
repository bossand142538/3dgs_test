"""Refine a connected X4 Sim(3) graph against independently supplied fit landmarks."""

import numpy as np
from large_prepare_align import align
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.distance import pdist
from scipy.spatial.transform import Rotation


def similarity(record):
    return (
        float(record["scale"]),
        np.asarray(record["rotation"], float),
        np.asarray(record["translation"], float),
    )


def encode(sim):
    scale, rotation, translation = sim
    return {
        "scale": float(scale),
        "rotation": rotation.tolist(),
        "translation": translation.tolist(),
    }


def apply(sim, xyz):
    scale, rotation, translation = sim
    return scale * (xyz @ rotation.T) + translation


def pair_span(xyz):
    # The temporal overlap usually contains tens of frames; bound the pairwise calculation.
    take = np.linspace(0, len(xyz) - 1, min(len(xyz), 64)).round().astype(int)
    return float(np.percentile(pdist(xyz[take]), 85))


def stats(values):
    return {
        k: float(np.percentile(values, q))
        for k, q in (("median", 50), ("p90", 90), ("max", 100))
    }


def temporal_edge(i, j, pose_a, pose_b, initial):
    keys = sorted(pose_a.keys() & pose_b.keys(), key=int)
    estimate = align(pose_a, pose_b)
    if estimate is None:
        return None
    measurement, _ = estimate
    rel_scale, rel_rot, _ = similarity(measurement)
    a, b = (np.asarray([poses[k] for k in keys], float) for poses in (pose_a, pose_b))
    ca, cb = a[:, :, 3], b[:, :, 3]
    ra, rb = a[:, :, :3], b[:, :, :3]
    span_b = pair_span(cb)
    if span_b <= 1e-9:
        return None
    dist = np.linalg.norm(apply(similarity(measurement), ca) - cb, axis=1)
    relative_r = rb @ np.swapaxes(ra, 1, 2)
    angle = Rotation.from_matrix(relative_r @ rel_rot.T).magnitude()
    good = np.flatnonzero((dist < 0.09 * span_b) & (angle < np.deg2rad(5)))
    if len(good) < 6:
        return None
    use = good[np.linspace(0, len(good) - 1, min(12, len(good))).round().astype(int)]
    # The fixed normalization makes before/after residuals comparable even when scale changes.
    span_world = initial[j][0] * pair_span(cb[good])
    return {
        "i": i,
        "j": j,
        "ca": ca,
        "cb": cb,
        "ra": ra,
        "rb": rb,
        "use": use,
        "good": good,
        "span": span_world,
        "rel_scale": rel_scale,
        "rel_rot": rel_rot,
    }


def temporal_stats(edge, sims, indices):
    a, b = sims[edge["i"]], sims[edge["j"]]
    residual = apply(a, edge["ca"][indices]) - apply(b, edge["cb"][indices])
    distance = np.linalg.norm(residual, axis=1)
    orient_a = a[1] @ edge["ra"][indices]
    orient_b = b[1] @ edge["rb"][indices]
    degrees = np.rad2deg(
        Rotation.from_matrix(orient_a @ np.swapaxes(orient_b, 1, 2)).magnitude()
    )
    return {
        "position_world": stats(distance),
        "position_over_span": stats(distance / edge["span"]),
        "angle_deg": stats(degrees),
    }


def spread_indices(xyz, count):
    """Give distinct spatial neighborhoods influence when one facade supplies many tracks."""
    if len(xyz) <= count:
        return np.arange(len(xyz))
    result = []
    current = int(np.argmax(np.sum((xyz - np.median(xyz, axis=0)) ** 2, axis=1)))
    nearest = np.full(len(xyz), np.inf)
    for _ in range(count):
        result.append(current)
        nearest = np.minimum(nearest, np.sum((xyz - xyz[current]) ** 2, axis=1))
        nearest[result] = -1
        current = int(np.argmax(nearest))
    return np.asarray(result)


def refine_graph(blocks, poses_by_id, links, early_id, late_id, early_xyz, late_xyz):
    """Return a candidate and temporal safety metrics; the caller checks held-out tracks.

    Positions supplied in early_xyz and late_xyz are already geometrically verified,
    corresponding *fitting* landmarks in the two local coordinate systems. This
    function intentionally has no access to the verification observations.
    """
    blocks = sorted(blocks, key=lambda b: (b["window_index"], str(b["id"])))
    ids = [b["id"] for b in blocks]
    original = {b["id"]: b["world_from_block"] for b in blocks}
    report = {
        "safe": False,
        "reasons": [],
        "anchor": ids[0] if ids else None,
        "overlap_edges": [],
        "early_id": early_id,
        "late_id": late_id,
    }
    if len(ids) < 2 or early_id == late_id or not {early_id, late_id}.issubset(ids):
        report["reasons"].append(
            "The loop endpoints must be distinct blocks in the component."
        )
        return original, report
    if len(set(ids)) != len(ids) or len({b["component"] for b in blocks}) != 1:
        report["reasons"].append(
            "The graph must contain unique IDs from a single component."
        )
        return original, report
    first, last = ids.index(early_id), ids.index(late_id)
    node = {k: i for i, k in enumerate(ids)}
    base = [similarity(original[k]) for k in ids]
    if any(
        not np.isfinite(s)
        or s <= 0
        or not np.isfinite(r).all()
        or not np.isfinite(t).all()
        for s, r, t in base
    ):
        raise ValueError("Invalid initial block transform")
    early, late = (np.asarray(points, float) for points in (early_xyz, late_xyz))
    if (
        early.ndim != 2
        or early.shape != late.shape
        or early.shape[1] != 3
        or len(early) < 6
        or not np.isfinite(early).all()
        or not np.isfinite(late).all()
        or np.linalg.matrix_rank(early - early.mean(0)) < 2
        or np.linalg.matrix_rank(late - late.mean(0)) < 2
    ):
        report["reasons"].append(
            "Insufficient finite, noncollinear loop fit landmarks."
        )
        return original, report
    if any(k not in poses_by_id or len(poses_by_id[k]) < 6 for k in ids):
        report["reasons"].append("A block lacks its registered overlap camera poses.")
        return original, report
    pivots = [
        np.median(
            apply(base[i], np.asarray(list(poses_by_id[k].values()))[:, :, 3]), axis=0
        )
        for i, k in enumerate(ids)
    ]
    edges = []
    for item in links:
        a, b = item["from"], item["to"]
        if a not in node or b not in node:
            continue
        edge = temporal_edge(node[a], node[b], poses_by_id[a], poses_by_id[b], base)
        if edge is None or edge["span"] <= 1e-9:
            report["reasons"].append(
                f"Unable to reproduce the verified temporal overlap {a} / {b}."
            )
            return original, report
        edges.append(edge)
    connected = {0}
    for _ in ids:
        for edge in edges:
            pair = {edge["i"], edge["j"]}
            if connected & pair:
                connected.update(pair)
    if len(connected) != len(ids):
        report["reasons"].append(
            "Temporal edges do not connect the entire component to its anchor."
        )
        return original, report
    unit = float(np.median([e["span"] for e in edges]))
    subset = spread_indices(early, 64)
    fit_a, fit_b = early[subset], late[subset]

    def transforms(x):
        values = [base[0]]
        for i, delta in enumerate(x.reshape(-1, 7), start=1):
            factor = np.exp(delta[6])
            rot = Rotation.from_rotvec(delta[3:6]).as_matrix()
            s, r, t = base[i]
            # Rotate and scale around the local trajectory center, not the scene origin.
            values.append(
                (
                    factor * s,
                    rot @ r,
                    pivots[i] + unit * delta[:3] + factor * rot @ (t - pivots[i]),
                )
            )
        return values

    def residuals(x):
        sims = transforms(x)
        residual = []
        for edge in edges:
            a, b = sims[edge["i"]], sims[edge["j"]]
            use = edge["use"]
            difference = apply(a, edge["ca"][use]) - apply(b, edge["cb"][use])
            residual.append(
                difference.ravel() / (0.020 * edge["span"] * np.sqrt(len(use)))
            )
            residual.append(
                Rotation.from_matrix(b[1].T @ a[1] @ edge["rel_rot"].T).as_rotvec()
                / np.deg2rad(0.8)
            )
            residual.append(
                np.asarray([np.log(a[0] / b[0] / edge["rel_scale"]) / 0.045])
            )
        difference = apply(sims[first], fit_a) - apply(sims[last], fit_b)
        residual.append(difference.ravel() / (0.004 * unit * np.sqrt(len(subset))))
        # A weak absolute prior stops distant branches from jointly acquiring arbitrary scales.
        residual.append(x.reshape(-1, 7)[:, 6] / 0.30)
        return np.concatenate(residual)

    x0 = np.zeros(7 * (len(ids) - 1))
    pattern = lil_matrix((len(residuals(x0)), len(x0)), dtype=np.int8)
    cursor = 0
    dependencies = [(3 * len(e["use"]) + 4, (e["i"], e["j"])) for e in edges]
    dependencies.append((3 * len(subset), (first, last)))
    for length, nodes in dependencies:
        for i in nodes:
            if i:
                pattern[cursor : cursor + length, 7 * (i - 1) : 7 * i] = 1
        cursor += length
    for i in range(len(ids) - 1):
        pattern[cursor + i, 7 * i + 6] = 1
    lower, upper = np.full_like(x0, -np.inf), np.full_like(x0, np.inf)
    lower[6::7], upper[6::7] = -np.log(1.6), np.log(1.6)
    solution = least_squares(
        residuals,
        x0,
        jac_sparsity=pattern.tocsr(),
        bounds=(lower, upper),
        loss="soft_l1",
        f_scale=1.0,
        x_scale="jac",
        max_nfev=180,
        ftol=1e-6,
        xtol=1e-7,
        gtol=1e-7,
        tr_options={"atol": 1e-9, "btol": 1e-9, "maxiter": 500},
    )
    if not solution.success or not np.isfinite(solution.x).all():
        report["reasons"].append(f"Graph solver did not converge: {solution.message}")
    updated = transforms(solution.x)
    delta_scales = np.asarray([n[0] / o[0] for o, n in zip(base, updated)])
    report.update(
        fit_landmarks=len(early),
        optimization_landmarks=len(subset),
        span_world=unit,
        solver_evaluations=int(solution.nfev),
        solver_message=str(solution.message),
        scale_factor_by_block={k: float(s) for k, s in zip(ids, delta_scales)},
        max_absolute_scale_factor=float(np.exp(np.max(np.abs(np.log(delta_scales))))),
        guards={
            "max_absolute_scale_factor": 1.25,
            "max_adjacent_relative_scale_factor": 1.08,
            "max_overlap_median_position_increase_over_span": 0.035,
            "max_overlap_p90_position_increase_over_span": 0.05,
            "max_overlap_median_angular_increase_deg": 1.0,
            "max_overlap_p90_angular_increase_deg": 1.5,
        },
    )
    if report["max_absolute_scale_factor"] > 1.25:
        report["reasons"].append(
            "A block requires more than a 1.25x absolute scale correction."
        )
    max_relative = 1.0
    for edge in edges:
        i, j = edge["i"], edge["j"]
        ratio = float(np.exp(abs(np.log(delta_scales[i] / delta_scales[j]))))
        max_relative = max(max_relative, ratio)
        raw = slice(None)
        before = temporal_stats(edge, base, raw)
        after = temporal_stats(edge, updated, raw)
        report["overlap_edges"].append(
            {
                "from": ids[i],
                "to": ids[j],
                "shared": len(edge["ca"]),
                "fit_inliers": len(edge["good"]),
                "span_world": edge["span"],
                "relative_scale_factor": ratio,
                "before": before,
                "after": after,
            }
        )
        old, new = before["position_over_span"], after["position_over_span"]
        if (
            new["median"] > old["median"] + 0.035
            or new["p90"] > old["p90"] + 0.05
            or new["median"] > max(0.10, old["median"] + 0.005)
        ):
            report["reasons"].append(
                f"Overlap {ids[i]} / {ids[j]} exceeds the positional degradation limit."
            )
        old, new = before["angle_deg"], after["angle_deg"]
        if new["median"] > old["median"] + 1.0 or new["p90"] > old["p90"] + 1.5:
            report["reasons"].append(
                f"Overlap {ids[i]} / {ids[j]} exceeds the angular degradation limit."
            )
    report["max_adjacent_relative_scale_factor"] = max_relative
    if max_relative > 1.08:
        report["reasons"].append(
            "Neighboring blocks require more than a 1.08x relative scale correction."
        )
    fit_stats = {
        name: stats(
            np.linalg.norm(
                apply(values[first], early) - apply(values[last], late), axis=1
            )
        )
        for name, values in (("before", base), ("after", updated))
    }
    report["fit_landmark_residual_world"] = fit_stats
    if (
        fit_stats["after"]["median"]
        > fit_stats["before"]["median"] * 1.02 + 0.001 * unit
    ):
        report["reasons"].append("The fitting landmark median residual became worse.")
    report["safe"] = not report["reasons"]
    result = {k: encode(s) for k, s in zip(ids, updated)}
    result[ids[0]] = original[ids[0]]
    return result, report
