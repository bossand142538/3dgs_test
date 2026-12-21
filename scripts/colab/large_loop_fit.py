"""Robustly register a 3D revisit and qualify it with disjoint observations."""

import hashlib
import math
from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def arrays(rows):
    return {
        key: np.asarray([r[key] for r in rows], np.float64)
        for key in ("a", "b", "pa", "pb", "uv_a", "uv_b")
    }


def project(xyz, cameras):
    uvz = np.einsum("nij,nj->ni", cameras[:, :, :3], xyz) + cameras[:, :, 3]
    valid = np.isfinite(uvz).all(1) & (uvz[:, 2] > 1e-9)
    uv = uvz[:, :2] / np.where(valid, uvz[:, 2], 1)[:, None]
    return uv, valid


def centers(cameras):
    return np.linalg.solve(cameras[:, :, :3], -cameras[:, :, 3, None])[:, :, 0]


def errors(data, sim):
    scale, rotation, translation = sim
    a_pred = scale * (data["b"] @ rotation.T) + translation
    b_pred = ((data["a"] - translation) @ rotation) / scale
    uv_a, front_a = project(a_pred, data["pa"])
    uv_b, front_b = project(b_pred, data["pb"])
    ea, eb = uv_a - data["uv_a"], uv_b - data["uv_b"]
    # An invalid/behind-camera reprojection is a failed measurement in every summary.
    ea[~front_a] = 1e6
    eb[~front_b] = 1e6
    return a_pred - data["a"], ea, eb, front_a & front_b


def pack(sim):
    s, r, t = sim
    return {"scale": float(s), "rotation": r.tolist(), "translation": t.tolist()}


def score_loop(rows, transform_dict):
    """Score all passed observations; pixel error is the worse of the two directions."""
    if not rows:
        return {
            "count": 0,
            "median_pixel": None,
            "median_position": None,
            "p90_pixel": None,
            "p90_position": None,
            "valid_front_fraction": None,
        }
    sim = (
        transform_dict["scale"],
        np.asarray(transform_dict["rotation"]),
        np.asarray(transform_dict["translation"]),
    )
    delta, ea, eb, valid = errors(arrays(rows), sim)
    distance = np.linalg.norm(delta, axis=1)
    pixel = np.maximum(np.linalg.norm(ea, axis=1), np.linalg.norm(eb, axis=1))
    return {
        "count": len(rows),
        "valid_front_fraction": float(valid.mean()),
        "median_pixel": float(np.median(pixel)),
        "p90_pixel": float(np.percentile(pixel, 90)),
        "median_position": float(np.median(distance)),
        "p90_position": float(np.percentile(distance, 90)),
        "within_5px_fraction": float(np.mean(pixel <= 5)),
    }


def native_filter(rows, spans):
    data = arrays(rows)
    finite = np.logical_and.reduce(
        [np.isfinite(v).reshape(len(rows), -1).all(1) for v in data.values()]
    )
    for key in ("pa", "pb"):
        with np.errstate(invalid="ignore", over="ignore"):
            finite &= np.abs(np.linalg.det(data[key][:, :, :3])) > 1e-12
    rows = [r for r, valid in zip(rows, finite) if valid]
    if not rows:
        return []
    data = take(data, finite)
    keep = np.ones(len(rows), bool)
    own_px = np.zeros(len(rows))
    for side, span in zip("ab", spans):
        xyz, cam, uv = data[side], data["p" + side], data["uv_" + side]
        pred, front = project(xyz, cam)
        error = np.linalg.norm(pred - uv, axis=1)
        distance = np.linalg.norm(xyz - centers(cam), axis=1)
        own_px = np.maximum(own_px, error)
        keep &= front & (error <= 5) & (distance < 20 * span)
    return [(r, float(e)) for r, e, valid in zip(rows, own_px, keep) if valid]


def unique_rows(observations):
    """Select one representative per one-to-one landmark match, without cross-model errors."""
    by_pair = defaultdict(list)
    for r, native_error in observations:
        by_pair[(r["ida"], r["idb"])].append((r, native_error))
    order = sorted(
        by_pair,
        key=lambda pair: (
            -len({(r["ta"], r["tb"]) for r, _ in by_pair[pair]}),
            min(err for _, err in by_pair[pair]),
            repr(pair),
        ),
    )
    used_a, used_b, counts_a, counts_b = set(), set(), Counter(), Counter()
    result = []
    for a, b in order:
        if a in used_a or b in used_b:
            continue
        row, _ = min(
            by_pair[(a, b)],
            key=lambda it: (counts_a[it[0]["ta"]] + counts_b[it[0]["tb"]], it[1]),
        )
        used_a.add(a)
        used_b.add(b)
        counts_a[row["ta"]] += 1
        counts_b[row["tb"]] += 1
        result.append(row)
    return result


def fit_similarity(a, b):
    aa, bb = a - a.mean(0), b - b.mean(0)
    cov = aa.T @ bb
    u, singular, vt = np.linalg.svd(cov)
    if singular[0] <= 0 or singular[1] <= singular[0] * 0.0005:
        return None
    sign = np.ones(3)
    sign[-1] = np.linalg.det(u @ vt)
    r = (u * sign) @ vt
    s = float((singular @ sign) / (bb**2).sum())
    if not np.isfinite(s) or s <= 0:
        return None
    return s, r, a.mean(0) - s * (r @ b.mean(0))


def take(data, ix):
    return {k: v[ix] for k, v in data.items()}


def cutoff(spans, scale):
    # Both camera spans are measured over the sampled short revisit windows.
    return 0.042 * math.sqrt(spans[0] * scale * spans[1])


def inliers(data, sim, spans):
    s, r, t = sim
    dist = np.linalg.norm(s * (data["b"] @ r.T) + t - data["a"], axis=1)
    gate = cutoff(spans, s)
    ix = np.flatnonzero(dist <= gate)
    if not len(ix):
        return ix, float("inf")
    _, ea, eb, valid = errors(take(data, ix), sim)
    pixels = np.maximum(np.linalg.norm(ea, axis=1), np.linalg.norm(eb, axis=1))
    keep = valid & (pixels <= 7)
    ix = ix[keep]
    return ix, float(np.median(dist[ix] / gate + pixels[keep] / 7)) if len(
        ix
    ) else float("inf")


def robust_sim(data, spans):
    n = len(data["a"])
    best_ix = np.empty(0, dtype=int)
    best_cost = float("inf")
    best_sim = None
    for seed in (71, 857, 3169):
        rng = np.random.default_rng(seed)
        budget = 750
        for i in range(750):
            if i >= budget:
                break
            ix = rng.choice(n, size=3, replace=False)
            sim = fit_similarity(data["a"][ix], data["b"][ix])
            if sim is None or not 0.025 < sim[0] * spans[1] / spans[0] < 40:
                continue
            cand, cost = inliers(data, sim, spans)
            if (len(cand), -cost) > (len(best_ix), -best_cost):
                best_ix, best_sim, best_cost = cand, sim, cost
            frac = min(0.999, len(best_ix) / n)
            if frac > 0.15:
                budget = min(
                    budget, max(60, math.ceil(math.log(0.005) / math.log1p(-(frac**3))))
                )
    if len(best_ix) < 8:
        return best_sim, best_ix
    # Refine against both raw camera measurements as well as triangulated positions.
    d = take(data, best_ix)
    guess = fit_similarity(d["a"], d["b"])
    if guess is None:
        return best_sim, best_ix
    s0, r0, t0 = guess
    pivot_b = np.median(d["b"], axis=0)
    pivot_a = s0 * (r0 @ pivot_b) + t0
    step = cutoff(spans, s0)

    def decode(x):
        r = Rotation.from_rotvec(x[1:4]).as_matrix() @ r0
        s = math.exp(x[0]) * s0
        t = pivot_a + x[4:] * step - s * (r @ pivot_b)
        return s, r, t

    def residuals(x):
        delta, ea, eb, _ = errors(d, decode(x))
        return np.concatenate(
            [(delta / (0.45 * step)).ravel(), (ea / 2).ravel(), (eb / 2).ravel()]
        )

    sol = least_squares(
        residuals,
        np.zeros(7),
        loss="soft_l1",
        f_scale=1.0,
        bounds=([-0.35] + [-np.inf] * 6, [0.35] + [np.inf] * 6),
        max_nfev=60,
    )
    refined = decode(sol.x)
    final, _ = inliers(data, refined, spans)
    if len(final) >= max(8, int(0.93 * len(best_ix))):
        return refined, final
    return best_sim, best_ix


def support(rows, spans):
    result = {}
    data = arrays(rows)
    for side, span in zip("ab", spans):
        p = data[side]
        c = centers(data["p" + side])
        dist = np.linalg.norm(p - c, axis=1)
        close = p[dist < 8 * span]
        eig = (
            np.linalg.svd(close - np.median(close, axis=0), compute_uv=False)
            if len(close) >= 4
            else np.zeros(3)
        )
        result[side] = {
            "distinct_times": len({r["t" + side] for r in rows}),
            "near_landmarks": len(close),
            "camera_span_fraction": float(np.linalg.norm(np.ptp(c, axis=0)) / span),
            "second_axis_ratio": float(eig[1] / max(eig[0], 1e-12)),
            "third_axis_ratio": float(eig[2] / max(eig[0], 1e-12)),
        }
    return result


def reserved_cell(x, origin, span):
    key = np.floor((np.asarray(x) - origin) / (0.08 * span)).astype("<i8").tobytes()
    return (
        int.from_bytes(hashlib.blake2s(key, digest_size=2).digest(), "little") % 3 == 0
    )


def separation(points, span):
    points = np.asarray(points)
    distances = cKDTree(points).query(points, k=2)[0][:, 1]
    return float(np.clip(0.18 * np.median(distances), 0.006 * span, 0.025 * span))


def fit_loop(records, path_span_early, path_span_late):
    """Return fit inliers, all disjoint test rows, a qualified late-to-early Sim(3), and diagnostics."""
    spans = (float(path_span_early), float(path_span_late))
    info = {"observations": len(records), "path_spans": list(spans)}
    fit, test = [], []

    def reject(reason):
        info["reason"] = reason
        return fit, test, None, info

    if not records or not np.isfinite(spans).all() or min(spans) <= 1e-8:
        return reject("No usable observations or translation in a revisit window")
    native = native_filter(records, spans)
    training = [(r, e) for r, e in native if r["train"]]
    if not training:
        return reject(
            "No plausible fitting observations in front of both source cameras"
        )
    # Reserve local spatial cells independently of descriptors, cross-model error and test observations.
    origin = np.median(centers(arrays([r for r, _ in training])["pa"]), axis=0)
    selected = [
        (r, e) for r, e in training if not reserved_cell(r["a"], origin, spans[0])
    ]
    train_rows = unique_rows(selected)
    info.update(
        native_qualified=len(native),
        unique_fit_candidates=len(train_rows),
        spatial_holdout="One third of 0.08 early-window-span cells reserved before fitting",
    )
    if len(train_rows) < 14:
        return reject("Fewer than 14 distinct eligible fitting landmarks")
    d = arrays(train_rows)
    sim, idx = robust_sim(d, spans)
    fit = [train_rows[i] for i in idx]
    info["ransac_fit_inliers"] = len(fit)
    if sim is None or len(fit) < max(14, math.ceil(0.16 * len(train_rows))):
        return reject(
            "Insufficient consistent 3D and bidirectional image matches in fitting times"
        )
    train_times = [{r[k] for r, _ in training} for k in ("ta", "tb")]
    used_ids = [{r[k] for r in train_rows} for k in ("ida", "idb")]
    tree_points = [np.asarray([r[k] for r in fit]) for k in ("a", "b")]
    radii = [separation(p, span) for p, span in zip(tree_points, spans)]
    validation = [
        (r, e)
        for r, e in native
        if not r["train"]
        and r["ta"] not in train_times[0]
        and r["tb"] not in train_times[1]
        and r["ida"] not in used_ids[0]
        and r["idb"] not in used_ids[1]
    ]
    if validation:
        keep = np.ones(len(validation), bool)
        for side, pts, radius in zip("ab", tree_points, radii):
            coords = np.array([r[side] for r, e in validation])
            keep &= cKDTree(pts).query(coords)[0] > radius
        validation = [item for item, kept in zip(validation, keep) if kept]
    test = unique_rows(validation)
    transform = pack(sim)
    info.update(
        candidate=transform,
        fit=score_loop(fit, transform),
        fit_support=support(fit, spans),
        disjoint_test_candidates=len(test),
        disjoint_radii=radii,
    )
    for item in info["fit_support"].values():
        if item["distinct_times"] < 3 or item["camera_span_fraction"] < 0.08:
            return reject(
                "Not enough physical camera translation or distinct fitting times"
            )
        if (
            item["near_landmarks"] < 8
            or item["second_axis_ratio"] < 0.07
            or item["third_axis_ratio"] < 0.015
        ):
            return reject("Nearby fitting geometry is too distant, linear or planar")
    if len(test) < 7:
        return reject(
            "Fewer than seven independent, spatially separated validation landmarks"
        )
    ix, _ = inliers(arrays(test), sim, spans)
    verified = [test[i] for i in ix]
    info.update(
        validation=score_loop(test, transform), validation_joint_inliers=len(ix)
    )
    if len(ix) < max(7, math.ceil(0.6 * len(test))):
        return reject(
            "A majority of independent validation observations did not confirm both projections and 3D positions"
        )
    info["validation_support"] = support(verified, spans)
    if any(
        v["distinct_times"] < 2
        or v["camera_span_fraction"] < 0.04
        or v["near_landmarks"] < 3
        for v in info["validation_support"].values()
    ):
        return reject(
            "Insufficient independent near-field observations across different camera positions"
        )
    if info["validation"]["median_pixel"] > 4.5 or info["validation"][
        "median_position"
    ] > 0.85 * cutoff(spans, sim[0]):
        return reject(
            "Median bidirectional reprojection or 3D validation error exceeds tolerance"
        )
    info["reason"] = (
        "Independent timestamps and landmarks confirm the fitted similarity"
    )
    return fit, test, transform, info
