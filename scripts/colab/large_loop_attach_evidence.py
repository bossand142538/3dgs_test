"""Qualify a fixed late-to-early similarity for joining two otherwise disjoint maps."""

from collections import Counter

import numpy as np
from large_loop_fit import arrays, centers, errors

# Pixels refer to the 800-square calibrated images in large_loop_features.py.
SIDE = 800
CRITERIA = {
    "fit": {
        "tracks": 24,
        "corroborated_near": 14,
        "three_time_tracks": 5,
        "times": 4,
        "effective_times": 2.8,
        "camera_span": 0.12,
        "cells": 7,
        "min_footprint_tracks": 8,
    },
    "validation": {
        "tracks": 12,
        "corroborated_near": 8,
        "three_time_tracks": 3,
        "times": 3,
        "effective_times": 2.2,
        "camera_span": 0.08,
        "cells": 5,
        "min_footprint_tracks": 6,
    },
    "minimum_supported_headings_per_side": 2,
    "minimum_tracks_per_supported_heading": 3,
    "minimum_capture_times_per_supported_heading": 2,
    "minimum_local_parallax_degrees": 1.5,
    "max_near_range_in_window_spans": 4.5,
    "min_good_fraction": 0.77,
    "good_max_pixel": 5.0,
    "good_max_span_error": 0.04,
    "max_median_pixel": 2.8,
    "max_p90_pixel": 8.0,
    "max_median_span_error": 0.025,
    "max_p90_span_error": 0.075,
    "cell_size_in_window_spans": 0.09,
    "min_3d_p10_p90_axes_in_spans": [0.22, 0.1, 0.04],
    "min_thickness_ratio": 0.025,
    "min_image_width_fraction": 0.20,
    "min_image_height_fraction": 0.10,
    "min_image_hull_fraction": 0.035,
}


def summaries(values):
    return dict(zip(("median", "p90"), map(float, np.percentile(values, [50, 90]))))


def image_footprint(cameras, uv, minimum):
    """Measure observed ray coverage in a common calibrated orientation despite changing headings."""
    from scipy.spatial import ConvexHull, QhullError

    rays = np.linalg.solve(
        cameras[:, :, :3], np.column_stack((uv, np.ones(len(uv))))[..., None]
    )[..., 0]
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    best = {
        "score": 0.0,
        "tracks": 0,
        "width_fraction": 0.0,
        "height_fraction": 0.0,
        "hull_fraction": 0.0,
    }
    for projection in np.unique(cameras[:, :, :3], axis=0):
        image = rays @ projection.T
        positive = image[:, 2] > 1e-8
        q = image[positive, :2] / image[positive, 2:] / SIDE
        q = q[((q >= 0) & (q <= 1)).all(1)]
        if len(q) < minimum:
            continue
        lower, upper = np.percentile(q, [10, 90], axis=0)
        # Winsorization bounds the contribution from isolated rays at the image edges.
        try:
            area = float(ConvexHull(np.clip(q, lower, upper)).volume)
        except QhullError:
            continue
        width, height = upper - lower
        score = min(
            width / CRITERIA["min_image_width_fraction"],
            height / CRITERIA["min_image_height_fraction"],
            area / CRITERIA["min_image_hull_fraction"],
        )
        if score > best["score"]:
            best = {
                "score": float(score),
                "tracks": len(q),
                "width_fraction": float(width),
                "height_fraction": float(height),
                "hull_fraction": area,
            }
    return best


def spread(xyz, span):
    # Use robust per-axis widths on nearby landmarks and limit the influence of distant extremal points.
    relative = (xyz - np.median(xyz, axis=0)) / span
    rad = np.linalg.norm(relative, axis=1)
    weight = np.minimum(1.0, np.percentile(rad, 80) / np.maximum(rad, 1e-12))
    _, _, axes = np.linalg.svd(relative * weight[:, None], full_matrices=False)
    projected = relative @ axes.T
    widths = np.sort(
        np.diff(np.percentile(projected, [10, 90], axis=0), axis=0).ravel()
    )[::-1]
    cells = len(
        np.unique(np.floor(relative / CRITERIA["cell_size_in_window_spans"]), axis=0)
    )
    return widths, cells


def temporal_counts(ids):
    counts = Counter(ids)
    frequencies = np.array(list(counts.values()), dtype=float) / len(ids)
    return len(counts), float(1 / np.sum(frequencies**2))


def partition(rows, sim, spans, group):
    req = CRITERIA[group]
    reasons = []
    report = {"tracks": len(rows)}
    if not rows:
        return report, ["no observations"]
    data = arrays(rows)
    delta, ea, eb, front = errors(data, sim)
    position = np.linalg.norm(delta, axis=1)
    norm_a = position / spans[0]
    norm_b = (position / sim[0]) / spans[1]
    px_a = np.linalg.norm(ea, axis=1)
    px_b = np.linalg.norm(eb, axis=1)
    norm_max = np.maximum(norm_a, norm_b)
    px_max = np.maximum(px_a, px_b)
    if not np.isfinite(np.c_[norm_max, px_max]).all():
        return report, ["nonfinite metric"]
    good = (
        front
        & (px_max <= CRITERIA["good_max_pixel"])
        & (norm_max <= CRITERIA["good_max_span_error"])
    )
    times_a = [r["ta"] for r in rows]
    times_b = [r["tb"] for r in rows]

    def good_times(ts):
        return sorted({int(t) for t, k in zip(ts, good) if k})

    report.update(
        good_tracks=int(good.sum()),
        good_fraction=float(good.mean()),
        good_times_early=good_times(times_a),
        good_times_late=good_times(times_b),
        positive_depth_fraction=float(front.mean()),
        pixel={
            "early": summaries(px_a),
            "late": summaries(px_b),
            "worse_direction": summaries(px_max),
        },
        normalized_3d={
            "early": summaries(norm_a),
            "late": summaries(norm_b),
            "worse_direction": summaries(norm_max),
        },
        position_local_units={
            "early": summaries(position),
            "late": summaries(position / sim[0]),
        },
    )
    if len(rows) < req["tracks"]:
        reasons.append("insufficient distinct landmarks")
    if np.any(~front) or good.mean() < CRITERIA["min_good_fraction"]:
        reasons.append("insufficient positive-depth bidirectional consensus")
    for name, values, median_limit, p90_limit in (
        (
            "800px reprojection",
            px_max,
            CRITERIA["max_median_pixel"],
            CRITERIA["max_p90_pixel"],
        ),
        (
            "window-span-normalized 3D disagreement",
            norm_max,
            CRITERIA["max_median_span_error"],
            CRITERIA["max_p90_span_error"],
        ),
    ):
        median, p90 = np.percentile(values, [50, 90])
        if median > median_limit or p90 > p90_limit:
            reasons.append(f"median or 90th-percentile {name} out of tolerance")

    centers_by_side = {s: centers(data["p" + s]) for s in "ab"}
    near = good.copy()
    local = {}
    for side, span in zip("ab", spans):
        angle = np.asarray([r.get("para_" + side, 0) for r in rows], float)
        obs = np.asarray([r.get("obs_" + side, 0) for r in rows], float)
        close = np.linalg.norm(data[side] - centers_by_side[side], axis=1) / span
        local[side] = (angle, obs, close)
        near &= (
            np.isfinite(angle)
            & np.isfinite(obs)
            & (angle >= CRITERIA["minimum_local_parallax_degrees"])
            & (obs >= 2)
            & (close <= CRITERIA["max_near_range_in_window_spans"])
        )
    triple = near & (local["a"][1] >= 3) & (local["b"][1] >= 3)
    report["corroborated_near_tracks"] = int(near.sum())
    report["three_time_tracks_both_sides"] = int(triple.sum())
    if near.sum() < req["corroborated_near"] or triple.sum() < req["three_time_tracks"]:
        reasons.append(
            "insufficient near-field landmarks triangulated from separated physical camera times on both sides"
        )
    if near.sum() < 4:
        return report, reasons
    sides = {}
    for side, span, time_ids in zip("ab", spans, (times_a, times_b)):
        leg = "early" if side == "a" else "late"
        ids = [int(t) for t, k in zip(time_ids, near) if k]
        distinct, effective = temporal_counts(ids)
        width, cells = spread(data[side][near], span)
        footprint = image_footprint(
            data["p" + side][near],
            data["uv_" + side][near],
            req["min_footprint_tracks"],
        )
        baseline = float(
            np.linalg.norm(np.ptp(centers_by_side[side][near], axis=0)) / span
        )
        thickness = float(width[-1] / max(width[0], 1e-12))
        angle, obs, close = local[side]
        headings = {}
        for row, keep in zip(rows, near):
            heading = row.get("heading_" + side)
            if keep and heading:
                h = headings.setdefault(
                    str(heading), {"tracks": 0, "capture_ids": set()}
                )
                h["tracks"] += 1
                h["capture_ids"].add(int(row["t" + side]))
        for h in headings.values():
            h["capture_ids"] = sorted(h["capture_ids"])
        sides[leg] = {
            "headings": headings,
            "capture_ids": sorted(set(ids)),
            "time_count": distinct,
            "effective_times": effective,
            "camera_baseline_in_window_spans": baseline,
            "xyz_p10_p90_widths_in_spans": width.tolist(),
            "thickness_ratio": thickness,
            "occupied_cells": cells,
            "image_footprint": footprint,
            "parallax_degrees": summaries(angle[near]),
            "median_local_track_times": float(np.median(obs[near])),
            "camera_range_in_window_spans": summaries(close[near]),
        }
        if (
            distinct < req["times"]
            or effective < req["effective_times"]
            or baseline < req["camera_span"]
        ):
            reasons.append(
                f"{leg} near-field camera positions or capture times are too concentrated"
            )
        if (
            cells < req["cells"]
            or np.any(width < CRITERIA["min_3d_p10_p90_axes_in_spans"])
            or thickness < CRITERIA["min_thickness_ratio"]
        ):
            reasons.append(f"{leg} near-field landmark spread is too small or planar")
        if footprint["score"] < 1:
            reasons.append(
                f"{leg} near-field observed rays cover too little image area"
            )
    report["near_support"] = sides
    return report, reasons


def attach_evidence(fit_rows, test_rows, direct, sa, sb):
    """Evaluate the existing transform. No refitting or comparison of disconnected world frames."""
    reasons = []
    out = {
        "safe": False,
        "reasons": reasons,
        "criteria": CRITERIA,
        "position_units": "Each 3D discrepancy is expressed in that side's local units and divided by that side's sampled camera path span.",
        "pixels": "Worse direction uses the larger of early and late reprojection errors for each pair, at 800 px.",
    }
    if not direct:
        reasons.append("No directly verified late-to-early transform")
        return out
    scale = float(direct["scale"])
    r = np.asarray(direct["rotation"], dtype=float)
    t = np.asarray(direct["translation"], dtype=float)
    if (
        not np.isfinite([scale, sa, sb]).all()
        or min(scale, sa, sb) <= 1e-9
        or r.shape != (3, 3)
        or t.shape != (3,)
        or not np.isfinite(t).all()
        or not np.isfinite(r).all()
        or not np.allclose(r.T @ r, np.eye(3), atol=1e-6)
        or not np.isclose(np.linalg.det(r), 1.0, atol=1e-6)
    ):
        reasons.append("Invalid proper similarity or local capture spans")
        return out
    for key in ("ida", "idb", "ta", "tb"):
        fit_values = {row[key] for row in fit_rows}
        val_values = {row[key] for row in test_rows}
        if fit_values & val_values:
            reasons.append(f"Fit and validation reuse {key}")
        if key in ("ida", "idb") and (
            len(fit_values) != len(fit_rows) or len(val_values) != len(test_rows)
        ):
            reasons.append(f"Repeated landmark identities within a partition: {key}")
    if reasons:
        return out
    for group, rows in (("fit", fit_rows), ("validation", test_rows)):
        out[group], gaps = partition(rows, (scale, r, t), (sa, sb), group)
        reasons.extend([f"{group}: {g}" for g in gaps])
    out["combined_heading_support"] = {}
    for side in ("early", "late"):
        total = {}
        for group in ("fit", "validation"):
            headings = (
                out[group].get("near_support", {}).get(side, {}).get("headings", {})
            )
            for heading, h in headings.items():
                merged = total.setdefault(heading, {"tracks": 0, "capture_ids": set()})
                merged["tracks"] += h["tracks"]
                merged["capture_ids"].update(h["capture_ids"])
        for h in total.values():
            h["capture_ids"] = sorted(h["capture_ids"])
        qualified = [
            heading
            for heading, h in total.items()
            if h["tracks"] >= CRITERIA["minimum_tracks_per_supported_heading"]
            and len(h["capture_ids"])
            >= CRITERIA["minimum_capture_times_per_supported_heading"]
        ]
        out["combined_heading_support"][side] = {
            "headings": total,
            "qualified": sorted(qualified),
        }
        if len(qualified) < CRITERIA["minimum_supported_headings_per_side"]:
            reasons.append(
                f"{side} lacks two viewing directions substantiated by different physical timestamps"
            )
    out["safe"] = not reasons
    return out
