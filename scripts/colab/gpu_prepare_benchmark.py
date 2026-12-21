"""Compare two raw X4 preparation-window JSON records on identical native captures."""

import argparse
import json
from pathlib import Path

import numpy as np
from large_prepare_align import align
from scipy.spatial.distance import pdist
from scipy.spatial.transform import Rotation


def finite(value):
    return None if value is None or not np.isfinite(value) else float(value)


def stats(values):
    return {
        k: float(np.percentile(values, q))
        for k, q in (("median", 50), ("p95", 95), ("max", 100))
    }


def split_window(w):
    first, last = w["core_range"]
    lo, hi = w["window_range"]
    if not lo <= first <= last <= hi:
        raise ValueError("Invalid capture bounds")
    sampled = set(map(int, w["sampled_core_indices"]))
    if not sampled.issubset(range(first, last + 1)):
        raise ValueError("Sampled core contains an index outside this window")
    declared = {int(k): int(v) for k, v in w.get("sampled_source_frames", {}).items()}
    native = dict(declared)
    owned = set()
    parts = []
    for b in w["blocks"]:
        core = set(map(int, b["core_indices"]))
        if not core.issubset(sampled) or core & owned:
            raise ValueError(f"Invalid or duplicate owned core indices in {b['id']}")
        owned.update(core)
        poses = {int(k): np.asarray(m, dtype=float) for k, m in b["poses"].items()}
        for n, pose in poses.items():
            if not lo <= n <= hi or pose.shape != (3, 4) or not np.isfinite(pose).all():
                raise ValueError(f"Invalid camera pose in {b['id']}/{n}")
        if set(map(int, b["capture_indices"])) != set(poses) or not core.issubset(
            poses
        ):
            raise ValueError(
                f"Registered capture and pose table mismatch for {b['id']}"
            )
        frames = {int(k): int(v) for k, v in b["source_frames"].items()}
        if not frames.keys() <= poses.keys():
            raise ValueError(f"Unexpected native-frame key in {b['id']}")
        for n, frame in frames.items():
            if n in native and native[n] != frame:
                raise ValueError(f"Conflicting native frame for capture {n}")
            native[n] = frame
        parts.append(
            {
                "id": b["id"],
                "core": core,
                "poses": poses,
                "frames": frames,
                "error": finite(b.get("reprojection_error_px")),
                "sparse": b.get("sparse_points"),
            }
        )
    return sampled, native, owned, parts


def profile(w, sampled, owned, parts):
    a, b = w["core_range"]
    blocks = [
        {
            "id": p["id"],
            "registered_core": len(p["core"]),
            "registered_with_context": len(p["poses"]),
            "reprojection_error_px": p["error"],
            "sparse_points": p["sparse"],
        }
        for p in parts
    ]
    scored = [p for p in parts if p["core"] and p["error"] is not None]
    weighted = (
        float(
            np.average(
                [p["error"] for p in scored], weights=[len(p["core"]) for p in scored]
            )
        )
        if scored and sum(len(p["core"]) for p in scored) == len(owned)
        else None
    )
    return {
        "elapsed_seconds": finite(w.get("elapsed_seconds")),
        "stage_seconds": w.get("stage_seconds", {}),
        "runtime": {
            k: w[k]
            for k in (
                "decoder",
                "sfm_device",
                "mapping_device",
                "mask_device",
                "threads",
            )
            if k in w
        },
        "expected_core": b - a + 1,
        "sampled_core": len(sampled),
        "registered_core": len(owned),
        "registered_fraction_of_expected_core": len(owned) / (b - a + 1),
        "unregistered_sampled_core": sorted(sampled - owned),
        "connected_model_count": len(parts),
        "core_weighted_model_mean_reprojection_px": weighted,
        "models": blocks,
    }


def compare_pair(c, r):
    shared = (
        c["poses"].keys() & r["poses"].keys() & c["frames"].keys() & r["frames"].keys()
    )
    same = sorted(n for n in shared if c["frames"][n] == r["frames"][n])
    owned = set(same) & c["core"] & r["core"]
    # Reserving half of the common core prevents fitted cameras from concealing trajectory error.
    eval_ids = sorted(owned)[1::2]
    check = set(eval_ids)
    fit_ids = [n for n in same if n not in check]
    result = {
        "candidate_model": c["id"],
        "reference_model": r["id"],
        "same_frame_shared_core": len(owned),
        "same_frame_shared_with_context": len(same),
        "fit_capture_indices": fit_ids,
        "eval_capture_indices": eval_ids,
        "scored": False,
    }
    if len(fit_ids) < 6 or len(eval_ids) < 3:
        return {
            **result,
            "reason": "Need six distinct fit cameras and three separate matched core evaluation cameras.",
        }
    fitted = align(
        {n: c["poses"][n] for n in fit_ids}, {n: r["poses"][n] for n in fit_ids}
    )
    if fitted is None:
        return {
            **result,
            "reason": "No well-supported similarity from the shared fitting poses.",
        }
    tr, info = fitted
    ref_xyz = np.stack([r["poses"][n][:, 3] for n in same])
    # Use a fixed reference-space trajectory span; COLMAP units can differ between model pairs.
    sample = (
        np.linspace(0, len(ref_xyz) - 1, min(160, len(ref_xyz))).round().astype(int)
    )
    span = float(np.percentile(pdist(ref_xyz[sample]), 85))
    if span < 1e-8:
        return {
            **result,
            "reason": "Reference cameras have insufficient translation to normalize error.",
        }
    a, b = (
        np.stack([c["poses"][n] for n in eval_ids]),
        np.stack([r["poses"][n] for n in eval_ids]),
    )
    rot = np.asarray(tr["rotation"])
    aligned = tr["scale"] * (a[:, :, 3] @ rot.T) + tr["translation"]
    errs = np.linalg.norm(aligned - b[:, :, 3], axis=1)
    angles = np.rad2deg(
        Rotation.from_matrix(
            (rot @ a[:, :, :3]) @ b[:, :, :3].transpose(0, 2, 1)
        ).magnitude()
    )
    return {
        **result,
        "scored": True,
        "fit": info,
        "candidate_to_reference": tr,
        "reference_span": span,
        "position_reference_units": stats(errs),
        "position_percent_reference_span": stats(100 * errs / span),
        "orientation_deg": stats(angles),
        "per_capture": [
            {
                "capture": n,
                "native_frame": c["frames"][n],
                "angle_deg": float(ang),
                "position_reference_units": float(err),
                "position_percent_reference_span": float(100 * err / span),
            }
            for n, ang, err in zip(eval_ids, angles, errs)
        ],
    }


def compare(candidate, reference):
    """Return JSON-compatible metrics. A benchmark measures two runs on this window only."""
    c, r = candidate, reference
    result = {"window": c.get("window"), "comparable_window": False}
    mismatched = [
        k for k in ("window", "core_range", "window_range") if c.get(k) != r.get(k)
    ]
    for k in ("source", "input_bytes", "source_sha256", "sha256", "tail_sha256"):
        if k in c and k in r and c[k] != r[k]:
            mismatched.append(k)
    if mismatched:
        return {
            **result,
            "reason": "Window geometry or recorded source identity differs.",
            "mismatched_fields": mismatched,
        }
    cs, cf, co, cp = split_window(c)
    rs, rf, ro, rp = split_window(r)
    a, b = c["core_range"]
    scoped = {n for n in cf.keys() | rf.keys() if a <= n <= b} | cs | rs
    shared_frames = set(cf) & set(rf)
    differing = sorted(n for n in shared_frames if cf[n] != rf[n])
    unknown = sorted(n for n in scoped if n not in shared_frames)
    same = {n for n in shared_frames if cf[n] == rf[n]}
    cg, rg = profile(c, cs, co, cp), profile(r, rs, ro, rp)
    ct, rt = cg["elapsed_seconds"], rg["elapsed_seconds"]
    cr, rr = (
        cg["core_weighted_model_mean_reprojection_px"],
        rg["core_weighted_model_mean_reprojection_px"],
    )
    stage_changes = {}
    for name in sorted(cg["stage_seconds"].keys() & rg["stage_seconds"].keys()):
        new, old = finite(cg["stage_seconds"][name]), finite(rg["stage_seconds"][name])
        if new is not None and old is not None:
            stage_changes[name] = {
                "candidate_seconds": new,
                "reference_seconds": old,
                "delta_seconds": new - old,
                "speedup_reference_over_candidate": old / new
                if min(old, new) > 0
                else None,
            }
    pairs = [compare_pair(x, y) for x in cp for y in rp if x["core"] & y["core"]]
    rows = [v for p in pairs for v in p.get("per_capture", [])]
    return {
        **result,
        "comparable_window": True,
        "stage_comparisons": stage_changes,
        "core_range": [a, b],
        "window_range": c["window_range"],
        "source_identity_fields_checked": [
            k
            for k in ("source", "input_bytes", "source_sha256", "sha256", "tail_sha256")
            if k in c and k in r
        ],
        "candidate": cg,
        "reference": rg,
        "sampled_frames": {
            "same_sampled_core_indices": cs == rs,
            "candidate_only_core": sorted(cs - rs),
            "reference_only_core": sorted(rs - cs),
            "same_native_core_count": len(same & scoped),
            "different_native_core_indices": sorted(set(differing) & scoped),
            "different_native_context_indices": sorted(set(differing) - scoped),
            "unknown_native_core_indices": unknown,
            "all_sampled_core_frames_identical": cs == rs and bool(cs) and cs <= same,
        },
        "coverage": {
            "added_core": sorted(co - ro),
            "lost_core": sorted(ro - co),
            "delta_registered_core": len(co) - len(ro),
            "delta_registered_percentage_points": 100
            * (len(co) - len(ro))
            / (b - a + 1),
        },
        "elapsed_delta_seconds": ct - rt if ct is not None and rt is not None else None,
        "speedup_reference_over_candidate": rt / ct
        if ct and rt and min(rt, ct) > 0
        else None,
        "reprojection_delta_px": cr - rr if cr is not None and rr is not None else None,
        "reprojection_aggregation": "Mean of each model's reported mean, weighted by owned registered core capture count. Observation-level residuals are unavailable in window JSON.",
        "independent_pose_comparisons": pairs,
        "scored_pose_count": len(rows),
        "position_percent_reference_span": stats(
            [v["position_percent_reference_span"] for v in rows]
        )
        if rows
        else None,
        "orientation_deg": stats([v["angle_deg"] for v in rows]) if rows else None,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("candidate", "reference"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    report = compare(
        json.loads(args.candidate.read_text()), json.loads(args.reference.read_text())
    )
    output = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.out.with_suffix(args.out.suffix + ".partial")
        tmp.write_text(output)
        tmp.replace(args.out)
    print(output, end="")
    if not report["comparable_window"]:
        raise SystemExit(2)
