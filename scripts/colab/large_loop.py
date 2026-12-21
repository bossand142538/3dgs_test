"""Qualify the measured plaza revisit and conditionally refine the 043 block poses."""

import argparse
import copy
import hashlib
import json
import math
import time
import uuid
from pathlib import Path

import numpy as np
from large_loop_attach import attach_transforms
from large_loop_attach_evidence import attach_evidence
from large_loop_features import collect
from large_loop_fit import fit_loop, score_loop
from large_loop_graph import refine_graph
from large_prepare_align import compose, inverse


def read(path):
    return json.loads(path.read_text())


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    return value


def write(path, data):
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.partial")
    temp.write_text(json.dumps(clean(data), indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def candidate_blocks(index, center, lo, hi):
    rank = []
    for b in index["blocks"]:
        times = {int(k): t for k, t in b["timestamps"].items() if lo <= t <= hi}
        if len(times) < 4:
            continue
        nearest = min(times, key=lambda i: abs(times[i] - center))
        if abs(times[nearest] - center) > 1.5:
            continue
        score = (
            nearest in b["core_indices"],
            len(times),
            -abs(times[nearest] - center),
        )
        rank.append((score, b))
    return [b for _, b in sorted(rank, key=lambda item: item[0], reverse=True)]


def window_poses(work, drive):
    roots = [drive / "prepared-043/windows", work / "prepared-cache/windows"]
    records = {}
    for root in roots:
        for f in sorted(root.glob("*.json")):
            for b in read(f)["blocks"]:
                records.setdefault(b["id"], b["poses"])
    return records


def relative(early, late):
    return compose(inverse(early), late)


def save_pairs(path, rows):
    if not rows:
        return
    cols = {k: np.asarray([r[k] for r in rows]) for k in rows[0]}
    with path.with_suffix(".partial").open("wb") as stream:
        np.savez_compressed(stream, **cols)
    path.with_suffix(".partial").replace(path)


def execute(work, drive, out):
    start = time.monotonic()
    out.mkdir(parents=True, exist_ok=True)
    source = work / "large_preparation.json"
    raw = source.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    data = json.loads(raw)
    report = {
        "input_manifest_sha256": sha,
        "state": "checking",
        "applied": False,
        "source": data.get("source"),
        "revisit_times_seconds": [10.01, 1135.134],
        "note": "Target confirmed by independent decoded-video matches of the plaza, stairs, signs and planted beds. This stage evaluates the block-to-world transforms.",
    }

    def finish(state, reason):
        report.update(
            state=state, reason=reason, seconds=round(time.monotonic() - start, 2)
        )
        write(out / "loop_qa.json", report)
        print(f"Loop closure {state}: {reason}", flush=True)
        return report

    def publish_candidate(candidate, summary, state, reason):
        if hashlib.sha256(source.read_bytes()).hexdigest() != sha:
            raise RuntimeError(
                "The preparation manifest changed during the loop evaluation"
            )
        candidate["loop_closure"] = {
            "applied": True,
            "source_manifest_sha256": sha,
            **summary,
        }
        write(out / "manifest_after.json", candidate)
        write(source, candidate)
        report["applied"] = True
        return finish(state, reason)

    if data.get("loop_closure", {}).get("applied"):
        prior = out / "loop_qa.json"
        if prior.is_file():
            saved = read(prior)
            if saved.get("applied") and saved.get("input_manifest_sha256") == data[
                "loop_closure"
            ].get("source_manifest_sha256"):
                return saved
        report["mode"] = data["loop_closure"].get("mode", "intra_component_refinement")
        report["applied"] = True
        report["previous_result"] = data["loop_closure"]
        return finish(
            "already_applied",
            "This local manifest already contains the validated correction",
        )
    original = out / f"manifest_before_{sha[:12]}.json"
    if not original.is_file():
        temp = original.with_suffix(".partial")
        temp.write_bytes(raw)
        temp.replace(original)
    if hashlib.sha256(original.read_bytes()).hexdigest() != sha:
        raise RuntimeError("Saved source manifest failed fingerprint verification")
    report["original_manifest"] = original.name
    if (
        data.get("source") != "VID_20250906_145437_00_043.insv"
        or data.get("input_bytes") != 21966277956
    ):
        return finish(
            "skipped", "This measured revisit belongs to a different recording"
        )
    if not data.get("complete"):
        return finish("skipped", "The full sequence has not yet been registered")
    aa = candidate_blocks(data, 10.01, 6, 14.1)
    bb = candidate_blocks(data, 1135.134, 1129, 1140.1)
    pairs = [(a, b) for a in aa for b in bb if a["id"] != b["id"]]
    report["available_blocks"] = {
        "early": [b["id"] for b in aa],
        "late": [b["id"] for b in bb],
    }
    if not pairs:
        return finish(
            "skipped",
            "No two registered endpoint blocks provide the measured revisit neighborhoods",
        )
    early, late = pairs[0]
    ei, li = early["id"], late["id"]
    attachment = early["component"] != late["component"]
    report.update(
        early_block=ei,
        late_block=li,
        component=early["component"],
        early_component=early["component"],
        late_component=late["component"],
        mode="component_attachment" if attachment else "intra_component_refinement",
    )
    print(
        f"Measuring plaza correspondence in blocks {ei} and {li} ({report['mode']})",
        flush=True,
    )
    rows, sa, sb, features = collect(work, early, late, with_parallax=attachment)
    report["features"] = features
    save_pairs(out / "landmark_observations.npz", rows)
    fit, test, direct, quality = fit_loop(rows, sa, sb)
    report["registration"] = quality
    save_pairs(out / "fit_inliers.npz", fit)
    save_pairs(out / "independent_landmarks.npz", test)
    if direct is None:
        return finish("rejected", quality["reason"])
    if attachment:
        evidence = attach_evidence(fit, test, direct, sa, sb)
        report["attachment_evidence"] = evidence
        report["independent_attachment"] = score_loop(test, direct)
        if not evidence["safe"]:
            return finish("rejected", "; ".join(evidence["reasons"]))
        updated, verification = attach_transforms(
            data["blocks"], early, late, direct, data["links"]
        )
        report["component_attachment"] = verification
        if not verification["safe"]:
            return finish("rejected", "; ".join(verification["reasons"]))
        published = score_loop(test, relative(updated[ei], updated[li]))
        report["independent_in_published_coordinates"] = published
        for metric in ("median_pixel", "p90_pixel", "median_position", "p90_position"):
            if not math.isclose(
                published[metric],
                report["independent_attachment"][metric],
                rel_tol=1e-8,
                abs_tol=1e-6,
            ):
                return finish(
                    "rejected",
                    "Published block coordinates do not reproduce the independently verified attachment",
                )
        candidate = copy.deepcopy(data)
        for b in candidate["blocks"]:
            if b["component"] == late["component"]:
                b["world_from_block"] = updated[b["id"]]
                b["component"] = early["component"]
        count_before = len({b["component"] for b in data["blocks"]})
        candidate["component_count"] = len(
            {b["component"] for b in candidate["blocks"]}
        )
        if candidate["component_count"] != count_before - 1:
            return finish("rejected", "Component count changed unexpectedly")
        attachment_info = {
            "mode": "component_attachment",
            "early_block": ei,
            "late_block": li,
            "reference_component": early["component"],
            "attached_original_component": late["component"],
            "components_before": count_before,
            "components_after": candidate["component_count"],
            "heldout_landmarks": len(test),
            "heldout_median_px": published["median_pixel"],
            "heldout_p90_px": published["p90_pixel"],
            "world_early_from_world_late": verification["world_early_from_world_late"],
        }
        candidate.setdefault("component_attachments", []).append(attachment_info)
        report.update(
            components_before=count_before,
            components_after=candidate["component_count"],
        )
        return publish_candidate(
            candidate,
            attachment_info,
            "attached",
            "Independent absolute landmark geometry and projection scores verified the attachment; original intra-component transforms were preserved",
        )

    blocks = [b for b in data["blocks"] if b["component"] == early["component"]]
    ids = {b["id"] for b in blocks}
    links = [
        edge for edge in data["links"] if edge["from"] in ids and edge["to"] in ids
    ]
    poses = window_poses(work, drive)
    if missing := ids - poses.keys():
        raise FileNotFoundError(
            f"No per-window temporal overlap poses for {sorted(missing)}"
        )
    raw_relative = relative(early["world_from_block"], late["world_from_block"])
    before, ideal = score_loop(test, raw_relative), score_loop(test, direct)
    report.update(independent_before=before, independent_direct_fit=ideal)
    old_median = before["median_pixel"]
    if old_median < 2.0 or old_median < ideal["median_pixel"] + 0.35:
        return finish(
            "kept_original",
            "Original revisit alignment already meets the independent pixel tolerance",
        )
    updated, graph = refine_graph(
        blocks,
        poses,
        links,
        ei,
        li,
        np.asarray([r["a"] for r in fit]),
        np.asarray([r["b"] for r in fit]),
    )
    report["graph"] = graph
    after_transform = relative(updated[ei], updated[li])
    after = score_loop(test, after_transform)
    report["independent_after"] = after
    # These captures and all these distinct, spatially separated 3D landmarks never contributed to optimization.
    groups = {}
    for key in ("ta", "tb"):
        groups[key] = {
            str(n): {
                "before": score_loop([r for r in test if r[key] == n], raw_relative),
                "after": score_loop([r for r in test if r[key] == n], after_transform),
            }
            for n in sorted({r[key] for r in test})
        }
    report["independent_by_capture"] = groups
    reasons = list(graph.get("reasons", [])) if not graph["safe"] else []
    if after["median_pixel"] > min(
        0.85 * old_median, max(4.5, 1.45 * ideal["median_pixel"] + 0.5)
    ):
        reasons.append(
            "Held-out reprojections did not adequately improve or remained outside the pixel tolerance"
        )
    if after["median_position"] > min(
        0.9 * before["median_position"], max(0.028 * sa, 1.5 * ideal["median_position"])
    ):
        reasons.append("Held-out landmark positions did not adequately improve")
    if after["within_5px_fraction"] < max(0.55, ideal["within_5px_fraction"] - 0.16):
        reasons.append(
            "The validated graph retained too few independent projections within five pixels"
        )
    if after["valid_front_fraction"] < 0.9:
        reasons.append(
            "Too many independent landmarks fall behind a camera after correction"
        )
    if reasons:
        report["application_gates"] = reasons
        return finish("rejected", "; ".join(reasons))
    candidate = copy.deepcopy(data)
    for block in candidate["blocks"]:
        if block["id"] in updated:
            block["world_from_block"] = updated[block["id"]]
    return publish_candidate(
        candidate,
        {
            "mode": "intra_component_refinement",
            "early_block": ei,
            "late_block": li,
            "component": early["component"],
            "heldout_landmarks": len(test),
            "heldout_median_px_before": old_median,
            "heldout_median_px_after": after["median_pixel"],
        },
        "applied",
        "Independent reprojection and position scores improved within temporal overlap limits",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("work", "drive", "out"):
        cli.add_argument("--" + arg, required=True, type=Path)
    args = cli.parse_args()
    execute(args.work.resolve(), args.drive.resolve(), args.out.resolve())
