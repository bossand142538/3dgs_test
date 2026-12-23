"""Build the Mac/A100 route study from audited artifacts or its portable numeric data.

A release contains measurements only. Use --with-examples with the original private
study directory to include masked targets and model renders in an offline HTML file.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import re
import statistics
import sys
from pathlib import Path
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent / "colab"))
import itertools

from large_job import put_json, read_json
from route_collect import inspect_section
from route_finish import intervals, occupied_seconds, summarize
from route_index import STAGES
from route_rescore import score_summary

CLIPS = ("043", "166")
METRICS = ("final_psnr", "final_ssim")


def select(data, *fields):
    return {k: data[k] for k in fields}


def close(metrics, other, tol=1e-6):
    return all(math.isclose(metrics[k], other[k], abs_tol=tol) for k in METRICS)


def round_values(value):
    if isinstance(value, dict):
        return {k: round_values(v) for k, v in value.items()}
    if isinstance(value, list):
        return [round_values(v) for v in value]
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Non-finite study value")
        return round(value, 8)
    return value


def archive_record(study, row, quality, *, partial):
    name = row["id"]
    root = study / "previous"
    path = root / f"rescore-{name}.json"
    if partial and not path.exists():
        return None
    earlier = read_json(root / f"model-{name}-quality.json")
    paired = read_json(path)
    delivery = read_json(study / "package/latest-final-delivery.json")
    section = delivery["sections"][row["index"]]
    old, new = paired["archive"], paired["current"]

    def keys(rows):
        return [(r["name"], r["valid_pixel_fraction"]) for r in rows]

    if not (
        paired["same_reserved_images"] is True
        and paired["size"] == quality["size"]
        and paired["current_sha256"] == row["files"]["scene.ply"]["sha256"]
        and paired["archive_sha256"] == section["ply"]["sha256"]
        and delivery["source"] == row["source_sha256"]
        and section["core"] == row["core_range"]
        and paired["scene_sha256"] == quality["scene_sha256"]
        and set(quality["holdout_capture_indices"])
        <= set(earlier["holdout_capture_indices"])
        and keys(old["evaluations"])
        == keys(new["evaluations"])
        == keys(quality["evaluations"])
        and close(score_summary(old["evaluations"])["metrics"], old["metrics"])
        and close(new["metrics"], row["metrics"])
    ):
        raise ValueError(f"Mismatched archive for 043/{name}")
    return {
        **select(earlier, "device", "steps", "train_views", "training_seconds"),
        "original_evaluation_size": earlier["eval_size"],
        "eval_size": paired["size"],
        **select(old, "metrics", "flat_views", "below_mean_color", "scored_views"),
        "repaired": "section-repairs/" in section["ply"]["path"],
        "sky_selection_used_reserved_views": earlier.get("sky_qualification", {}).get(
            "reserved_used_for_sky_acceptance"
        ),
    }


def activity_summary(records):
    """Elapsed intervals for producers and training processes on a shared host."""
    spans = {"ready": [], "trained": []}
    jobs = []
    for clip, rows in records.items():
        seen = set()
        for i, row in enumerate(rows):
            for phase, times in spans.items():
                # A preparation window can feed several training sections.
                if phase == "ready" and row["index"] in seen:
                    continue
                start, end = (row[phase][k] for k in ("started", "finished"))
                times.append((start, end))
                jobs.append(
                    {
                        "clip": clip,
                        "section": i,
                        "phase": phase,
                        "start": start,
                        "seconds": end - start,
                    }
                )
            seen.add(row["index"])
    if not jobs:
        return None
    all_times = spans["ready"] + spans["trained"]
    begin = min(a for a, _ in all_times)
    duration = max(b for _, b in all_times) - begin
    occupied = occupied_seconds(all_times)
    per_phase = {key: occupied_seconds(v) for key, v in spans.items()}
    for item in jobs:
        item["start"] -= begin
    return {
        "jobs": jobs,
        "duration": duration,
        "occupied": occupied,
        **per_phase,
        "overlap": max(0, sum(per_phase.values()) - occupied),
    }


def distinct_views(windows):
    """Audit the ten-direction X4 split across overlapping training windows."""
    exposures = {}
    trained, held, scored = set(), set(), set()
    for prep, split in windows:
        registered = prep["registered_timestamps"]
        for key, timestamp in registered.items():
            capture = int(key)
            exposure = (prep["source_frames"][key], timestamp)
            if exposures.setdefault(capture, exposure) != exposure:
                raise ValueError("Inconsistent frame or time in overlapping windows")
        withheld = set(split["holdout_capture_indices"])
        if not withheld.issubset(map(int, registered)):
            raise ValueError("Unknown holdout capture")
        # Frame numbers are global to a route. Both lenses follow the same split.
        directions = {
            int(key): {
                f"{lens}_{direction}/frame_{int(key):05d}.jpg"
                for lens in "ab"
                for direction in ("down", "left", "mid", "right", "up")
            }
            for key in registered
        }
        current = set().union(*directions.values())
        excluded = set(split["fully_masked_views"])
        reserved = set().union(*(directions[i] for i in withheld))
        training = current - reserved - excluded
        if (
            not excluded.issubset(current)
            or reserved != set(split["withheld"])
            or not reserved.issuperset(split["scored"])
            or len(training) != split["train_views"]
            or len(current) != split["total_registered_views"]
        ):
            raise ValueError("Wrong direction or count in X4 split")
        trained.update(training)
        held.update(reserved)
        scored.update(split["scored"])
    if len({v[0] for v in exposures.values()}) != len(exposures) or held & trained:
        raise ValueError("Shared source frames across training and holdout splits")
    return {
        "captures": len(exposures),
        "train_views": len(trained),
        "withheld_views": len(held),
        "scored_views": len(scored),
    }


def projection_sample(trace):
    """Check the measured 5% margin including disk access, decode and encode."""
    sample = trace["timed_sample"]
    if (
        trace["mode"] != "auto"
        or not trace["parity"]["exact"]
        or len(set(sample["captures"])) != 4
    ):
        raise ValueError("Missing matched X4 projection sample")
    times = {}
    for device in ("cpu", "cuda"):
        trials = sample["trials_seconds"][device]
        if (
            len(trials) != 2
            or any(t <= 0 or not math.isfinite(t) for t in trials)
            or not math.isclose(statistics.fmean(trials), sample[device + "_seconds"])
        ):
            raise ValueError("Inconsistent projection timing")
        times[device] = sample[device + "_seconds"]
    use_cuda = times["cuda"] <= 0.95 * times["cpu"]
    if trace["selected"] != ("cuda_triton" if use_cuda else "opencv_cpu"):
        raise ValueError("Projection does not match the measured speed threshold")
    return times


def route(study, clip, *, partial, activity=None):
    folder = study / "results" / clip
    source = read_json(folder / "source.json")
    final = folder / "report.json"
    report = read_json(final) if final.exists() else None
    if not report and not partial:
        raise ValueError("Missing final report for " + clip)
    records = []
    sections = []
    windows = []
    for file in sorted(folder.glob("sections/*/verified.json")):
        row, clock, frames = inspect_section(file.parent)
        quality = read_json(file.parent / "quality.json")
        prep = read_json(file.parent / "preparation.json")
        windows.append((prep, read_json(file.parent / "split.json")))
        checks = score_summary(quality["evaluations"])
        if not close(checks["metrics"], row["metrics"]):
            raise ValueError(f"Reported scores differ in {file.parent}")
        records.append(row)
        item = {
            **select(
                row,
                "id",
                "index",
                "steps",
                "size",
                "gaussians",
                "reprojection_error_px",
                "preview_range",
                "metrics",
                "mapping_device",
            ),
            "captures": len(row["core_indices"]),
            "counts": clock["counts"],
            "frames": frames,
            "prepare_seconds": row["ready"]["seconds"],
            "active_seconds": occupied_seconds(intervals(row)),
            "stage_seconds": {v["id"]: v["seconds"] for v in clock["stages"]},
            "sfm_seconds": {v["id"]: v["seconds"] for v in clock["details"]},
            "device": {
                v["id"]: v["device"]
                for v in clock["stages"] + clock["details"]
                if v.get("device")
            },
            **select(checks, "flat_views", "below_mean_color", "textured_views"),
        }
        if clip == "043":
            item["archive"] = archive_record(study, row, quality, partial=partial)
        if not source["cached"]:
            lenses = prep["gpu_profile"]["projection"]
            if sorted(v["lens"] for v in lenses) != ["a", "b"]:
                raise ValueError("Incomplete two-lens projection study")
            item["projector"] = {v["lens"]: v["selected"] for v in lenses}
            item["projection_sample_seconds"] = {
                v["lens"]: projection_sample(v) for v in lenses
            }
            item["cuda_stereo_pairs"] = prep.get("stereo_matcher", {}).get("gpu_pairs")
        sections.append(item)
    records.sort(key=lambda r: (r["core_range"][0], r["preview_range"][0]))
    if activity is not None:
        activity[clip] = records
    summary = summarize(source, records, allow_partial=not report)
    if report:
        if report["source"] != source or report["sections"] != records:
            raise ValueError(f"Downloaded data differ from {clip} report")
        published = report["summary"]
        for k, value in summary.items():
            match = published[k]
            if k == "stage_seconds":
                match = {
                    name: seconds
                    for name, seconds in match.items()
                    if name != "assemble_video"
                }
            if k != "scope" and match != value:
                raise ValueError(f"Invalid {clip} aggregate for {k}")
        if int(published["movie"]["nb_read_packets"]) != sum(
            v["frames"] for v in sections
        ):
            raise ValueError(f"Missing frames in {clip}")
        summary.update(
            select(
                published,
                "stage_seconds",
                "active_seconds",
                "wall_seconds",
                "input_seconds",
                "run_seconds",
                "setup_seconds",
            )
        )
    else:
        summary["active_seconds"] = occupied_seconds(
            span for row in records for span in intervals(row)
        )
    summary.pop("scope")
    summary["distinct"] = distinct_views(windows)
    if report and summary["distinct"]["captures"] != summary["registered_captures"]:
        raise ValueError("Registered capture total differs from window union")
    archive = [v["archive"] for v in sections if v.get("archive")]
    if archive:
        n = sum(x["scored_views"] for x in archive)
        summary["archive"] = {
            "sections": len(archive),
            "scored_views": n,
            "metrics": {
                k: sum(x["metrics"][k] * x["scored_views"] for x in archive) / n
                for k in METRICS
            },
            "matched_current": {
                k: sum(
                    v["metrics"][k] * v["archive"]["scored_views"]
                    for v in sections
                    if v.get("archive")
                )
                / n
                for k in METRICS
            },
            "training_seconds": sum(x["training_seconds"] for x in archive),
        }
    return {
        "clip": clip,
        "complete": bool(report),
        "source": select(
            source,
            "input_bytes",
            "duration_seconds",
            "native_lens_width",
            "native_frame_count",
            "fps",
            "count",
            "cached",
            "padding",
        ),
        "summary": summary,
        "sections": sections,
    }


def pooled_scores(rows, size):
    weights = [round(v["valid_pixel_fraction"] * size**2) for v in rows]
    n = sum(weights)
    if not n or not all(0 < w <= size * size for w in weights):
        raise ValueError("Empty evaluation mask")
    mse = (
        sum(
            w * 10 ** (-v["final_psnr"] / 10)
            for w, v in zip(weights, rows, strict=True)
        )
        / n
    )
    ssim = sum(w * v["final_ssim"] for w, v in zip(weights, rows, strict=True)) / n
    return {
        "valid_pixels": n,
        "pooled_psnr_db": -10 * math.log10(mse),
        "pixel_weighted_ssim": ssim,
    }


def deltas_by_capture(mac, cuda, timestamps):
    """Several viewing directions from one X4 instant share a camera pose."""
    reference = {v["name"]: v for v in mac}
    if (
        not cuda
        or len(reference) != len(mac)
        or len(mac) != len(cuda)
        or set(reference) != {v["name"] for v in cuda}
    ):
        raise ValueError("Missing or duplicated direction in camera comparison")
    groups = {}
    for v in cuda:
        baseline = reference[v["name"]]
        instant = v["capture"]
        if baseline["capture"] != instant:
            raise ValueError("Mismatched capture in camera comparison")
        groups.setdefault(instant, []).append(
            tuple(v[k] - baseline[k] for k in METRICS)
        )
    return [
        {
            "time": timestamps[str(t)],
            "views": len(views),
            "psnr_delta_db": statistics.fmean(v[0] for v in views),
            "ssim_delta": statistics.fmean(v[1] for v in views),
        }
        for t, views in sorted(groups.items())
    ]


def midpoint_record(study, clip, index):
    """Pair a second point in each recording without selecting by score."""
    import re

    import numpy as np

    inputs = study / "midpoint" / clip
    folder = inputs / "distant16"
    result = study / "results" / clip / "sections" / f"{index:03}"
    mac = read_json(folder / "benchmark.json")
    replay = read_json(folder / "audit.json")
    cuda = read_json(result / "quality.json")
    record = read_json(folder / "comparison.json")
    split, original = [read_json(path / "split.json") for path in (folder, result)]
    fields = (
        "size",
        "holdout_capture_indices",
        "fully_masked_views",
        "total_registered_views",
        "train_views",
        "total_withheld_views",
        "scored_views",
        "scored",
        "withheld",
    )
    seeds = inputs / "distant-seeds.npz"
    if not (
        all(m["steps"] == 16000 for m in (mac, cuda, record))
        and len({m["scene_sha256"] for m in (mac, replay, cuda, record, original)}) == 1
        and all(split[k] == original[k] for k in fields)
        and mac["sampling_order"] == "CUDA frame permutation, seed 1451 + epoch"
        and mac["camera_geometry"]["distant"] == cuda["camera_geometry"]["distant"]
        and mac["distant_check"]["file_sha256"]
        == hashlib.sha256(seeds.read_bytes()).hexdigest()
        and mac["scored_rgba_sha256"] == replay["scored_rgba_sha256"]
        and mac["scored_masks_sha256"] == replay["scored_masks_sha256"]
        and close(mac["metrics"], replay["metrics"], 1e-5)
        and record["optimization_seconds"]
        == {"mlx": mac["training_seconds"], "cuda": cuda["training_seconds"]}
    ):
        raise ValueError("Unmatched midpoint inputs, timings or evaluation")
    # Regenerate the CUDA schedule from the recorded training-view order and
    # verify every frame printed by the MLX trainer, including batch restarts.
    with np.load(seeds, allow_pickle=False) as f:
        train = f["train_order"].tolist()
    held = set(split["withheld"])
    all_names = set(train) | held | set(split["fully_masked_views"])
    if (
        set(train) & held
        or len(train) != len(set(train))
        or len(train) != split["train_views"]
        or len(all_names) != split["total_registered_views"]
    ):
        raise ValueError("Invalid midpoint training set")
    ids = {name: i for i, name in enumerate(sorted(all_names))}
    order = np.asarray([ids[name] for name in train])
    steps = mac["steps"]
    scheduled = np.concatenate(
        [
            order[np.random.default_rng(1451 + e).permutation(len(order))]
            for e in range(math.ceil(steps / len(order)))
        ]
    )[:steps]
    traces = [
        (int(t), int(n))
        for t, n in re.findall(
            r"step=(\d+) frames=\[(\d+)\]", folder.with_suffix(".log").read_text()
        )
    ]
    if [t for t, _ in traces] != [1, *range(100, steps + 1, 100)] or not all(
        scheduled[t - 1] == n for t, n in traces
    ):
        raise ValueError("MLX and CUDA view order differs")
    record.update(
        source={
            **select(
                mac,
                "source",
                "source_sha256",
                "captures",
                "scored_valid_pixels",
                "total_withheld_views",
            ),
            "section": index,
        },
        same_order=True,
        cuda_concurrent_work=True,
        gaussians={"mlx": mac["gaussian_count"], "cuda": cuda["gaussian_count"]},
        devices={"mlx": mac["device"], "cuda": cuda["device"]},
    )
    return record


def pair(study, record, *, midpoint=False):
    source = record["source"]
    clip = Path(source["source"]).stem.split("_")[-1]
    if (
        clip not in CLIPS
        or (not midpoint and source["section"] != 0)
        or not record["same_order"]
    ):
        raise ValueError(
            "The controlled trials must share an input section and view order"
        )
    route_root = study / "results" / clip
    if (
        read_json(route_root / "source.json")["source_sha256"]
        != source["source_sha256"]
    ):
        raise ValueError("Not the same video")
    if (
        midpoint
        and source["section"] != read_json(route_root / "source.json")["count"] // 2
    ):
        raise ValueError("Unexpected midpoint section")
    result = select(
        record,
        "steps",
        "size",
        "matched_views",
        "train_views",
        "same_order",
        "optimization_seconds",
        "quality",
        "gaussians",
        "cuda_concurrent_work",
        "cuda_minus_mlx",
        "devices",
    )
    result.update(
        clip=clip,
        section=source["section"],
        captures=source["captures"],
        pixels=source["scored_valid_pixels"],
        withheld=source["total_withheld_views"],
        held_times=len(record["matched_capture_ids"]),
    )
    sec = record["optimization_seconds"]
    if min(sec.values()) <= 0:
        raise ValueError("Missing optimization times")
    result["speedup"] = sec["mlx"] / sec["cuda"]
    if record["steps"] == 16000:
        base = route_root / "sections" / f"{source['section']:03}"
        cuda = read_json(base / "quality.json")
        mlx = read_json(
            study
            / ("midpoint" if midpoint else "mac")
            / clip
            / "distant16/quality.json"
        )
        result["initial_points"] = record["distant_check"]["initial_points"]
        if not record["scene_sha256"] == cuda["scene_sha256"]:
            raise ValueError("Mismatched CUDA block")
        names = [v["name"] for v in cuda["evaluations"]]
        result["pooled"] = {}
        for name, q in (("mlx", mlx), ("cuda", cuda)):
            rows = {v["name"]: v for v in q["evaluations"]}
            if len(rows) != record["matched_views"] or set(rows) != set(names):
                raise ValueError("Mismatched scored names")
            measured = {
                k: statistics.fmean(r[k] for r in rows.values()) for k in METRICS
            }
            if not close(measured, record["quality"][name]):
                raise ValueError(f"Invalid {clip} {name} test scores")
            if not all(
                abs(
                    rows[row["name"]]["valid_pixel_fraction"]
                    - row["valid_pixel_fraction"]
                )
                < 1.0e-7
                for row in cuda["evaluations"]
            ):
                raise ValueError("Mismatched validation masks")
            values = pooled_scores(rows.values(), q["size"])
            if values["valid_pixels"] != result["pixels"]:
                raise ValueError("Mismatched uncensored pixel counts")
            result["pooled"][name] = values
        captures = deltas_by_capture(
            mlx["evaluations"],
            cuda["evaluations"],
            read_json(base / "preparation.json")["registered_timestamps"],
        )
        if len(captures) != result["held_times"] or not all(
            math.isclose(
                statistics.fmean(c[key] for c in captures),
                result["cuda_minus_mlx"][key]["equal_capture_weight_mean"],
                abs_tol=1e-6,
            )
            for key in ("psnr_delta_db", "ssim_delta")
        ):
            raise ValueError("Paired camera averages disagree")
        result["by_capture"] = captures
    return result


def compare_saved_cameras(poses, captures):
    """Check the poses used for training against a native solve in its own gauge."""
    import numpy as np

    keys = [f"{side}_{i}" for side in ("a", "b") for i in sorted(map(int, captures))]
    if len(keys) < 6 or poses["keys"].tolist() != keys:
        raise ValueError("Missing or reordered calibrated cameras")
    a, b = (poses[k + "_c"] for k in ("native", "production"))
    ra, rb = (poses[k + "_r"] for k in ("native", "production"))
    for centers, rotations in ((a, ra), (b, rb)):
        if (
            centers.shape != (len(keys), 3)
            or rotations.shape != (len(keys), 3, 3)
            or not np.isfinite(centers).all()
            or not np.allclose(
                rotations @ rotations.transpose(0, 2, 1), np.eye(3), atol=1e-6
            )
            or not np.allclose(np.linalg.det(rotations), 1, atol=1e-6)
        ):
            raise ValueError("Invalid camera transforms")
    # One rotation, scale and translation across both lenses. Do not align
    # individual camera orientations, which are evaluated after the fit.
    span = np.linalg.norm(np.ptp(a, axis=0))
    a = a - a.mean(0)
    b = b - b.mean(0)
    u, s, vh = np.linalg.svd(a.T @ b)
    if not span or s[1] <= s[0] * 1e-10:
        raise ValueError("Degenerate camera alignment")
    rotation = u @ np.diag([1, 1, np.sign(np.linalg.det(u @ vh))]) @ vh
    turned = b @ rotation.T
    scale = (a * turned).sum() / (b * b).sum()
    errors = np.linalg.norm(a - scale * turned, axis=1) / span

    def angles(delta):
        cosines = (np.trace(delta, axis1=1, axis2=2) - 1) / 2
        return np.degrees(np.arccos(np.clip(cosines, -1, 1)))

    angular = angles(ra @ rotation @ rb.transpose(0, 2, 1))

    def increments(rotations):
        return np.concatenate(
            [r[1:] @ r[:-1].transpose(0, 2, 1) for r in np.split(rotations, 2)]
        )

    step = angles(increments(ra) @ increments(rb).transpose(0, 2, 1))
    return {
        "captures": len(keys) // 2,
        "center_p95_fraction_of_span": float(np.percentile(errors, 95)),
        "rotation_p95_deg": float(np.percentile(angular, 95)),
        "relative_rotation_p95_deg": float(np.percentile(step, 95)),
    }


def saved_alignment(study, *, partial):
    import numpy as np

    result = []
    for key in ("000", "001", "021"):
        prep = study / "results/166/sections" / key / "preparation.json"
        path = study / f"{key}-cameras.npz"
        if partial and not (prep.is_file() and path.is_file()):
            continue
        record = read_json(prep)
        with np.load(path, allow_pickle=False) as poses:
            values = compare_saved_cameras(poses, record["registered_timestamps"])
        if values["captures"] != record["registered_captures"]:
            raise ValueError("Saved camera count differs from training")
        result.append(
            {
                **values,
                "window": key,
                "clip": "166",
                "device": record["mapping_device"],
                "error_px": record["reprojection_error_px"],
            }
        )
    return result


def solver(study, key, clip, window, mode):
    data = read_json(study / f"{key}.json")
    if mode == "consensus" or sum(t["method"] == mode for t in data["trials"]) > 1:
        return repeated_solver(data, clip, window, mode)
    trials = {r["method"]: r for r in data["trials"]}
    candidate = trials[mode]
    native = trials["native"]
    verdict = data["variants"][mode]
    keys = ("frames", "points", "observations", "seconds", "error_px")
    return {
        "clip": clip,
        "window": window,
        "mode": mode,
        "native": select(native, *keys),
        "candidate": select(candidate, *keys),
        "passed": verdict["passed"],
        "comparison": verdict["comparison"],
        "speedup": verdict["speedup"],
    }


def repeated_solver(data, clip, window, mode):
    """Summarize repeats conservatively, retaining the raw values for audit."""
    tests = data["trials"]
    if (
        data.get("complete", True) is not True
        or not re.fullmatch("[0-9a-f]{64}", data.get("database_sha256", ""))
        or [t["method"] for t in tests] != ["native", mode, mode]
    ):
        raise ValueError("Expected a native reference and two complete matched trials")
    native, *repeats = tests
    keys = ("frames", "points", "observations", "seconds", "error_px")
    metrics = []
    for test in repeats:
        pos = test["components"][0].get("positioning", {})
        if mode == "consensus" and (
            pos.get("method") != "consensus" or len(pos["trials"]) != 5
        ):
            raise ValueError("Expected five position estimates per consensus solve")
        check = test["comparison"]
        required = {
            "coverage",
            "points",
            "observations",
            "reprojection",
            "centers",
            "rotations",
        }
        if set(check["checks"]) != required or check["passed"] != all(
            check["checks"].values()
        ):
            raise ValueError("Incomplete camera comparison")
        metrics.append(
            {
                **select(test, *keys),
                "positioning_seconds": pos.get("seconds"),
                "comparison": check,
            }
        )
    candidate = {
        k: min(t[k] for t in metrics) for k in ("frames", "points", "observations")
    }
    candidate["seconds"] = statistics.median(t["seconds"] for t in metrics)
    candidate["error_px"] = max(t["error_px"] for t in metrics)
    worst = {
        k: max(t["comparison"][k] for t in metrics)
        for k in ("rotation_p95_deg", "center_p95_fraction_of_span")
    }
    worst["passed"] = all(t["comparison"]["passed"] for t in metrics)
    speedup = native["seconds"] / candidate["seconds"]
    passed = worst["passed"] and speedup > 1.05
    verdict = data["variants"][mode]
    if (
        verdict["repeats"] != len(metrics)
        or verdict["passed"] != passed
        or not math.isclose(verdict["speedup"], speedup)
    ):
        raise ValueError("Inconsistent overall repeated solver verdict")
    return {
        "clip": clip,
        "window": window,
        "mode": mode,
        "native": select(native, *keys),
        "candidate": candidate,
        "repeats": metrics,
        "comparison": worst,
        "speedup": speedup,
        "passed": passed,
        "reused_native_trial": bool(data.get("reused_native_trial")),
    }


def stereo(study, file, clip):
    data = read_json(study / file)
    result = {
        "clip": clip,
        "size": data["size"],
        "speedup": data["speedup"],
        "common": data["paired"]["common_sparse"],
    }
    for method in ("cpu", "cuda"):
        rows = [r for r in data["trials"] if r["device"] == method]
        result[method] = {
            "seconds": statistics.fmean(v["seconds"] for v in rows),
            "accepted": min(v["accepted"] for v in rows),
            "attempted": rows[0]["attempted"],
            **select(
                data["paired"]["cpu" if method == "cpu" else "gpu"],
                "median_error",
                "p90_error",
            ),
        }
    return result


def mask_benchmark(data):
    trials = data["trials"]
    if (
        [r["mode"] for r in trials] != ["off", "on", "on", "off"]
        or data.get("exact") is not True
        or any(
            not (
                r["identical"] == r["masks"] == 2 * data["images"] > 0
                and r["elapsed"] > 0
            )
            for r in trials
        )
    ):
        raise ValueError("Mismatched mask runs or PNG bytes")
    serial, pipeline = (
        statistics.fmean(row["elapsed"] for row in trials if row["mode"] == mode)
        for mode in ["off", "on"]
    )
    return {
        "serial": serial,
        "pipeline": pipeline,
        "speedup": serial / pipeline,
        "images": data["images"],
        "masks": trials[0]["masks"],
        "trials": trials,
    }


def overlap_benchmark(data):
    for kind in ("images", "masks"):
        counts = data[kind]
        if not counts["original"] == counts["new"] == counts["identical"] > 0:
            raise ValueError("Projection changed image or mask bytes")
    geo = data["pose"]
    if (
        not geo["sampled_frames"]["all_sampled_core_frames_identical"]
        or geo["coverage"]["lost_core"]
    ):
        raise ValueError("Different exposure coverage")
    earlier, candidate = data["sequential"], data["early"]
    return {
        **select(data, "images", "masks"),
        "serial": earlier["seconds"],
        "parallel": candidate["seconds"],
        "overlap": candidate["overlap"]["overlapped_seconds"],
        "p95_center_percent": geo["position_percent_reference_span"]["p95"],
        "p95_rotation_deg": geo["orientation_deg"]["p95"],
        "steps": {
            key: [earlier["stages"][key], candidate["stages"][key]]
            for key in (
                "person_masks",
                "feature_extraction",
                "mapping",
                "projection",
                "stereo",
            )
        },
    }


def transfer_benchmark(drive, mac):
    rows = drive["trials"]
    if (
        drive["bytes"] != mac["bytes"]
        or [r["workers"] for r in rows] != [0, 4, 1, 1, 4, 0]
        or len({r["bytes"] for r in rows}) != 1
        or any(r["seconds"] <= 0 for r in rows)
    ):
        raise ValueError("Incomplete input transfer benchmark")
    for a, b in zip(rows, mac["trials"], strict=True):
        if any(a[k] != b[k] for k in ("offset", "bytes", "sha256")):
            raise ValueError("Drive and local video data do not match")
    intervals = sorted((r["offset"], r["offset"] + r["bytes"]) for r in rows)
    if (
        any(a[1] > b[0] for a, b in itertools.pairwise(intervals))
        or intervals[-1][1] > drive["bytes"]
    ):
        raise ValueError("Test reads must use distinct ranges of the same file")
    return {
        "bytes_per_range": rows[0]["bytes"],
        "trials": [select(x, "workers", "seconds", "offset") for x in rows],
        "seconds": {
            str(n): statistics.fmean(r["seconds"] for r in rows if r["workers"] == n)
            for n in (0, 1, 4)
        },
    }


def preparation_trial(study, *, partial):
    """Time the whole window, counting nested decode and parallel work just once."""
    import numpy as np

    raw = [study / f"prep-{k}-011.json" for k in ("baseline", "auto")]
    cameras = study / "prep-cameras-011.npz"
    receipt = study / "prep-comparison-011.json"
    if partial and not all(p.exists() for p in (*raw, cameras, receipt)):
        return None
    control, auto = map(read_json, raw)
    checks = read_json(receipt)
    actual = read_json(study / "results/166/sections/011/preparation.json")
    identity = (
        "source_sha256",
        "source_frames",
        "registered_timestamps",
        "core_indices",
        "registered_captures",
        "projected_views",
        "input_view_size",
        "sample_fps",
        "mask_device",
        "video_decoder",
    )
    if not all(control[k] == auto[k] == actual[k] for k in identity):
        raise ValueError("Different video frames, timing or calibration coverage")
    if (
        control["mapping_device"] != "cpu"
        or auto["mapping_device"] != "cpu+cuda"
        or auto["gpu_profile"]["active_gpu"] != control["gpu_profile"]["active_gpu"]
        or control["gpu_profile"]["segmentation"]["pipeline"]
        or not auto["gpu_profile"]["segmentation"]["pipeline"]
        or control["stereo_matcher"]["selected"] != "cpu"
        or auto["stereo_matcher"]["selected"] != "cuda"
        or not any(
            t.get("accepted") and t.get("pose", {}).get("method") == "ba"
            for t in auto["gpu_profile"]["mapping_runs"]
        )
    ):
        raise ValueError("Unexpected CPU or CUDA backend in preparation study")
    stages = (
        "ceres_probe",
        "decode",
        "sharp_selection",
        "sfm_images",
        "factory_rig",
        "person_masks",
        "feature_extraction",
        "rig_configuration",
        "feature_matching",
        "mapping",
        "projection",
        "stereo",
    )
    before, after = control["prepare_elapsed"], auto["prepare_elapsed"]
    if min(before, after) <= 0:
        raise ValueError("Missing complete preparation time")
    with np.load(cameras, allow_pickle=False) as poses:
        comparison = compare_saved_cameras(poses, auto["registered_timestamps"])
    if (
        checks["source_sha256"] != actual["source_sha256"]
        or not checks["same_source_frames"]
        or not checks["same_timestamps"]
        or not math.isclose(checks["speedup"], before / after)
    ):
        raise ValueError("Mismatched preparation receipt")
    for key, run in (("baseline", control), ("auto", auto)):
        timing = checks[key]
        if (
            not all(timing["same_as_production"].values())
            or timing["registered"] != run["registered_captures"]
            or timing["prepare_elapsed"] != run["prepare_elapsed"]
            or timing["wall_seconds"] < run["prepare_elapsed"]
            or not math.isclose(timing["reprojection"], run["reprojection_error_px"])
        ):
            raise ValueError(f"Inconsistent {key} preparation record")
    for kind in ("images", "masks"):
        if any(
            checks[kind][relation] != actual["projected_views"]
            for relation in (
                "union",
                "baseline_matches_auto",
                "auto_matches_trained",
                "baseline_matches_trained",
            )
        ):
            raise ValueError(f"Different {kind} across preparation runs")
    measured = checks["paired_cameras"]
    if (
        measured["count"] != 2 * comparison["captures"]
        or not math.isclose(
            measured["p95_center_percent"],
            100 * comparison["center_p95_fraction_of_span"],
            abs_tol=1e-7,
        )
        or not math.isclose(
            measured["p95_angle_degrees"], comparison["rotation_p95_deg"], abs_tol=1e-7
        )
    ):
        raise ValueError("Inconsistent camera alignment in preparation trial")
    return {
        "clip": "166",
        "window": "011",
        "identical_images": checks["images"]["union"],
        "identical_masks": checks["masks"]["union"],
        "exposures": auto["registered_captures"],
        "views": auto["projected_views"],
        "baseline": before,
        "auto": after,
        "speedup": before / after,
        "stages": {
            stage: [p["stage_seconds"][stage] for p in (control, auto)]
            for stage in stages
        },
        "reprojection_px": [p["reprojection_error_px"] for p in (control, auto)],
        "comparison": comparison,
        "cuda_pairs": auto["stereo_matcher"]["gpu_pairs"],
    }


def build(study, *, partial):
    pairs = read_json(study / "mac/paired.json")["sections"]
    full = study / "mac/paired16k.json"
    if full.exists() or not partial:
        pairs.extend(read_json(full)["sections"])
    else:
        for p in sorted((study / "mac").glob("paired16k-???.json")):
            pairs.extend(read_json(p)["sections"])
    paired = [pair(study, r) for r in pairs]
    ids = {(v["clip"], v["steps"]) for v in paired}
    if len(ids) != len(paired) or (
        not partial and ids != {(k, n) for k in CLIPS for n in (8000, 16000)}
    ):
        raise ValueError("Incomplete or duplicated comparisons")
    for clip in CLIPS:
        entry = study / "midpoint" / clip / "distant16/comparison.json"
        if entry.exists() or not partial:
            index = read_json(study / "results" / clip / "source.json")["count"] // 2
            paired.append(
                pair(study, midpoint_record(study, clip, index), midpoint=True)
            )
    solvers = [
        solver(study, "008-joint", "008", "000", "joint"),
        solver(study, "166-ba", "166", "000", "ba"),
    ]
    if (study / "166-ba-001.json").is_file() or not partial:
        solvers.append(solver(study, "166-ba-001", "166", "001", "ba"))
    for window in ("000", "001"):
        key = "166-bounded-" + window
        if (study / f"{key}.json").exists():
            report = read_json(study / f"{key}.json")
            if "bounded" in report.get("variants", {}):
                solvers.append(solver(study, key, "166", window, "bounded"))
    for window in ("000", "001", "021"):
        key = "166-consensus-" + window
        if (study / f"{key}.json").exists():
            solvers.append(solver(study, key, "166", window, "consensus"))
    if (study / "166-ba-021.json").exists():
        ba = read_json(study / "166-ba-021.json")
        previous = read_json(study / "166-consensus-021.json")
        if not ba.get("database_sha256") or any(
            ba[k] != previous[k]
            for k in ("database_sha256", "hardware", "pycolmap", "threads")
        ):
            raise ValueError("Different inputs for held-out solver trials")
        solvers.append(solver(study, "166-ba-021", "166", "021", "ba"))
    early = read_json(study / "008-early.json")
    activity = {}
    routes = [route(study, clip, partial=partial, activity=activity) for clip in CLIPS]
    return round_values(
        {
            "schema": 1,
            "partial": partial,
            "routes": routes,
            "activity": activity_summary(activity),
            "paired": paired,
            "solvers": solvers,
            "saved_alignment": saved_alignment(study, partial=partial),
            "preparation_trial": preparation_trial(study, partial=partial),
            "masks": mask_benchmark(read_json(study / "166-masks.json")),
            "stereo": [
                stereo(study, "stereo-ram.json", "043"),
                stereo(study, "stereo-166.json", "166"),
            ],
            "projection": overlap_benchmark(early),
            "projection_long": overlap_benchmark(read_json(study / "166-overlap.json")),
            "transfer": transfer_benchmark(
                read_json(study / "043-copy-sample.json"),
                read_json(study / "043-copy-mac.json"),
            ),
        }
    )


def png(path, size, expected=None):
    data = path.read_bytes()
    if (
        not data.startswith(b"\x89PNG\r\n\x1a\n")
        or data[12:16] != b"IHDR"
        or data[16:24] != size.to_bytes(4, "big") * 2
        or (expected and hashlib.sha256(data).hexdigest() != expected)
    ):
        raise ValueError(f"Different or malformed image {path}")
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


def midpoint_selection(mac_rows, cuda_rows):
    """Include challenging and median views as well as both ends of the PSNR gap."""
    ranked = sorted(cuda_rows, key=lambda r: r["final_ssim"])
    names = [v["name"] for v in ranked]
    if (
        len(ranked) != 80
        or len(set(names)) != len(names)
        or set(names) != set(mac_rows)
    ):
        raise ValueError("Need 80 paired cameras for midpoint selection")
    delta = sorted(
        ranked, key=lambda v: v["final_psnr"] - mac_rows[v["name"]]["final_psnr"]
    )
    return {
        "ranks": {name: i for i, name in enumerate(names, 1)},
        "midpoint": [names[8], names[40]],
        "extremes": [delta[0]["name"], delta[-1]["name"]],
    }


def example_views(study, report, *, partial=False):
    all_views = []
    for record in report["paired"]:
        if record["steps"] != 16000:
            continue
        clip = record["clip"]
        if clip not in CLIPS:
            raise ValueError("Unsupported clip")
        section = record.get("section", 0)
        folder = f"{section:03d}"
        path = study / "comparisons" / ("midpoint" if section else "") / clip
        mac = study / ("midpoint" if section else "mac") / clip / "distant16"
        if (
            partial
            and section
            and not (
                (path / "examples.json").is_file() and (mac / "mlx-replay").is_dir()
            )
        ):
            continue
        models = read_json(path / "examples.json")
        block = study / "results" / clip / "sections" / folder
        published = read_json(block / "verified.json")
        prep = read_json(block / "preparation.json")
        rows = {r["name"]: r for r in read_json(mac / "quality.json")["evaluations"]}
        scored = read_json(block / "split.json")["scored"]
        cuda = read_json(block / "quality.json")["evaluations"]
        expectations = {"cuda": {v["name"]: v for v in cuda}}
        if not (
            models["model_sha256"] == published["files"]["scene.ply"]["sha256"]
            and models["scene_sha256"] == published["scene_sha256"]
            and models["size"] == record["size"] == published["size"]
        ):
            raise ValueError("Comparison model does not match delivered scene")
        ranks, extremes = {}, {}
        sources = [(path, sample) for sample in models["examples"]]
        if section:
            selection = midpoint_selection(rows, cuda)
            ranks = selection["ranks"]
            if [s["name"] for s in models["examples"]] != selection["midpoint"]:
                raise ValueError("Unexpected SSIM rank for midpoint image")
            other = study / "comparisons" / "extremes" / clip
            if not partial or (other / "examples.json").is_file():
                extra = read_json(other / "examples.json")
                if (
                    any(
                        extra.get(k) != models.get(k)
                        for k in (
                            "scene_sha256",
                            "model_sha256",
                            "archive_sha256",
                            "size",
                        )
                    )
                    or [v["name"] for v in extra["examples"]] != selection["extremes"]
                ):
                    raise ValueError("Mismatched PSNR endpoints or models")
                extremes = dict(zip(selection["extremes"], ["min", "max"], strict=True))
                sources.extend(
                    (other, sample)
                    for sample in extra["examples"]
                    if sample["name"] not in selection["midpoint"]
                )
        archive = None
        if "archive_sha256" in models:
            earlier = read_json(study / "previous" / f"rescore-{folder}.json")
            expectations["archive"] = {
                v["name"]: v for v in earlier["archive"]["evaluations"]
            }
            if models["archive_sha256"] != earlier["archive_sha256"]:
                raise ValueError("Incorrect old model")
            archive = read_json(study / "previous" / f"model-{folder}-quality.json")
        for location, sample in sources:
            name = sample["name"]
            row = rows[name]
            if not (
                re.fullmatch(r"[ab]_[a-z]+/frame_[0-9]+\.jpg", name)
                and name in scored
                and "reference" in sample
                and expectations.keys() <= sample.keys()
                and sample["capture"] == row["capture"]
                and math.isclose(
                    sample["valid_pixel_fraction"],
                    row["valid_pixel_fraction"],
                    abs_tol=1.0e-7,
                )
            ):
                raise ValueError("Different camera or mask")
            key = name.replace("/", "-").removesuffix(".jpg")
            item = {
                "clip": clip,
                "section": section,
                "ssim_rank": ranks.get(name),
                "psnr_endpoint": extremes.get(name),
                "view": name.split("/")[0],
                "time": prep["registered_timestamps"][str(sample["capture"])],
                "fraction": sample["valid_pixel_fraction"],
                "mlx": {
                    "image": png(mac / "mlx-replay" / (key + ".png"), models["size"]),
                    "psnr": row["final_psnr"],
                    "ssim": row["final_ssim"],
                },
            }
            if archive:
                item["archive_info"] = select(archive, "device", "steps")
            for kind in ("reference", "cuda", "archive"):
                if kind not in sample:
                    continue
                image = sample[kind]
                if image["file"] != key + "-" + kind + ".png":
                    raise ValueError("Unexpected file name")
                item[kind] = {
                    "image": png(
                        location / image["file"], models["size"], image["sha256"]
                    )
                }
                if kind != "reference":
                    expected = expectations[kind][name]
                    if (
                        abs(image["psnr"] - expected["final_psnr"]) > 0.05
                        or abs(image["ssim"] - expected["final_ssim"]) > 0.001
                    ):
                        raise ValueError("Replayed view disagrees with measured score")
                    item[kind].update(select(image, "psnr", "ssim"))
            all_views.append(item)
    return all_views


def render(report, output, *, examples=(), library=False, links=None):
    """The template contains no remote scripts, fonts, or calls to a service."""
    if report["schema"] != 1:
        raise ValueError("Unsupported measurement schema")
    links = links or {}
    for address in links.values():
        url = urlparse(address)
        if not (
            url.scheme == "https"
            and url.netloc == "drive.google.com"
            and url.path.startswith(("/file/d/", "/drive/folders/"))
        ):
            raise ValueError("Unexpected external link")
    data = dict(
        report,
        examples=list(examples),
        library=library,
        links=links,
        stageLabels=STAGES,
    )
    serialized = json.dumps(
        data, allow_nan=False, ensure_ascii=False, separators=(",", ":")
    ).replace("<", r"\u003c")
    page = Path(__file__).with_suffix(".html").read_text()
    if page.count("__MEASUREMENTS__") != 1:
        raise ValueError("Unexpected report template")
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(".html.partial")
    partial.write_text(page.replace("__MEASUREMENTS__", serialized))
    partial.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--study", type=Path)
    src.add_argument("--from-json", type=Path)
    parser.add_argument("--data-out", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--with-examples", action="store_true")
    parser.add_argument(
        "--library",
        action="store_true",
        help="Include relative links to an adjacent offline route library",
    )
    parser.add_argument(
        "--links",
        type=Path,
        help="Drive links to include in this copy of the report only",
    )
    args = parser.parse_args()
    if args.from_json and (args.partial or args.with_examples):
        parser.error("Private examples and partial collection require --study")
    data = (
        build(args.study, partial=args.partial)
        if args.study
        else read_json(args.from_json)
    )
    if args.data_out:
        put_json(args.data_out, data)
    examples = (
        example_views(args.study, data, partial=args.partial)
        if args.with_examples
        else []
    )
    render(
        data,
        args.output,
        examples=examples,
        library=args.library,
        links=read_json(args.links) if args.links else None,
    )
    print(args.output, len(data["paired"]), "pairs", len(examples), "views")


if __name__ == "__main__":
    main()
