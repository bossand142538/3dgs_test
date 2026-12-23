"""Compact measured image counts and clocks for a Studio model's info panel.

Only scalar measurements leave the job directory. In particular a split may contain
absolute paths, capture names, or masks, none of which belong in the HTML report.
"""

import argparse
import json
import math
import re
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile


def read_record(path):
    try:
        data = json.loads(path.read_text())
        return data if isinstance(data, dict) else {}
    except FileNotFoundError:
        return {}


def _number(value):
    return type(value) in (float, int) and math.isfinite(value) and value >= 0


def _length(value):
    return len(value) if isinstance(value, list) else None


def image_counts(split, **extra):
    values = {
        "totalViews": split.get("total_registered_views", extra.pop("projected", None)),
        "trainViews": split.get("train_views"),
        "withheldViews": split.get(
            "total_withheld_views", _length(split.get("withheld"))
        ),
        "withheldCaptures": _length(split.get("holdout_capture_indices")),
        "scoredViews": split.get("scored_views", _length(split.get("evaluations"))),
        "maskedViews": _length(split.get("fully_masked_views")),
        **extra,
    }
    return {k: v for k, v in values.items() if type(v) is int and v >= 0}


def _stages(values):
    return [
        {"id": key, "seconds": round(value, 3)}
        for key, value in values.items()
        if re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", key) and _number(value)
    ]


def _stereo_device(matcher):
    if not isinstance(matcher, dict):
        return None
    if matcher.get("device") == "cpu" and not matcher.get("gpu_pairs"):
        return "CPU"
    if matcher.get("gpu_pairs"):
        return {"cuda": "CUDA + CPU", "metal": "Metal + CPU"}.get(matcher.get("device"))
    return None


def _annotate(report, devices):
    for stage in report["stages"] + report["details"]:
        if device := devices.get(stage["id"]):
            stage["device"] = device


def _accelerators(prep, result):
    """Summarize observed devices, keeping requests and stale cache metadata out."""
    devices = {}
    phases = {}
    if result.get("cuda") and result.get("device"):
        devices.update(
            train="CUDA", train_loop="CUDA", evaluate="CUDA", render="CUDA + CPU",
            reframe="CUDA + CPU",
        )
    decode = result.get("acceleration", {}).get("decoding", {})
    if decode.get("method") == "opencv_cuda_lanczos" and not decode.get("fallback"):
        devices["load"] = "CUDA + CPU"
    if prep.get("reused_calibration"):
        return devices, phases
    names = {
        "cuda": "CUDA",
        "cpu": "CPU",
        "cpu+cuda": "CUDA + CPU",
        "mixed_cuda_cpu": "CUDA + CPU",
        "metal": "Metal",
        "NVDEC": "NVDEC",
    }
    profile = prep.get("gpu_profile", {})
    projection = profile.get("projection", [])
    if isinstance(projection, dict):
        projection = [projection]
    selected = {item.get("selected") for item in projection}
    if "cuda_triton" in selected:
        devices["projection"] = "CUDA + CPU"
    elif selected == {"opencv_cpu"}:
        devices["projection"] = "CPU"
    devices.update(
        decode=names.get(prep.get("video_decoder")),
        person_masks=names.get(prep.get("mask_device")),
        mapping=names.get(prep.get("mapping_device")),
        incremental_cpu="CPU",
    )
    masks = profile.get("segmentation", {})
    if masks.get("pipeline") and prep.get("mask_device") == "cuda":
        devices["person_masks"] = "CUDA + CPU"
    for key, value in profile.get("sift", {}).items():
        devices[key] = names.get(value.get("backend"))
    for key in ("stereo", "stereo_seeds"):
        devices[key] = _stereo_device(prep.get("stereo_matcher"))
    for run in profile.get("mapping_runs", []):
        if run.get("error") or run.get("accepted") is False:
            continue
        audit, custom = run.get("audit", {}), run.get("pose", {})
        clocks = dict(audit.get("stage_seconds", {}))
        for key, native in (
            ("pose_position", "global_positioning"),
            ("pose_adjustment", "bundle_adjustment"),
        ):
            observed = audit.get(native, {}).get("observed_backend")
            if observed in names:
                devices[key] = names[observed]
        for item in custom.get("components", []):
            for phase, duration in [
                ("pose_position", "positioning_total_seconds"),
                ("pose_adjustment", "adjust_seconds"),
                ("pose_retriangulation", "retriangulate_seconds"),
            ]:
                if _number(item.get(duration)):
                    clocks[phase] = clocks.get(phase, 0) + item[duration]
            if item.get("positioning", {}).get("device", "").startswith("cuda"):
                devices["pose_position"] = "CUDA + CPU"
        if custom.get("bundle"):
            devices["pose_adjustment"] = "CUDA + CPU"
        for key, value in clocks.items():
            if _number(value):
                phases[key] = phases.get(key, 0) + value
    return devices, phases


def mac_processing(work):
    """Read just the split from the final training pass, not a sum across resolutions."""
    work = Path(work)
    clock = read_record(work / "timings.json")
    split = next(
        (
            data
            for name in (
                "detail/split",
                "training/split",
                "detail/quality",
                "training/quality",
            )
            if (data := read_record(work / f"{name}.json"))
        ),
        {},
    )
    sampling = read_record(work / "sampling.json")
    selection = read_record(work / "selection.json")
    counts = image_counts(
        split,
        candidateCaptures=sampling.get("sampled"),
        sampledCaptures=clock.get("sampled", sampling.get("selected")),
        registeredCaptures=clock.get("registered"),
        testViews=selection.get("test", {}).get("rgb_views"),
    )
    stages = _stages(
        {
            "prepare": clock.get("prepareSeconds"),
            "train": clock.get("trainingSeconds"),
            "refine": clock.get("refinementAndEvaluationSeconds"),
            "export": clock.get("exportSeconds"),
        }
    )
    details = _stages(clock.get("subprocessSecondsIncludingOverlap", {}))
    result = {
        "source": "mac",
        "counts": counts,
        "stages": stages,
        "details": details,
        "overlap": bool(details),
    }
    if _number(clock.get("totalSeconds")):
        result["elapsedSeconds"] = clock["totalSeconds"]
    if sampling.get("paired"):
        result["camera"] = "x4"
    stereo = _stereo_device(read_record(work / "stereo/metrics.json").get("matcher"))
    _annotate(result, {"stereo": stereo, "stereo_seeds": stereo})
    return result


def colab_processing(prep, result, timing=None):
    """Prefer the caller's section clock. Raw preparation substeps may overlap."""
    timing = timing or {}
    counts = image_counts(
        result,
        sampledCaptures=prep.get("sampled_captures"),
        registeredCaptures=prep.get("registered_captures"),
        projected=prep.get("projected_views"),
    )
    stages = timing.get("stage_seconds") or timing.get("seconds") or {}
    if not isinstance(stages, dict):
        stages = {}
    finer = dict(prep.get("stage_seconds", {}))
    if "decode" in finer and "sharp_selection" in finer:
        finer.pop("decode_and_sharp_selection", None)
    details = {}
    if not stages:
        stages = dict(finer)
        for key in ("load", "training", "export", "evaluate", "render"):
            if _number(result.get(f"{key}_seconds")):
                stages["train_loop" if key == "training" else key] = result[
                    f"{key}_seconds"
                ]
    elif "prepare" in stages:
        details.update(finer)
    if "train" in stages and "render" not in stages:
        details["train_loop"] = result.get("training_seconds")
    devices, phases = _accelerators(prep, result)
    details.update(phases)
    report = {
        "source": "colab",
        "counts": counts,
        "stages": _stages(stages),
        "details": _stages(details),
        "overlap": bool(timing.get("overlap", bool(details) or not timing)),
    }
    if prep.get("input_kind") in ("perspective", "x4"):
        report["camera"] = prep["input_kind"]
    geometry = result.get("camera_geometry")
    if report.get("camera") == "x4" and isinstance(geometry, dict):
        near = geometry.get("near_plane")
        minimum = geometry.get("optical_depth_min")
        if _number(near) and _number(minimum) and 0 < near < minimum:
            # Optional inspection mode. Never alter training or the reported scores.
            report["viewerNearLimit"] = min(near * 4, minimum)
    if _number(timing.get("elapsed_seconds")):
        report["elapsedSeconds"] = timing["elapsed_seconds"]
    for key in ("input", "setup"):
        if _number(timing.get(f"{key}_seconds")):
            report[f"{key}Seconds"] = timing[f"{key}_seconds"]
    if "train" in stages and "render" not in stages and result.get("preview"):
        report["combinedPreview"] = True
    if isinstance(result.get("device"), str):
        report["device"] = result["device"][:80]
    if _number(prep.get("seconds")):
        report["clipSeconds"] = prep["seconds"]
    _annotate(report, devices)
    return report


def benchmark_processing(prep, run, quality, timings):
    """The shared feature preparation and independent benchmark runs have no single wall clock."""
    return {
        "source": "benchmark",
        "camera": "x4",
        "counts": image_counts(
            quality,
            sampledCaptures=prep["count"],
            registeredCaptures=run["captures"],
        ),
        "stages": _stages(
            {
                "shared_preparation": prep["seconds"],
                "mapping": run["seconds"],
                **timings,
            }
        ),
        "details": _stages(prep["stages"]),
        "overlap": True,
    }


def update_viewer(path, processing, *, template=None):
    """Update the small scene object without re-encoding the SPZ/PLY or any thumbnails.

    An optional current viewer-template.html replaces an old viewer shell. The
    byte copy covers embedded model chunks too, even if a PLY is several GiB.
    """
    path = Path(path)
    marker = b'<script type="application/json" id="embedded-scene">'
    with path.open("rb") as src:
        head = src.read(256 * 1024)
        start = head.index(marker) + len(marker)
        match = re.match(rb'\s*\{\s*"scene"\s*:\s*', head[start:])
        if not match:
            raise ValueError("Missing Studio scene metadata")
        scene_start = start + match.end()
        text = head[scene_start:].decode("utf-8", errors="ignore")
        scene, offset = json.JSONDecoder().raw_decode(text)
        scene_end = scene_start + len(text[:offset].encode())
        scene["processing"] = processing
        encoded = (
            json.dumps(scene, allow_nan=False, separators=(",", ":"))
            .replace("<", r"\u003c")
            .encode()
        )
        prefix = head[:start]
        suffix = b""
        end = src.seek(0, 2)
        if template is not None:
            prefix, suffix = Path(template).read_bytes().split(b"__COLAB_SCENE_JSON__")
            src.seek(max(0, end - 16 * 1024 * 1024))
            tail = src.read()
            boundary = tail.find(b'</script>\n<script type="text/plain">')
            if boundary < 0:
                raise ValueError("Unknown Studio viewer template")
            end = end - len(tail) + boundary
        if end <= scene_end:
            raise ValueError("Incomplete Studio viewer")
        with NamedTemporaryFile(
            dir=path.parent, suffix=".partial", delete=False
        ) as output:
            tmp = Path(output.name)
            try:
                output.write(prefix + head[start:scene_start] + encoded)
                src.seek(scene_end)
                if not suffix:
                    shutil.copyfileobj(src, output, length=2**20)
                else:
                    while src.tell() < end:
                        chunk = src.read(min(end - src.tell(), 2**20))
                        if not chunk:
                            raise ValueError("Incomplete Studio model")
                        output.write(chunk)
                    output.write(suffix)
                output.close()
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    print(json.dumps(mac_processing(args.work), allow_nan=False))
