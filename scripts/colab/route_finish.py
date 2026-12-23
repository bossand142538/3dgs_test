"""Assemble a verified route movie and report without re-encoding overlaps."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import tempfile
import time
from collections import Counter
from pathlib import Path

from large_job import copy_checked, digest, put_json, read_json
from route_index import write_route

SECTION = re.compile(r"[0-9]{3,6}(?:[-_][a-zA-Z0-9]+)*")
POST = {
    "process_overhead",
    "load",
    "train",
    "evaluate",
    "export",
    "render",
    "viewer",
    "save_model",
    "save_viewer",
    "reframe",
    "save_reframe",
}


def occupied_seconds(intervals):
    """Union of measured time intervals. Count simultaneous work only once."""
    last = None
    total = 0.0
    for a, b in sorted(intervals):
        if not (math.isfinite(a) and math.isfinite(b) and 0 <= a <= b):
            raise ValueError("Invalid processing interval")
        left = a if last is None else max(a, last)
        total += max(0, b - left)
        last = max(left, b)
    return round(total, 3)


def intervals(row):
    yield row["ready"]["started"], row["ready"]["finished"]
    yield row["trained"]["started"], row["trained"]["finished"]
    # A benchmark model can be published after a separate quality audit.
    # Attribute only the observed transfer, packing and viewer-generation work.
    output_time = sum(
        stage["seconds"]
        for stage in row["processing"]["stages"]
        if stage["id"] in ("save_model", "viewer", "save_viewer")
    )
    yield row["published"] - output_time, row["published"]
    if "reframe" in row:
        yield row["reframe"]["started"], row["reframe"]["finished"]


def summarize(source, records, *, allow_partial=False):
    """Count the core once per time, but count every actual training image use."""
    if not records:
        raise ValueError("No verified sections")
    groups, core, names = set(), set(), set()
    stages, counts = Counter(), Counter()
    weighted, splats = Counter(), 0
    for row in records:
        group = row["index"]
        if (
            row["id"] in names
            or not SECTION.fullmatch(row["id"])
            or row["source_sha256"] != source["source_sha256"]
        ):
            raise ValueError("Inconsistent section identity")
        ids = row["core_indices"]
        if group < 0 or group >= len(source["windows"]):
            raise ValueError("Invalid camera window")
        window = source["windows"][group]
        if (
            window[0] != group
            or not ids
            or len(set(ids)) != len(ids)
            or min(ids) < window[1]
            or max(ids) > window[2]
            or core.intersection(ids)
        ):
            raise ValueError("Duplicated or misplaced camera times")
        core.update(ids)
        names.add(row["id"])
        measured = row["processing"]
        images = measured["counts"]
        if not (
            0 < images["scoredViews"] <= images["withheldViews"] < images["totalViews"]
            and 0
            < images["trainViews"]
            <= images["totalViews"] - images["withheldViews"]
        ):
            raise ValueError("Inconsistent training and test image counts")
        counts.update(images)
        for stage in measured["stages"]:
            if not math.isfinite(stage["seconds"]) or stage["seconds"] < 0:
                raise ValueError("Invalid stage duration")
            if group not in groups or stage["id"] in POST:
                stages[stage["id"]] += stage["seconds"]
        groups.add(group)
        splats += row["gaussians"]
        for metric in ("final_psnr", "final_ssim"):
            value = row["metrics"][metric]
            if not math.isfinite(value):
                raise ValueError("Invalid photometric metric")
            weighted[metric] += value * measured["counts"]["scoredViews"]
    expected = source["windows"][-1][2]
    if (not allow_partial and groups != set(range(source["count"]))) or counts[
        "scoredViews"
    ] < 1:
        raise ValueError("Route is missing one or more windows or image evaluations")
    return {
        "registered_captures": len(core),
        "expected_captures": expected,
        "missing_indices": sorted(set(range(1, expected + 1)) - core),
        "stage_seconds": {k: round(v, 3) for k, v in stages.items()},
        "metrics": {k: v / counts["scoredViews"] for k, v in weighted.items()},
        "train_views": counts["trainViews"],
        "total_views": counts["totalViews"],
        "withheld_views": counts["withheldViews"],
        "scored_views": counts["scoredViews"],
        "gaussian_count": splats,
        "scope": (
            "Exposure coverage counts each core time once. Image counts and mean "
            "test metrics include the overlap actually used by each local model. "
            "Stage sums can overlap each other and include work on different windows."
        ),
    }


def movie(inputs, destination):
    """Concatenate 24 fps H.264 segments and check packet counts against training reports."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        scratch = Path(tmp)
        for i, (path, frames) in enumerate(inputs):
            if not path.is_file() or frames < 1:
                raise ValueError("Missing video segment")
            (scratch / f"{i:06d}.mp4").symlink_to(path.resolve())
        (scratch / "inputs.txt").write_text(
            "".join(f"file {i:06d}.mp4\n" for i in range(len(inputs)))
        )
        out = scratch / "preview.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-f",
                "concat",
                "-safe",
                "1",
                "-i",
                str(scratch / "inputs.txt"),
                "-map",
                "0:v",
                "-c:v",
                "copy",
                "-movflags",
                "+faststart",
                str(out),
            ],
            check=True,
        )
        data = json.loads(
            subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-count_packets",
                    "-show_entries",
                    "stream=codec_name,width,height,duration,nb_read_packets",
                    "-of",
                    "json",
                    str(out),
                ]
            )
        )["streams"][0]
        count = sum(v for _, v in inputs)
        if (
            int(data["nb_read_packets"]) != count
            or data["codec_name"] != "h264"
            or abs(float(data["duration"]) - count / 24) > 0.05
        ):
            raise ValueError(
                "Concatenated route movie has incorrect duration or frame count"
            )
        out.replace(destination)
        return {
            **data,
            "sha256": digest(destination),
            "bytes": destination.stat().st_size,
        }


def alternate(folder, current, *, verify=True, offline=False):
    """Check an optional detail viewer. Its scores never enter the current rollup."""
    marker = folder / "verified.json"
    if not marker.is_file():
        return None
    if folder.is_symlink() or marker.is_symlink():
        raise ValueError("Untrusted alternate directory")
    detail = read_json(marker)
    if not (
        detail["id"] == current["id"]
        and detail["source_sha256"] == current["source_sha256"]
        and detail["current_sha256"] == current["files"]["scene.ply"]["sha256"]
        and detail["processing"]["archive"] is True
        and detail["processing"]["counts"]["scoredViews"]
        == current["processing"]["counts"]["scoredViews"]
    ):
        raise ValueError("Mismatched archived model")
    expected = (
        ("viewer.html",)
        if offline
        else ("viewer.html", "viewer-stream.html", "scene.spz")
    )
    for name in expected:
        file = folder / name
        spec = detail["files"][name]
        if (
            file.is_symlink()
            or file.stat().st_size != spec["size"]
            or (verify and digest(file) != spec["sha256"])
        ):
            raise ValueError(f"Invalid alternate viewer {file}")
    return detail


def finish(
    work,
    output,
    *,
    started=None,
    setup_seconds=None,
    input_seconds=None,
    drive_url=None,
    wall_start=None,
    verify=False,
):
    source = read_json(output / "source.json")
    if source != read_json(work / "source.json"):
        raise ValueError("Wrong work directory for this route")
    records, clips, alternatives = [], [], {}
    for window in source["windows"]:
        ready = read_json(work / "ready" / f"{window[0]:03d}.json")
        for name in ready["ids"]:
            if not SECTION.fullmatch(name):
                raise ValueError("Unexpected section name")
            target = output / "sections" / name
            record = read_json(target / "verified.json")
            if record["id"] != name or record["index"] != window[0]:
                raise ValueError("Unexpected section manifest")
            for key, meta in record["files"].items():
                file = target / key
                if (
                    Path(key).name != key
                    or file.is_symlink()
                    or file.stat().st_size != meta["size"]
                    or (verify and digest(file) != meta["sha256"])
                ):
                    raise ValueError(f"Integrity check failed for {file}")
            records.append(record)
            detail = alternate(target / "detail", record, verify=verify)
            if detail:
                alternatives[name] = detail
    records.sort(key=lambda row: (row["core_range"][0], row["preview_range"][0]))
    summary = summarize(source, records)
    for row in records:
        name = row["id"]
        target = output / "sections" / name
        local = work / "blocks" / name / "result"
        if not (local / "preview.mp4").is_file():
            local = target
        video = local / "preview.mp4"
        if digest(video) != row["files"]["preview.mp4"]["sha256"]:
            raise ValueError("Preview does not match the published model")
        clips.append((video, read_json(local / "quality.json")["preview"]["frames"]))
    start = time.time()
    summary["movie"] = movie(clips, work / "preview.mp4")
    copy_checked(work / "preview.mp4", output / "preview.mp4")
    now = time.time()
    summary["stage_seconds"]["assemble_video"] = round(now - start, 3)
    first = min(row["ready"]["started"] for row in records)
    begin = min(first, started) if started is not None else first
    elapsed = now - begin
    setup = float(
        os.getenv("SPLAT_SETUP_SECONDS", "0")
        if setup_seconds is None
        else setup_seconds
    )
    transfer = float(
        os.getenv("SPLAT_INPUT_SECONDS", "0")
        if input_seconds is None
        else input_seconds
    )
    summary.update(
        setup_seconds=setup,
        input_seconds=transfer,
        active_seconds=occupied_seconds(
            [(start, now), *(span for row in records for span in intervals(row))]
        ),
        run_seconds=round(elapsed, 3),
        wall_seconds=round(
            now - wall_start if wall_start is not None else elapsed + setup + transfer,
            3,
        ),
        processing_started=begin,
        finished=now,
        time_scope="Wall includes the queue and retries. Active counts model work, publication and assembly, excluding overlaps, setup and initial copy.",
    )
    report = {
        "source": source,
        "sections": records,
        "summary": summary,
        "video": "preview.mp4",
        "drive_url": drive_url,
    }
    if alternatives:
        report["alternatives"] = alternatives
    put_json(work / "report.json", report)
    copy_checked(work / "report.json", output / "report.json")
    write_route(output, report)
    status = {
        "state": "complete",
        "stage": "complete",
        "summary": summary,
        "metrics": summary["metrics"],
        "gaussian_count": summary["gaussian_count"],
        "gpu": records[0]["processing"].get("device"),
        "sections": len(records),
    }
    put_json(output / "status.json", status)
    print("Verified route", status, flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    for key in ("started", "setup-seconds", "input-seconds", "wall-start"):
        parser.add_argument("--" + key, type=float)
    parser.add_argument("--drive-url")
    parser.add_argument("--verify", action="store_true")
    finish(**vars(parser.parse_args()))
