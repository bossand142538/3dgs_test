"""Run one Studio video on NVIDIA scratch storage and publish a verified Drive scene."""

import argparse
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

from large_job import copy_checked, digest, put_json

HERE = Path(__file__).resolve().parent
SIZES = (512, 704, 768, 960, 1152, 1280, 1600)
# Long edge, steps, X4 rate and capture cap, perspective rate and cap.
PRESETS = {
    "quick": (512, 1200, (3, 36), (4, 48)),
    "balanced": (768, 5000, (3, 180), (5, 480)),
    "quality": (1152, 16000, (4, 320), (6, 800)),
}


@dataclass(frozen=True)
class Plan:
    preset: str
    input_kind: str
    start_seconds: float
    duration_seconds: float
    fps: float
    limit: int
    view_size: int
    steps: int
    projection: str = "auto"
    ba_device: str = "auto"
    # Studio chooses the registered model first, then runs stereo on the actual
    # holdout split. A windowed worker would reserve different capture indices.
    stereo_stride: int = 0


def make_plan(info, preset, start=0, duration=0, fps=None, size=None):
    streams = info["streams"]
    if len(streams) not in (1, 2):
        raise ValueError(
            "Select a single video stream or an original dual-lens X4 INSV."
        )
    rig = len(streams) == 2
    stream = streams[0]
    length = float(stream.get("duration") or info.get("format", {}).get("duration", 0))
    if (
        not all(math.isfinite(x) and x >= 0 for x in (length, start, duration))
        or start >= length
    ):
        raise ValueError(
            "Select a start time within the video and a non-negative duration."
        )
    if (fps is not None and not 1 <= fps <= 8) or (
        size is not None and size not in SIZES
    ):
        raise ValueError("Use 1–8 FPS and a supported training resolution.")
    span = min(duration or length, length - start)
    if preset == "quick":
        span = min(12.0, span)
    try:
        native = float(Fraction(stream.get("avg_frame_rate", "0")))
    except (ZeroDivisionError, ValueError):
        native = 0
    if rig and native <= 0:
        raise ValueError("Missing X4 frame rate.")
    if preset == "route":
        if not rig or start or duration:
            raise ValueError("Route mode requires a full dual-lens X4 recording.")
        rate = fps or 2
        if int(rate) != rate or rate > native / 2 or span * rate < 13:
            raise ValueError("Use an integer rate with at least 13 X4 capture times.")
        return Plan(
            preset,
            "x4",
            0,
            span,
            int(rate),
            math.ceil(span * rate),
            size or 960,
            16000,
            stereo_stride=4,
        )
    edge, steps, x4, perspective = PRESETS[preset]
    rate, cap = x4 if rig else perspective
    rate = min(fps or rate, cap / span)
    if native > 0:
        rate = min(rate, native / 2 if rig else native)
    limit = min(cap, math.ceil(rate * span - 1e-9))
    if limit < (6 if rig else 4):
        raise ValueError(
            "Too few samples for camera registration. Select a longer interval or higher FPS."
        )
    return Plan(
        preset,
        "x4" if rig else "perspective",
        start,
        span,
        rate,
        limit,
        size or edge,
        steps,
    )


def probe(source):
    if source.suffix.lower() == ".insv":
        from prepare import probe as probe_x4

        return probe_x4(source)
    if source.suffix.lower() not in (".mp4", ".m4v", ".mov", ".mkv", ".webm"):
        raise ValueError("Select an MP4, MOV, M4V, MKV, WebM or X4 INSV video.")
    data = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-protocol_whitelist",
                "file",
                "-format_whitelist",
                "mov,matroska,webm",
                "-select_streams",
                "V",
                "-show_streams",
                "-show_format",
                "-of",
                "json",
                str(source),
            ]
        )
    )
    if len(data["streams"]) != 1:
        raise ValueError("Expected a single perspective video stream.")
    return data


def prepare_x4(source, work, info, plan, device, threads):
    from gpu_prepare import gpu_window
    from x4.calibration import lens_parameters

    bounds = (0, 1, plan.limit, 1, plan.limit)
    row = gpu_window(
        source, work, bounds, info, lens_parameters(source), plan, device, threads
    )
    if not row["blocks"]:
        raise ValueError(
            "Could not register six connected X4 captures. Choose a moving, textured interval."
        )
    # Disconnected reconstructions have incompatible coordinate systems. Never
    # combine them into one scene; report how much of the sample was retained.
    block = max(
        row["blocks"],
        key=lambda b: (len(b["capture_indices"]), -b["reprojection_error_px"]),
    )
    (work / block["path"]).rename(work / "colmap")
    return {
        "sampled_captures": len(row["sampled_core_indices"]),
        "registered_captures": len(block["capture_indices"]),
        "projected_views": block["projected_views"],
        "sparse_points": block["sparse_points"],
        "reprojection_error_px": block["reprojection_error_px"],
        "video_decoder": row["decoder"],
        "sfm_device": row["sfm_device"],
        "mask_device": row["mask_device"],
        "mapping_device": row["mapping_device"],
        "stage_seconds": row["stage_seconds"],
        "gpu_profile": row["gpu_profile"],
        "registered_timestamps": block["timestamps"],
        "component_count": len(row["blocks"]),
    }


def prepare_scene(source, work, info, plan):
    import pycolmap as pc
    from large_prepare import window_resources
    from prepare import X4, run
    from studio_perspective import prepare_perspective

    marker = work / "preparation.json"
    if marker.is_file():
        print(
            "Reusing local registered views for this recording and settings", flush=True
        )
        return json.loads(marker.read_text())

    # Isolate interrupted COLMAP databases. Only publish a fully prepared dataset.
    with TemporaryDirectory(dir=work, prefix="prepare-") as tmp:
        scratch = Path(tmp)
        with window_resources("cuda", 12) as (device, threads):
            if plan.input_kind == "x4":
                prep = prepare_x4(source, scratch, info, plan, device, threads)
            else:
                prep = prepare_perspective(
                    source, scratch, info["streams"][0], plan, device, threads
                )

            model = pc.Reconstruction(scratch / "colmap/sparse")
            if (
                model.num_reg_images() != prep["projected_views"]
                or model.num_points3D() < 32
            ):
                raise ValueError("The projected camera model is incomplete.")
            if plan.preset != "quick":
                cam = next(iter(model.cameras.values()))
                scale = 384 / max(cam.width, cam.height)
                start = time.monotonic()
                run(
                    X4 / "stereo_seeds.py",
                    "--work",
                    scratch,
                    "--size",
                    round(cam.width * scale),
                    "--height",
                    round(cam.height * scale),
                    "--stride",
                    3 if plan.preset == "quality" else 5,
                    "--workers",
                    min(4, threads),
                )
                prep["stage_seconds"]["stereo_seeds"] = round(
                    time.monotonic() - start, 3
                )
        if (scratch / "stereo/metrics.json").exists():
            stats = json.loads((scratch / "stereo/metrics.json").read_text())
            prep["stereo_matcher"] = stats.get("matcher", {})
        prep.update(
            source=source.name,
            input_bytes=source.stat().st_size,
            input_kind=plan.input_kind,
            sample_fps=plan.fps,
            start_seconds=plan.start_seconds,
            seconds=plan.duration_seconds,
            pycolmap=pc.__version__,
            stereo_seeds=(scratch / "stereo/seeds.npz").is_file(),
        )
        for name in ("colmap", "stereo"):
            if (work / name).exists():
                (work / name).rename(scratch / ("interrupted-" + name))
            if (scratch / name).exists():
                (scratch / name).rename(work / name)
        put_json(marker, prep)
    return prep


def video_hash(source):
    """Reuse this invocation's in-memory copy receipt only while the file is unchanged."""
    from route_prepare import stat_key

    before = stat_key(source)
    if receipt := os.getenv("SPLAT_STAGED_INPUT"):
        staged = json.loads(receipt)
        if (
            staged.get("name") != source.name
            or staged.get("stat") != before
            or not re.fullmatch("[0-9a-f]{64}", staged.get("sha256", ""))
        ):
            raise ValueError(
                "Staged video changed. Start a new job with the original file."
            )
        return staged["sha256"]
    value = digest(source)
    if stat_key(source) != before:
        raise ValueError("Source changed while reading the video")
    return value


def reserve_run(source, work, drive, plan):
    """A retry must point at the same local data and identical choices."""
    identity = {
        "version": 1,
        "source": source.name,
        "source_sha256": video_hash(source),
        "settings": asdict(plan),
    }
    for root in (work, drive):
        root.mkdir(exist_ok=True, parents=True)
        tag = root / "studio-run.json"
        if tag.exists():
            if json.loads(tag.read_text()) != identity:
                raise ValueError(
                    f"Different Studio input or settings in {root}. Start a new job."
                )
        elif any(p.name not in ("setup.log", "studio.log") for p in root.iterdir()):
            raise ValueError(f"Select a new, empty Studio directory for {root}.")
    for root in (work, drive):
        put_json(root / "studio-run.json", identity)
    return identity


def run_route(source, work, drive, plan, started):
    """Allow CPU/decoder work on the next window to overlap the current GPU fit."""
    from route_finish import finish

    # A retry covers both producer and consumer. Discard only error markers
    # for pending windows so a previous interruption cannot skip new output.
    for marker in (work / "errors").glob("[0-9][0-9][0-9]*.json"):
        if not (work / "ready" / marker.name).exists():
            marker.unlink()
    args = [
        "--source",
        source,
        "--work",
        work,
        "--output",
        drive,
        "--size",
        str(plan.view_size),
    ]
    fps = int(plan.fps)
    commands = [
        [
            sys.executable,
            "-u",
            HERE / "route_prepare.py",
            *args,
            "--fps",
            str(fps),
            "--seconds",
            str(min(80, 160 // fps)),
            "--padding",
            str(min(8, 16 // fps)),
            "--reserved",
        ],
        [
            sys.executable,
            "-u",
            HERE / "route_train.py",
            *args,
            "--steps",
            str(plan.steps),
            "--distant",
            "--checkpoint-every",
            "8000",
        ],
    ]

    def stop(_signum, _frame):
        # The launcher stops the Studio process group. The two worker groups
        # have independent children such as ffmpeg, so unwind and stop both.
        raise SystemExit("Route interrupted")

    workers = []
    previous = signal.signal(signal.SIGTERM, stop)
    try:
        for cmd in commands:
            workers.append(subprocess.Popen(cmd, start_new_session=True))
        while workers:
            for worker in workers.copy():
                if worker.poll() is not None:
                    workers.remove(worker)
                    if worker.returncode:
                        raise subprocess.CalledProcessError(
                            worker.returncode, worker.args
                        )
            if workers:
                time.sleep(1)
    finally:
        signal.signal(signal.SIGTERM, previous)
        for worker in workers:
            try:
                os.killpg(worker.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        for worker in workers:
            try:
                worker.wait(timeout=3)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(worker.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                worker.wait()
    wall = os.getenv("SPLAT_WALL_START")
    return finish(
        work, drive, started=started, wall_start=float(wall) if wall else None
    )


def train_and_publish(source, work, drive, plan, prep, stage):
    out = work / "result"
    out.mkdir(exist_ok=True)
    args = [
        sys.executable,
        "-u",
        HERE / "train.py",
        "--studio",
        "--data",
        work / "colmap",
        "--out",
        out,
        "--size",
        str(plan.view_size),
        "--steps",
        str(plan.steps),
        "--eval-count",
        "80" if plan.input_kind == "x4" else "24",
        "--capture-fps",
        str(plan.fps),
        "--checkpoint-dir",
        work / "checkpoints",
        "--checkpoint-every",
        "1000",
    ]
    if prep["stereo_seeds"]:
        args.extend(["--seeds", work / "stereo/seeds.npz"])
    stage("train", subprocess.run, args, check=True)
    quality = json.loads((out / "quality.json").read_text())
    if (
        quality["gaussian_count"] <= 0
        or not quality["scored_views"]
        or not all(math.isfinite(n) for n in quality["metrics"].values())
    ):
        raise ValueError("Incomplete model or held-out evaluation.")

    def upload(files):
        sizes = {}
        for name in files:
            if (out / name).stat().st_size < 1:
                raise OSError(f"Empty output {name}")
            copy_checked(out / name, drive / name)
            sizes[name] = (drive / name).stat().st_size
        return sizes

    # Preserve the trained scene even if a later codec or viewer build fails.
    files = ["scene.ply", "split.json", "quality.json", "preview.mp4"]
    files.extend(row["comparison"] for row in quality["evaluations"])
    sizes = stage("save_model", upload, files)
    from publish import publish

    stage("viewer", publish, source, work, out, plan.view_size, plan.steps)
    viewers = ["scene.spz"] if (out / "scene.spz").is_file() else []
    sizes.update(
        stage("save_viewer", upload, [*viewers, "viewer-stream.html", "viewer.html"])
    )
    return quality, sizes


def execute(source, work, drive, **options):
    started = time.time()
    source, work, drive = source.resolve(), work.resolve(), drive.resolve()
    if work == drive or work in drive.parents or drive in work.parents:
        raise ValueError("Use separate local work and Drive output directories.")
    info = probe(source)
    plan = make_plan(info, **options)
    reserve_run(source, work, drive, plan)
    print(
        f"{source.name}: {plan.input_kind}, {plan.duration_seconds:.2f}s from "
        f"{plan.start_seconds:.2f}s, {plan.fps:.3f} fps, up to {plan.limit} captures, "
        f"{plan.view_size}px, {plan.steps:,} steps",
        flush=True,
    )
    if plan.fps < 1:
        print(
            "Capture budget yields less than 1 FPS. A shorter interval can improve overlap.",
            flush=True,
        )
    report = {"state": "running", "seconds": {}, "settings": asdict(plan)}
    status = drive / "status.json"

    def stage(name, fn, *args, **kwargs):
        report["stage"] = name
        put_json(status, report)
        print(f"Starting {name}", flush=True)
        started = time.monotonic()
        try:
            return fn(*args, **kwargs)
        finally:
            report["seconds"][name] = round(time.monotonic() - started, 3)
            print(f"{name}: {report['seconds'][name]}s", flush=True)
            if name in ("train", "save_model", "viewer", "save_viewer"):
                write_clock()

    def write_clock():
        clock = dict(
            report,
            elapsed_seconds=round(time.time() - started, 3),
            setup_seconds=float(os.getenv("SPLAT_SETUP_SECONDS", "0")),
            input_seconds=float(os.getenv("SPLAT_INPUT_SECONDS", "0")),
        )
        put_json(work / "timing.json", clock)

    try:
        if plan.preset == "route":
            report["stage"] = "route"
            put_json(status, report)
            return run_route(source, work, drive, plan, started)
        prep = stage("prepare", prepare_scene, source, work, info, plan)
        copy_checked(work / "preparation.json", drive / "preparation.json")
        if (work / "stereo/metrics.json").is_file():
            copy_checked(work / "stereo/metrics.json", drive / "stereo.json")
        print(
            f"Registered {prep['registered_captures']}/{prep['sampled_captures']} captures, "
            f"{prep['reprojection_error_px']:.3f}px mean reprojection error",
            flush=True,
        )
        if prep["registered_captures"] < 0.8 * prep["sampled_captures"]:
            print(
                "Partial reconstruction: fewer than 80% of samples are in the largest model.",
                flush=True,
            )
        quality, sizes = train_and_publish(source, work, drive, plan, prep, stage)
        report.update(
            state="complete",
            stage="complete",
            metrics=quality["metrics"],
            gpu=quality["device"],
            gaussian_count=quality["gaussian_count"],
            artifacts=sizes,
        )
        write_clock()
        copy_checked(work / "timing.json", drive / "timing.json")
        put_json(status, report)
        print(
            f"Studio completed: {quality['gaussian_count']:,} Gaussians on "
            f"{quality['device']}. {quality['metrics']}",
            flush=True,
        )
    except BaseException as exc:
        report.update(state="error", error=str(exc)[:1200])
        put_json(status, report)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "work"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--output",
        "--drive",
        type=Path,
        required=True,
        dest="drive",
        help="Separate directory for the model and offline viewer",
    )
    parser.add_argument("--preset", choices=[*PRESETS, "route"], default="quick")
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--duration", type=float, default=0.0)
    parser.add_argument("--fps", type=int, choices=range(1, 9))
    parser.add_argument("--size", type=int, choices=SIZES)
    execute(**vars(parser.parse_args()))
