"""Run one long X4 clip on Colab and persist validated, restartable model blocks."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile

from large_job_resources import can_pipeline, direct_final_output, memory_headroom

HERE = Path(__file__).resolve().parent
SOURCE_SHA256 = "4f436ba60a2877dbd74a278d8edc813931126636af5aa279cda321335aed87ca"


def read_json(path):
    return json.loads(path.read_text())


def put_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    partial.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    partial.replace(path)


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            result.update(chunk)
    return result.hexdigest()


def copy_checked(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".partial")
    shutil.copyfile(source, partial)
    if partial.stat().st_size != source.stat().st_size or digest(partial) != digest(
        source
    ):
        raise OSError(f"Incomplete copy of {source.name} to {destination}")
    partial.replace(destination)


def publish_tree(source, target):
    files = sorted(p for p in source.rglob("*") if p.is_file())
    for path in files:
        copy_checked(path, target / path.relative_to(source))
    return {str(p.relative_to(source)): p.stat().st_size for p in files}


def finish_alignment(work, drive):
    """Validate the measured revisit, then publish the audited model transforms."""
    from large_loop import execute

    qa = work / "loop-qa"
    report = execute(work, drive, qa)
    publish_tree(qa, drive / "loop-qa")
    put_json(
        drive / "large_preparation.json", read_json(work / "large_preparation.json")
    )
    return report


def model_report(folder):
    report = read_json(folder / "quality.json")
    required = [
        report["model"],
        report["preview"]["file"],
        "split.json",
        "stage_comparison.json",
    ]
    required.extend(
        str(p.relative_to(folder)) for p in (folder / "comparisons").glob("*.jpg")
    )
    if any((folder / name).stat().st_size <= 0 for name in required):
        raise ValueError(f"Incomplete output in {folder}")
    if (
        len(required) - 4 != report["scored_views"]
        or len(report["evaluations"]) != report["scored_views"]
        or report["gaussian_count"] < 1
    ):
        raise ValueError(f"Invalid evaluation/model in {folder}")
    return report


def publish_model(local, remote):
    """Verify a replacement before moving the earlier trained model to diagnostics."""
    report = model_report(local)
    prior = remote / "verified.json"
    replace = prior.is_file()
    staging = remote.parent.parent / "staging" / remote.name if replace else remote
    sizes = publish_tree(local, staging)
    model_report(staging)
    record = {
        "files": sizes,
        "model_sha256": digest(local / "scene.ply"),
        "metrics": report["metrics"],
    }
    put_json(staging / "verified.json", record)
    if replace:
        previous = read_json(prior)
        archive = remote.parent.parent / "diagnostics" / ("prior-" + remote.name + "-" + previous["model_sha256"][:12])
        archive.parent.mkdir(parents=True, exist_ok=True)
        if archive.exists():
            archive = archive.with_name(archive.name + "-" + uuid.uuid4().hex[:8])
        remote.replace(archive)
        try:
            staging.replace(remote)
        except OSError:
            if not remote.exists():
                archive.replace(remote)
            raise
    return record


def first_view(work, drive, models, name, model_hash):
    from large_first_view import publish_first

    target = drive / "viewer-first-block"
    marker = target / "source-model.json"
    identity = {"block": name, "model_sha256": model_hash}
    ready = marker.is_file() and read_json(marker) == identity and all(
        (target / item).is_file() for item in ("viewer.html", "scene-data.zip")
    )
    if not ready:
        preview = work / "viewer-first-block"
        publish_first(work, models, name, preview)
        publish_tree(preview, target)
        put_json(marker, identity)
    print("First-block viewer ready", flush=True)


def ordered_windows(
    total, prepare, manifest, overlap, on_start=None, headroom=lambda: True
):
    """Pipeline one camera solve ahead of training on high-memory Colab machines."""
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = None
        if overlap and on_start is not None and headroom():
            pending = pool.submit(prepare, 0, True)
        if on_start is not None:
            on_start()
        for i in range(total):
            if pending is None:
                prepare(i, False)
            else:
                try:
                    pending.result()
                except RuntimeError:
                    # Retry a failed overlapped CUDA solve alone after training releases VRAM.
                    if not overlap:
                        raise
                    overlap = False
                    prepare(i, False)
            index = read_json(manifest)
            pending = (
                pool.submit(prepare, i + 1, True)
                if overlap and i + 1 < total and headroom()
                else None
            )
            yield i, index


def run_job(args):
    work = args.work.resolve()
    drive = args.drive.resolve()
    work.mkdir(parents=True, exist_ok=True)
    drive.mkdir(parents=True, exist_ok=True)
    status = {
        "source": args.source.name,
        "mode": "gpu-first" if args.gpu_first else "balanced",
        "started_utc": datetime.now(timezone.utc).isoformat(),
    }

    def progress(stage, **fields):
        status.update(
            fields, stage=stage, updated_utc=datetime.now(timezone.utc).isoformat()
        )
        put_json(drive / "progress.json", status)
        print(stage, fields, flush=True)

    def run(script, *parameters):
        command = [sys.executable, "-u", str(HERE / script), *map(str, parameters)]
        log = work / (script + ".log")
        tail = deque(maxlen=18)
        with (
            log.open("ab") as writer,
            subprocess.Popen(
                command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
            ) as proc,
        ):
            last_print = 0.0
            for line in proc.stdout:
                writer.write(line)
                message = line.decode(errors="replace").strip()
                if not message:
                    continue
                tail.append(message)
                # Native COLMAP logs contain many thousands of rows per window.
                if time.monotonic() - last_print >= 15 or message.startswith(
                    ("Window ", "Starting ", "Processed ", "step ")
                ):
                    print(message[:520], flush=True)
                    last_print = time.monotonic()
            code = proc.wait()
        if code:
            raise RuntimeError(f"{script} exited {code}\n" + "\n".join(tail))

    models = work / "models"
    try:
        progress("verify input")
        if digest(args.source) != SOURCE_SHA256:
            raise ValueError(
                "The input differs from the verified original 043 recording."
            )
        gpu = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            text=True,
        ).strip()
        common = ["--source", args.source, "--work", work, "--drive", drive]
        prep_worker = "gpu_prepare.py" if args.gpu_first else "large_prepare.py"
        run(prep_worker, *common, "--max-blocks", 0, "--block-index", 0)
        profile_needed = args.gpu_first
        index = read_json(work / "large_preparation.json")
        total = index["window_count"]
        progress("prepare windows", gpu=gpu, source_sha256=SOURCE_SHA256, windows=total)
        memory_mib = int(
            subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.total",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
            ).splitlines()[0]
        )
        cpu_threads = (
            len(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else os.cpu_count() or 1
        )

        def headroom():
            return can_pipeline(
                args.gpu_first,
                memory_mib,
                cpu_threads,
                memory_headroom(),
                shutil.disk_usage(work).free,
            )

        overlap = headroom()

        def prepare(i, background):
            # On small GPUs the CPU can solve the next camera trajectory while the GPU trains.
            device = (
                "cpu"
                if background and memory_mib < 35000 and not args.gpu_first
                else "cuda"
            )
            threads = (
                max(2, min(6, cpu_threads - 2)) if background else min(12, cpu_threads)
            )
            if args.gpu_first and background:
                # Leave space for both CUDA contexts. Foreground retries run with the whole GPU.
                while int(
                    subprocess.check_output(
                        [
                            "nvidia-smi",
                            "--query-gpu=memory.free",
                            "--format=csv,noheader,nounits",
                        ],
                        text=True,
                    ).splitlines()[0]
                ) < min(6000, memory_mib // 3):
                    time.sleep(5)
            extra = []
            if args.gpu_first and i == 0:
                previous = drive.parent / "prepared-043/windows/000.json"
                if previous.is_file():
                    extra = ["--benchmark-against", previous]
            run(
                prep_worker,
                *extra,
                *common,
                "--block-index",
                i,
                "--sfm-device",
                device,
                "--threads",
                threads,
            )

        comparison_root = drive.parent if args.gpu_first else drive
        prior = comparison_root.parent / "X4_181252_Colab_3DGS"

        def compare_short_clip():
            progress("compare quality on 008", gpu=gpu)
            try:
                params = ["--drive", comparison_root, "--work", work]
                if args.gpu_first:
                    profile = drive / "T4-final-profile.json"
                    # The worker checks the actual GPU and the reference gradients before using a profile.
                    extra = ["--profile", profile] if profile.is_file() else []
                    run("local_008_candidate.py", *params, *extra)
                    run("local_008_renderer.py", *params)
                else:
                    run("large_control.py", *params)
            except RuntimeError as problem:
                # The large input is independent. Preserve its GPU run if the comparison has to be retried.
                status["comparison_008_error"] = str(problem)[-2000:]
                print(status["comparison_008_error"], flush=True)

        control = (
            compare_short_clip
            if (prior / "prepared-dataset.zip").is_file()
            and (prior / "local-008-matched-views.zip").is_file()
            else None
        )
        if args.gpu_first:
            detail = prior / "quality-local-poses-cuda"
            has_transfer = any(prior.glob("local-008-native-transfer.zip*"))
            if not has_transfer or all((detail / p).is_file() for p in ["result.json", "renderer-ablation.json", "scene.ply", "viewer.html"]):
                control = None
        progress("register cameras", overlapped_preparation=overlap, window=1)
        preview_checked = False
        for i, index in ordered_windows(
            total, prepare, work / "large_preparation.json", overlap, control, headroom
        ):
            blocks = [b for b in index["blocks"] if b["window_index"] == i]
            if profile_needed and blocks:
                profile = work / "gpu-profile.json"
                try:
                    run(
                        "gpu_train_bench.py",
                        "--ssim-objective",
                        "centered",
                        "--out",
                        profile,
                        "--native-size",
                        1152,
                        "--coarse-size",
                        768,
                        "--data",
                        work / blocks[0]["path"],
                        "--repeats",
                        5,
                    )
                    copy_checked(profile, drive / "gpu-profile.json")
                    os.environ["SPLAT_GPU_TRAIN_PROFILE"] = str(profile)
                except (RuntimeError, OSError) as problem:
                    print(
                        f"CUDA loss benchmark: {problem}. Continuing with the reference CUDA loss.",
                        flush=True,
                    )
                profile_needed = False
            put_json(drive / "large_preparation.json", index)
            for block in blocks:
                name = block["id"]
                remote = drive / "models" / name
                local = models / name
                done = remote / "verified.json"
                if done.is_file() and model_report(remote).get("camera_geometry_version") == 1:
                    record = read_json(done)
                    local.mkdir(parents=True, exist_ok=True)
                    for rel in ["scene.ply", "quality.json", "split.json"]:
                        if (
                            not (local / rel).is_file()
                            or (local / rel).stat().st_size != record["files"][rel]
                        ):
                            copy_checked(remote / rel, local / rel)
                    if not preview_checked:
                        first_view(work, drive, models, name, record["model_sha256"])
                        preview_checked = True
                    continue
                progress(
                    "train Gaussians",
                    block=name,
                    window=i + 1,
                    registered_core=index["registered_core_captures"],
                )
                checkpoints = drive / "checkpoints-geometry" / name
                run(
                    "large_train.py",
                    "--work",
                    work,
                    "--block",
                    name,
                    "--out",
                    local,
                    "--checkpoint-dir",
                    checkpoints,
                )
                report = model_report(local)
                record = publish_model(local, remote)
                # The trained model, stills, and training data remain available on Drive.
                # Only transient optimizer states created by this stage are reclaimed.
                for filename in ["coarse.pt", "latest.pt"]:
                    (checkpoints / filename).unlink(missing_ok=True)
                progress(
                    "saved trained block",
                    block=name,
                    metrics=report["metrics"],
                    splats=report["gaussian_count"],
                )
                if not preview_checked:
                    first_view(work, drive, models, name, record["model_sha256"])
                    preview_checked = True
        if not index["complete"] or not index["blocks"]:
            raise RuntimeError(
                "No complete window scan with registered blocks is available."
            )
        progress(
            "assemble scene",
            components=index["component_count"],
            coverage_fraction=index["coverage_fraction"],
        )
        progress("check plaza revisit")
        loop_report = finish_alignment(work, drive)
        progress("merge trained blocks", revisit=loop_report["state"])
        model_bytes = sum(
            (models / b["id"] / "scene.ply").stat().st_size for b in index["blocks"]
        )
        free = shutil.disk_usage(work).free
        direct = direct_final_output(free, model_bytes)
        print(
            f"Final assembly uses {'Drive' if direct else 'local SSD'}; local free {free / 2**30:.1f} GiB, trained PLYs {model_bytes / 2**30:.1f} GiB",
            flush=True,
        )
        merged = drive / "scene" if direct else work / "merged"
        run(
            "large_train_merge.py",
            "--work",
            work,
            "--models",
            models,
            "--out",
            merged,
            "--join",
            *(["--verify-writes"] if direct else []),
        )
        scene = read_json(merged / "manifest.json")
        if not scene["components"] or not all(
            c["splats"] > 0 for c in scene["components"]
        ):
            raise ValueError("Merged output has empty components")
        if not direct:
            publish_tree(merged, drive / "scene")
        if (HERE / "large_merge_qa.py").is_file():
            progress("evaluate seam views")
            qa = work / "merge-qa"
            run(
                "large_merge_qa.py",
                "--work",
                work,
                "--models",
                models,
                "--merged",
                merged,
                "--out",
                qa,
            )
            publish_tree(qa, drive / "merge-qa")
        progress("build viewer")
        viewer = drive / "viewer" if direct else work / "viewer"
        run(
            "large_view.py",
            "build",
            "--work",
            work,
            "--merged",
            merged,
            "--out",
            viewer,
            *(["--stream-cache"] if direct else []),
        )
        if direct:
            with ZipFile(viewer / "scene-data.zip") as archive:
                corrupt = archive.testzip()
                if corrupt:
                    raise OSError(f"Damaged viewer member on Drive: {corrupt}")
            viewer_files = {
                key: (viewer / key).stat().st_size
                for key in ("scene-data.zip", "viewer.html")
            }
        else:
            viewer_files = publish_tree(viewer, drive / "viewer")
        if not viewer_files or not (drive / "viewer/viewer.html").is_file():
            raise ValueError("Viewer export incomplete")
        records = [
            read_json(models / b["id"] / "quality.json") for b in index["blocks"]
        ]
        from large_train_data import capture_scores

        rows = [row for report in records for row in report["evaluations"]]
        times = {r["capture"] for r in rows}
        reserved = {t for t in times if ((t - 7) // 13) % 2 == 1}
        summary = {
            "source": args.source.name,
            "gpu": gpu,
            "mode": status["mode"],
            "source_seconds": index["duration_seconds"],
            "source_sha256": SOURCE_SHA256,
            "registered_captures": index["registered_core_captures"],
            "expected_captures": index["expected_captures"],
            "components": len(scene["components"]),
            "splats": sum(c["splats"] for c in scene["components"]),
            "scored_views": len(rows),
            "scored_captures": len(times),
            "reserved_captures": len(reserved),
            "capture_weighted": capture_scores(rows),
            "reserved_capture_weighted": capture_scores(rows, reserved),
            "training_seconds": sum(r["training_seconds"] for r in records),
            "revisit": loop_report["state"],
            "metric_scope": "Local block models at held-out physical camera times, 960-pixel masked views. See merge-qa for assembled-map seams.",
        }
        put_json(drive / "quality-summary.json", summary)
        progress(
            "complete",
            viewer_files=viewer_files,
            components=len(scene["components"]),
            total_splats=summary["splats"],
            trained_blocks=len(index["blocks"]),
            registered_captures=index["registered_core_captures"],
            expected_captures=index["expected_captures"],
        )
    except Exception as exc:
        progress("interrupted", last_stage=status.get("stage"), error=str(exc)[-3000:])
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["source", "work", "drive"]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--gpu-first",
        action="store_true",
        help="Use CUDA for feature extraction, matching, masks and Gaussian training.",
    )
    run_job(parser.parse_args())
