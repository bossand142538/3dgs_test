"""Train and verify a stream of X4 sections on one GPU, saving each section independently."""

from __future__ import annotations

import argparse
import fcntl
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import zipfile
from pathlib import Path

from large_job import copy_checked, digest, put_json, read_json
from large_job_resources import memory_headroom

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))


def checkpoint_dir(folder):
    """Keep temporary optimizer states off the Drive cache volume on a high-RAM VM."""
    local = folder / "checkpoints"
    if local.exists():
        return local
    ram = Path("/dev/shm")
    if (
        os.getenv("SPLAT_RAM_SCRATCH") == "off"
        or not ram.is_dir()
        or (os.getenv("SPLAT_RAM_SCRATCH") != "on" and memory_headroom() < 12 * 2**30)
        or not os.access(ram, os.W_OK)
        or shutil.disk_usage(ram).free < 6 * 2**30
    ):
        return local
    if local.is_symlink():
        previous = local.readlink()
        if previous.parent != ram or not previous.name.startswith("splat-checkpoint-"):
            raise ValueError("Unrecognized checkpoint link")
        local.unlink()
    location = Path(tempfile.mkdtemp(dir=ram, prefix="splat-checkpoint-"))
    try:
        local.symlink_to(location, target_is_directory=True)
    except OSError:
        location.rmdir()
        return local
    return local


def release_scratch(folder):
    """Release only checkpoints belonging to this helper after successful publication."""
    local = folder / "checkpoints"
    if not local.is_symlink():
        return
    path = local.readlink()
    if (
        path.parent == Path("/dev/shm")
        and path.name.startswith("splat-checkpoint-")
        and path.is_dir()
        and not path.is_symlink()
    ):
        for name in ("latest.pt", "latest.partial.pt"):
            (path / name).unlink(missing_ok=True)
        if not any(path.iterdir()):
            path.rmdir()
            local.unlink()


def train_section(folder, args, fps):
    out = folder / "result"
    stamp = folder / "trained.json"
    if not stamp.exists():
        cmd = [
            sys.executable,
            "-u",
            str(HERE / "train.py"),
            "--route",
            "--data",
            str(folder / "colmap"),
            "--out",
            str(out),
            "--size",
            str(args.size),
            "--steps",
            str(args.steps),
            "--eval-count",
            str(args.eval_count),
            "--capture-fps",
            str(fps),
            "--flight-source",
            str(args.source),
            "--checkpoint-dir",
            str(checkpoint_dir(folder)),
            "--checkpoint-every",
            str(args.checkpoint_every),
        ]
        if (folder / "seeds.npz").exists():
            cmd += ["--seeds", str(folder / "seeds.npz")]
        if args.distant:
            cmd.append("--distant")
        lock = args.lock or args.work.parent / "training.lock"
        with lock.open("a") as queue, (folder / "train.log").open("a") as log:
            fcntl.flock(queue, fcntl.LOCK_EX)
            start = time.time()
            print(f"Training {folder}", flush=True)
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
            put_json(stamp, {"started": start, "finished": time.time()})
    report = read_json(out / "quality.json")
    split = read_json(out / "split.json")
    if (
        report["size"] != args.size
        or report["steps"] != args.steps
        or bool(report.get("camera_geometry", {}).get("distant")) != args.distant
        or not report["gaussian_count"]
        or not report["train_views"]
        or len(report["evaluations"]) != report["scored_views"]
        or not report["scored_views"]
        or report["scene_sha256"] != split["scene_sha256"]
        or [r["name"] for r in report["evaluations"]] != split["scored"]
        or not set(split["scored"]).issubset(split["withheld"])
        or {r["capture"] for r in report["evaluations"]}
        - set(split["holdout_capture_indices"])
        or any(i % 13 != 7 for i in split["holdout_capture_indices"])
        or not all(math.isfinite(n) for n in report["metrics"].values())
    ):
        raise ValueError(f"Incompatible or incomplete result in {out}")
    return report, read_json(stamp)


def section_clock(prep, quality, trained, stages, publish_seconds):
    detail = dict(prep["stage_seconds"])
    if "decode" in detail and "sharp_selection" in detail:
        detail.pop("decode_and_sharp_selection", None)
    accounted = 0
    for key in ("load", "training", "evaluate", "export", "render"):
        if key + "_seconds" in quality:
            detail["train" if key == "training" else key] = quality[key + "_seconds"]
            accounted += quality[key + "_seconds"]
    runtime = trained["finished"] - trained["started"]
    if runtime - accounted > 0.1:
        detail["process_overhead"] = runtime - accounted
    detail.update(stages)
    elapsed = (
        prep["prepare_elapsed"]
        + trained["finished"]
        - trained["started"]
        + publish_seconds
    )
    return {
        "stage_seconds": {k: round(v, 3) for k, v in detail.items()},
        "elapsed_seconds": round(elapsed, 3),
        "overlap": sum(detail.values()) > elapsed + 0.1,
        "training_process": trained,
        "reused_calibration": prep["reused_calibration"],
        "scope": "Measured section work. Excludes time waiting in the queue, shared setup and transfer.",
    }


def publish_section(folder, target, args, ready, quality, trained):
    from processing_summary import colab_processing, update_viewer
    from publish import publish

    prep = read_json(folder / "preparation.json")
    out = folder / "result"
    files = {}
    start = time.time()
    stages = {}

    def save(item):
        if not item.stat().st_size:
            raise ValueError(f"Empty artifact {item}")
        copy_checked(item, target / item.name)
        files[item.name] = {"size": item.stat().st_size, "sha256": digest(item)}

    with zipfile.ZipFile(out / "comparisons.zip", "w") as archive:
        for row in quality["evaluations"]:
            archive.write(out / row["comparison"], row["comparison"])
    for name in (
        "scene.ply",
        quality["preview"]["file"],
        "quality.json",
        "split.json",
        "comparisons.zip",
    ):
        save(out / name)
    save(folder / "preparation.json")
    for item in (out / "camera_geometry.json", folder / "stereo_metrics.json"):
        if item.is_file():
            save(item)
    if (folder / "train.log").is_file():
        save(folder / "train.log")
    stages["save_model"] = time.time() - start
    t0 = time.time()
    publish(args.source, folder, out, args.size, args.steps)
    stages["viewer"] = time.time() - t0
    t0 = time.time()
    if (out / "scene.spz").is_file():
        save(out / "scene.spz")
    clock = section_clock(prep, quality, trained, stages, time.time() - start)
    summary = colab_processing(prep, quality, clock)
    for name in ("viewer.html", "viewer-stream.html"):
        update_viewer(out / name, summary)
        save(out / name)
    stages["save_viewer"] = time.time() - t0
    clock = section_clock(prep, quality, trained, stages, time.time() - start)
    put_json(folder / "timing.json", clock)
    save(folder / "timing.json")
    record = {
        "id": folder.name,
        "index": ready["index"],
        "source_sha256": prep["source_sha256"],
        "ready": ready,
        "trained": trained,
        "published": time.time(),
        "metrics": quality["metrics"],
        "gaussians": quality["gaussian_count"],
        "scene_sha256": quality["scene_sha256"],
        "size": quality["size"],
        "steps": quality["steps"],
        "processing": colab_processing(prep, quality, clock),
        "files": files,
        "core_range": prep["core_range"],
        "core_indices": prep["core_indices"],
        "preview_range": prep["preview_range"],
        "reprojection_error_px": prep["reprojection_error_px"],
        "geometry_version": quality.get("geometry_version"),
        "mapping_device": prep.get("mapping_device"),
        "distant": bool(quality.get("camera_geometry", {}).get("distant")),
    }
    for d in (target, folder):
        put_json(d / "verified.json", record)
    print("Verified", folder.name, quality["metrics"], flush=True)
    return record


def wait_record(path, failed, timeout):
    start = time.monotonic()
    while not path.is_file():
        if failed and failed.is_file():
            raise ValueError(f"Preparation failed: {read_json(failed)}")
        if time.monotonic() - start > timeout:
            raise TimeoutError(f"Still waiting for {path}")
        time.sleep(2)
    return read_json(path)


def consume(args):
    config = wait_record(args.work / "source.json", None, args.timeout)
    if (
        args.source.name != config["source"]
        or args.source.stat().st_size != config["input_bytes"]
    ):
        raise ValueError("Video differs from the prepared dataset")
    if wait_record(args.output / "source.json", None, args.timeout) != config:
        raise ValueError("Output folder belongs to another recording")
    published, failures = [], {}
    started = time.time()

    def status(state):
        result = {
            "state": state,
            "started": started,
            "updated": time.time(),
            "sections": published,
            "failures": failures,
            "count": config["count"],
        }
        for d in (args.work, args.output):
            put_json(d / "training-status.json", result)

    for i in range(config["count"]):
        if args.only is not None and i not in args.only:
            continue
        label = f"{i:03d}"
        try:
            ready = wait_record(
                args.work / "ready" / (label + ".json"),
                args.work / "errors" / (label + ".json"),
                args.timeout,
            )
            for name in ready["ids"]:
                if not re.fullmatch(r"[0-9]{3,6}(?:-[0-9]+)?", name):
                    raise ValueError("Invalid block id")
                folder = args.work / "blocks" / name
                target = args.output / "sections" / name
                if (target / "verified.json").is_file():
                    record = read_json(target / "verified.json")
                    if bool(record.get("distant")) != args.distant or any(
                        record[k] != v
                        for k, v in {
                            "size": args.size,
                            "steps": args.steps,
                            "source_sha256": config["source_sha256"],
                        }.items()
                    ):
                        raise ValueError(
                            f"Other model in {target}. Choose a new output directory."
                        )
                    intact = all(
                        (target / k).is_file()
                        and (target / k).stat().st_size == v["size"]
                        for k, v in record["files"].items()
                    )
                    if intact:
                        published.append(name)
                        status("running")
                        continue
                quality, trained = train_section(folder, args, config["fps"])
                publish_section(folder, target, args, ready, quality, trained)
                release_scratch(folder)
                published.append(name)
                status("running")
        except Exception as error:  # noqa: BLE001 - isolate a failed window and fail the batch after publishing the rest
            traceback.print_exc()
            failures[label] = str(error)[:500]
            status("running")
    status("incomplete" if failures or args.only is not None else "verified")
    if failures:
        raise RuntimeError(f"Training needs attention for {list(failures)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("work", "source", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--size", type=int, default=960)
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument(
        "--distant",
        action="store_true",
        help="Use training views to initialize far colors",
    )
    parser.add_argument("--eval-count", type=int, default=80)
    parser.add_argument("--checkpoint-every", type=int, default=4000)
    parser.add_argument("--timeout", type=int, default=5400)
    parser.add_argument("--lock", type=Path)
    parser.add_argument("--only", type=int, nargs="+")
    consume(parser.parse_args())
