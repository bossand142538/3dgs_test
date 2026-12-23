"""Stream verified X4 windows into a per-session folder for independent CUDA training."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import time
import traceback
import zipfile
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

from large_job import copy_checked, digest, put_json, read_json


def windows(stream, fps=2, seconds=80, padding=8):
    """Split by global time bins, retaining one common holdout clock on the overlaps."""
    if fps <= 0 or padding < 0 or seconds <= 0:
        raise ValueError("Invalid time range")
    rate = Fraction(stream["avg_frame_rate"])
    if rate <= 0 or int(stream["nb_frames"]) <= 0:
        raise ValueError("Missing video timing")
    count = 1 + math.floor((int(stream["nb_frames"]) - 1) * fps / rate)
    n = math.ceil(count / (seconds * fps))
    cuts = [round(i * count / n) for i in range(n + 1)]
    margin = round(padding * fps)
    return [
        (i, a + 1, b, max(1, a + 1 - margin), min(count, b + margin))
        for i, (a, b) in enumerate(itertools.pairwise(cuts))
    ]


def end_hash(source):
    with source.open("rb") as f:
        f.seek(max(0, source.stat().st_size - 2**20))
        return hashlib.sha256(f.read()).hexdigest()


def stat_key(source):
    data = source.stat()
    return {
        "device": data.st_dev,
        "inode": data.st_ino,
        "size": data.st_size,
        "mtime_ns": data.st_mtime_ns,
        "ctime_ns": data.st_ctime_ns,
    }


def source_digest(source, work, fingerprint, *, previous_stat=None):
    """Avoid a second full local scan after restarting an interrupted producer."""
    key = stat_key(source)
    path = work / "source.json"
    marker = previous_stat or work / "source-stat.json"
    if path.is_file() and marker.is_file() and read_json(marker) == key:
        stored = read_json(path)
        if (
            stored["source"] == source.name
            and stored["input_bytes"] == key["size"]
            and stored["tail_sha256"] == fingerprint
        ):
            return stored["source_sha256"]
    result = digest(source)
    if stat_key(source) != key:
        raise ValueError("The source changed while it was being read")
    return result


def extract_block(archive, work, name):
    prefix = "blocks/" + name + "/"
    with zipfile.ZipFile(archive) as z:
        for item in z.infolist():
            parts = Path(item.filename).parts
            if not item.filename.startswith(prefix) or ".." in parts or item.is_dir():
                raise ValueError("Unexpected path in prepared block")
            if not (work / item.filename).resolve().is_relative_to(work.resolve()):
                raise ValueError("Invalid output in prepared block")
            z.extract(item, work)


def comparison_inputs(folder, destination):
    """A camera directory is an independent portable input for Apple MLX validation."""
    import tempfile

    destination.mkdir(exist_ok=True, parents=True)
    groups = {"geometry": sorted((folder / "colmap/sparse").glob("*.bin"))}
    for name in ("seeds.npz", "stereo_metrics.json", "preparation.json", "block.json"):
        if (folder / name).exists():
            groups["geometry"].append(folder / name)
    for d in sorted((folder / "colmap/images").iterdir()):
        if d.is_dir():
            groups[d.name] = sorted(d.glob("*.jpg")) + sorted(
                (folder / "colmap/masks" / d.name).glob("*.png")
            )
    manifest = {}
    with tempfile.TemporaryDirectory(dir=folder.parent) as temp:
        for key, items in groups.items():
            batches = [[]]
            size = 0
            for p in items:
                if size and size + p.stat().st_size > (200 << 20):
                    batches.append([])
                    size = 0
                batches[-1].append(p)
                size += p.stat().st_size
            for i, batch in enumerate(batches):
                path = Path(temp) / f"{key}-{i:02d}.zip"
                with zipfile.ZipFile(path, "w") as z:
                    for p in batch:
                        z.write(p, p.relative_to(folder))
                manifest[path.name] = {
                    "sha256": digest(path),
                    "size": path.stat().st_size,
                    "count": len(batch),
                }
                copy_checked(path, destination / path.name)
                path.unlink()
    put_json(destination / "inputs.json", manifest)


def describe(block, row, config, elapsed, cached):
    import pycolmap as pc

    ids = block["capture_indices"]
    fps = config["fps"]
    lo, hi = block["core_range"]
    start, end = (lo - 1) / fps, min(hi / fps, config["duration_seconds"])
    if not ids or not set(block["core_indices"]).issubset(ids):
        raise ValueError("Invalid camera IDs")
    valid = block["core_indices"]
    return {
        "source": config["source"],
        "source_sha256": config["source_sha256"],
        "input_kind": "x4",
        "input_bytes": config["input_bytes"],
        "sample_fps": fps,
        "start_seconds": start,
        "seconds": end - start,
        "preview_range": [
            max(start, (min(valid) - 1) / fps),
            min(end, max(valid) / fps),
        ],
        "source_seconds": config["duration_seconds"],
        "source_lens_width": config["native_lens_width"],
        "input_view_size": config["view_size"],
        "pycolmap": pc.__version__,
        "reused_calibration": cached,
        "sampled_captures": row["window_range"][1] - row["window_range"][0] + 1,
        "registered_captures": len(ids),
        "registered_timestamps": block["timestamps"],
        "source_frames": block["source_frames"],
        "core_range": block["core_range"],
        "core_indices": valid,
        "projected_views": block["projected_views"],
        "sparse_points": block["sparse_points"],
        "reprojection_error_px": block["reprojection_error_px"],
        "video_decoder": row.get("decoder"),
        "mapping_device": row.get("mapping_device"),
        "mask_device": row.get("mask_device"),
        "sfm_device": row.get("sfm_device"),
        "gpu_profile": row.get("gpu_profile", {}),
        "stage_seconds": {"load_prepared": elapsed} if cached else row["stage_seconds"],
        "original_stage_seconds": row["stage_seconds"] if cached else {},
        "prepare_elapsed": elapsed,
        "stereo_seeds": bool(block.get("seeds")),
    }


def verify(folder, block):
    import pycolmap as pc

    data = folder / "colmap"
    model = pc.Reconstruction(data / "sparse")
    obs = {im.name for im in model.images.values() if im.has_pose}
    if len(obs) != block["projected_views"] or model.num_points3D() < 32:
        raise ValueError("Incomplete sparse geometry")
    if block.get("seeds") and not (folder / "seeds.npz").is_file():
        raise ValueError("Missing stereo data")
    if {
        str(p.relative_to(data / "images")) for p in (data / "images").glob("*/*.jpg")
    } != obs:
        raise ValueError("Incomplete calibrated image directory")
    masks = {
        str(p.relative_to(data / "masks"))[:-4]
        for p in (data / "masks").glob("*/*.png")
    }
    if masks != obs:
        raise ValueError("Incomplete mask directory")


def prepare(args):
    from prepare import probe
    from x4.calibration import lens_parameters

    source, work, remote = (
        args.source.resolve(),
        args.work.resolve(),
        args.output.resolve(),
    )
    cached = args.cache is not None
    work.mkdir(parents=True, exist_ok=True)
    remote.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    info = probe(source)
    stream = info["streams"][0]
    options = SimpleNamespace(
        fps=args.fps,
        view_size=args.size,
        stereo_stride=4,
        ba_device="auto",
        projection="auto",
    )
    plan = windows(stream, args.fps, args.seconds, args.padding)
    fingerprint = end_hash(source)
    if cached:
        prior = read_json(args.cache / "large_preparation.json")
        identity = read_json(args.cache / "full-map-input.json")
        if (
            not prior["complete"]
            or prior["input_bytes"] != source.stat().st_size
            or prior["source"] != source.name
            or prior["tail_sha256"] != fingerprint
            or identity["source"] != source.name
            or identity["size"] != source.stat().st_size
            or prior["fps"] != args.fps
            or prior["window_count"] != len(plan)
        ):
            raise ValueError("Prepared camera cache does not match this video")
        source_sha = identity["sha256"]
        if args.sha256 and args.sha256 != source_sha:
            raise ValueError("Different calibrated source")
    elif getattr(args, "reserved", False):
        # Studio has just streamed and hashed the whole (possibly 50 GB)
        # local video in reserve_run. Bind this worker to the same reservation.
        local = read_json(work / "studio-run.json")
        if (
            local != read_json(remote / "studio-run.json")
            or local["source"] != source.name
            or local["settings"]["preset"] != "route"
            or local["settings"]["fps"] != args.fps
            or local["settings"]["view_size"] != args.size
        ):
            raise ValueError("Different Studio route reservation")
        source_sha = local["source_sha256"]
    else:
        source_sha = source_digest(
            source, work, fingerprint, previous_stat=getattr(args, "source_stat", None)
        )
        if args.sha256 and source_sha != args.sha256:
            raise ValueError("Different source video")
    config = {
        "source": source.name,
        "input_bytes": source.stat().st_size,
        "source_sha256": source_sha,
        "tail_sha256": fingerprint,
        "fps": args.fps,
        "duration_seconds": float(info["format"]["duration"]),
        "native_lens_width": stream["width"],
        "native_frame_count": int(stream["nb_frames"]),
        "native_rate": stream["avg_frame_rate"],
        "windows": plan,
        "count": len(plan),
        "view_size": prior["view_size"] if cached else args.size,
        "cached": cached,
        "padding": prior["overlap_seconds"] if cached else args.padding,
    }
    if cached:
        config["windows"] = windows(
            stream, args.fps, prior["block_seconds"], prior["overlap_seconds"]
        )
        plan = config["windows"]
    for base in (remote, work):
        path = base / "source.json"
        if path.is_file() and read_json(path) != json.loads(json.dumps(config)):
            raise ValueError(f"Output path belongs to another route: {base}")
        put_json(path, config)
    if not cached:
        put_json(work / "source-stat.json", stat_key(source))
    lenses = lens_parameters(source)
    for window in plan:
        i = window[0]
        label = f"{i:03d}"
        if (work / "ready" / (label + ".json")).is_file():
            continue

        def status(state, index=i, **extra):
            put_json(
                remote / "prepare-status.json",
                dict(
                    state=state, index=index, updated=time.time(), started=t0, **extra
                ),
            )

        if args.only is not None and i not in args.only:
            continue
        started = time.time()
        print(f"Preparing {source.name} window {i + 1}/{len(plan)}", flush=True)
        status("reading")
        try:
            if cached:
                f = args.cache / "prepared-043/blocks" / (label + ".zip")
                for _ in range(1800):
                    if f.is_file():
                        break
                    time.sleep(1)
                start = time.time()
                extract_block(f, work, label)
                block = next(x for x in prior["blocks"] if x["id"] == label)
                if block["core_range"] != list(window[1:3]):
                    raise ValueError("Inconsistent window layout")
                row = dict(
                    prior["window_runtime"][i],
                    blocks=[block],
                    window_range=list(window[3:5]),
                )
            else:
                from gpu_prepare import gpu_window
                from large_prepare import window_resources

                start = time.time()
                with window_resources("cuda", args.threads) as (device, threads):
                    row = gpu_window(
                        source, work, window, info, lenses, options, device, threads
                    )
            if not row["blocks"]:
                raise ValueError("No calibrated segment in window")
            for block in row["blocks"]:
                check = work / "blocks" / block["id"]
                verify(check, block)
            elapsed = round(time.time() - start, 3)
            for block in row["blocks"]:
                folder = work / "blocks" / block["id"]
                prep = describe(block, row, config, elapsed, cached)
                if (folder / "stereo_metrics.json").exists():
                    prep["stereo_matcher"] = read_json(folder / "stereo_metrics.json").get("matcher", {})
                put_json(folder / "preparation.json", prep)
                put_json(folder / "block.json", block)
            record = {
                "index": i,
                "ids": [b["id"] for b in row["blocks"]],
                "seconds": elapsed,
                "started": start,
                "finished": time.time(),
                "expected": window[2] - window[1] + 1,
                "registered": sum(len(b["core_indices"]) for b in row["blocks"]),
            }
            put_json(work / "ready" / (label + ".json"), record)
            put_json(
                remote / "geometry" / (label + ".json"),
                {"record": record, "blocks": row["blocks"]},
            )
            if args.comparison and i == 0:
                comparison_inputs(work / "blocks" / label, args.comparison)
            status("prepared", result=record)
            print("READY", record, flush=True)
        except Exception as exc:
            traceback.print_exc()
            error = {
                "index": i,
                "error": f"{type(exc).__name__}: {str(exc)[:400]}",
                "seconds": time.time() - started,
            }
            put_json(work / "errors" / (label + ".json"), error)
            put_json(remote / "geometry" / (label + "-error.json"), error)
            status("failure", result=error)
            if isinstance(exc, FileNotFoundError):
                raise
    put_json(work / "prepared.json", {"finished": time.time()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "work", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--reserved", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--source-stat",
        type=Path,
        help="Reuse the local source identity from a prior verified copy",
    )
    parser.add_argument("--comparison", type=Path)
    parser.add_argument("--sha256")
    parser.add_argument("--seconds", type=int, default=80)
    parser.add_argument("--fps", type=int, default=2)
    parser.add_argument("--padding", type=int, default=8)
    parser.add_argument("--threads", type=int, default=10)
    parser.add_argument("--size", type=int, default=960)
    parser.add_argument("--only", type=int, nargs="+")
    prepare(parser.parse_args())
