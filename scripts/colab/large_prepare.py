"""Resumable, windowed calibrated reconstruction for a long dual-track X4 recording."""

import argparse
import hashlib
import json
import math
import os
import shutil
import tempfile
import time
import uuid
import zipfile
from contextlib import ExitStack, contextmanager
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np
import pycolmap as pc
from large_prepare_align import assign_components
from large_prepare_media import decode_select, project
from prepare import SCRIPTS, X4, map_cameras, match, probe, run, run_stage
from x4.calibration import lens_parameters


def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    tmp.write_text(json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n")
    tmp.replace(path)


def calibrated_models(
    root,
    frames,
    threads,
    global_runner=pc.global_mapping,
    incremental_runner=map_cameras,
):
    sfm = root / "sfm"
    folder = sfm / "global"
    folder.mkdir(exist_ok=True)

    def candidates(models):
        result = []
        for m in models.values():
            cams = {
                int(Path(im.name).stem.split("_")[-1]): im.cam_from_world()
                .inverse()
                .matrix()
                .tolist()
                for im in m.images.values()
                if im.name.startswith("a/") and im.has_pose
            }
            error = m.compute_mean_reprojection_error()
            if (
                len(cams) >= 6
                and m.num_points3D() >= 100
                and np.isfinite(error)
                and error < 2.5
            ):
                result.append((m, cams, error))
        return result

    global_options = pc.GlobalPipelineOptions(num_threads=threads, random_seed=21)
    global_options.mapper.bundle_adjustment.refine_focal_length = False
    global_options.mapper.bundle_adjustment.refine_extra_params = False
    # Runtime wheels differ in Ceres CUDA support; use CPU BA, GPU SIFT/matching.
    global_options.mapper.global_positioning.use_gpu = False
    global_options.mapper.bundle_adjustment.ceres.use_gpu = False
    try:
        models = candidates(
            global_runner(sfm / "features.db", sfm / "images", folder, global_options)
        )
    except RuntimeError as exc:
        print(f"Global reconstruction needs incremental fallback: {exc}", flush=True)
        models = []
    best = max((len(c) for _, c, _ in models), default=0)
    if (
        best < 0.95 * len(frames)
        or min((err for _, c, err in models if len(c) == best), default=9) > 1.3
    ):
        print(
            f"Trying incremental registration on {len(frames)} captures, best global model has {best}",
            flush=True,
        )
        try:
            incremental_runner(root, threads)
        except RuntimeError as e:
            if "could not recover a connected camera trajectory" not in str(e):
                raise
            print(f"Incremental mapping: {e}", flush=True)
        models += candidates(
            {
                p.parent: pc.Reconstruction(p.parent)
                for p in (sfm / "sparse").glob("*/images.bin")
            }
        )
    return sorted(models, key=lambda entry: (-len(entry[1]), entry[2]))


def rescue_matches(sfm, missing, device, threads):
    """Add local dense and appearance-retrieved loop pairs around missing captures."""
    files = sorted((sfm / "images").glob("*/*.jpg"))
    names = [p.relative_to(sfm / "images").as_posix() for p in files]
    ids = np.array([int(p.stem.split("_")[-1]) for p in files])
    descriptors = []
    for p in files:
        small = cv2.imread(str(p), cv2.IMREAD_REDUCED_GRAYSCALE_8)
        h, w = small.shape
        patch = small[h // 8 : 7 * h // 8, w // 8 : 7 * w // 8]
        thumb = (
            cv2.resize(patch, (24, 24), interpolation=cv2.INTER_AREA)
            .astype(np.float32)
            .ravel()
        )
        thumb -= thumb.mean()
        descriptors.append(thumb / max(np.linalg.norm(thumb), 1e-5))
    similarities = np.stack(descriptors) @ np.stack(descriptors).T
    pairs = set()
    for j, n in enumerate(ids):
        if n not in missing:
            continue
        # Descriptor retrieval only proposes pairs; COLMAP verifies each geometrically.
        pool = np.flatnonzero(np.abs(ids - n) > 8)
        retrieved = pool[np.argsort(-similarities[j, pool])[:12]]
        adjacent = np.flatnonzero((np.abs(ids - n) <= 12) & (ids != n))
        for k in np.r_[retrieved, adjacent]:
            pairs.add(tuple(sorted((names[j], names[k]))))
    path = sfm / "repair-pairs.txt"
    path.write_text("".join(f"{a} {b}\n" for a, b in sorted(pairs)))
    if pairs:
        pc.match_image_pairs(
            sfm / "features.db",
            matching_options=pc.FeatureMatchingOptions(
                use_gpu=device == pc.Device.cuda, num_threads=threads
            ),
            pairing_options=pc.ImportedPairingOptions(match_list_path=str(path)),
            verification_options=pc.TwoViewGeometryOptions(
                filter_stationary_matches=True
            ),
            device=device,
        )


def stereo_training_only(out, scratch, stride, threads):
    if not stride:
        return False
    tmp = scratch / "stereo-work"
    with tempfile.TemporaryDirectory(dir=scratch, prefix=tmp.name) as folder:
        root = Path(folder)
        data = root / "colmap"
        (data / "sparse").mkdir(parents=True)
        for n in ("images", "masks"):
            (data / n).symlink_to((out / n).resolve(), target_is_directory=True)
        m = pc.Reconstruction(out / "sparse")
        held = [
            im.frame_id
            for im in m.images.values()
            if (int(Path(im.name).stem.split("_")[-1]) - 7) % 13 == 0
        ]
        for frame in set(held):
            m.deregister_frame(frame)
        # COLMAP exports registered views only. Reopen to check the stereo input explicitly.
        m.write(data / "sparse")
        filtered = pc.Reconstruction(data / "sparse")
        if any(
            (int(Path(im.name).stem.split("_")[-1]) - 7) % 13 == 0
            for im in filtered.images.values()
        ):
            raise RuntimeError(
                "Cannot exclude held-out views from stereo initialization"
            )
        run(
            X4 / "stereo_seeds.py",
            "--work",
            root,
            "--stride",
            stride,
            "--size",
            384,
            "--workers",
            min(4, threads),
        )
        if (root / "stereo/seeds.npz").is_file():
            (root / "stereo/seeds.npz").replace(out.parent / "seeds.npz")
            (root / "stereo/metrics.json").replace(out.parent / "stereo_metrics.json")
            return True
    return False


@contextmanager
def window_resources(requested, thread_cap):
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0") not in ("", "-1")
    available = pc.has_cuda and visible
    if requested == "cuda" and not available:
        raise RuntimeError(
            "CUDA SfM was requested but the PyCOLMAP CUDA backend is unavailable"
        )
    device = pc.Device.cuda if requested != "cpu" and available else pc.Device.cpu
    affinity = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else None
    threads = min(
        thread_cap, len(affinity) if affinity is not None else os.cpu_count() or 1
    )
    env = {
        name: str(threads)
        for name in (
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        )
    }
    if device == pc.Device.cpu:
        # Keep this process and its FFmpeg / segmentation children off the training GPU.
        env["CUDA_VISIBLE_DEVICES"] = ""
    previous = {key: os.environ.get(key) for key in env}
    changed_affinity = False
    try:
        os.environ.update(env)
        if affinity and len(affinity) > threads and hasattr(os, "sched_setaffinity"):
            try:
                os.sched_setaffinity(0, sorted(affinity)[:threads])
                changed_affinity = True
            except PermissionError:
                pass  # The explicit COLMAP and numerical-library thread limits still apply.
        yield device, threads
    finally:
        if changed_affinity:
            os.sched_setaffinity(0, affinity)
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def decode_scratch(work, captures, lens_width):
    """Prefer private tmpfs for the bounded raw window when there is enough headroom."""
    shared = Path("/dev/shm")
    if not shared.is_dir() or os.getenv("SPLAT_RAM_SCRATCH", "auto") == "off":
        return work
    # Include the two native lenses, candidate JPEGs, matching database and masks.
    need = max(6 << 30, captures * (lens_width**2 * 4 + (16 << 20)))
    try:
        if shutil.disk_usage(shared).free > need + (2 << 30) and os.access(
            shared, os.W_OK
        ):
            from large_job_resources import memory_headroom

            available = memory_headroom()
            if os.getenv("SPLAT_RAM_SCRATCH") == "on" or available > need + (8 << 30):
                return shared
    except OSError:
        pass
    return work


def window_poses(
    source,
    work,
    window,
    probe_data,
    lenses,
    options,
    device,
    threads,
    *,
    stage=run_stage,
    mapping=calibrated_models,
    projector=project,
    decoder=decode_select,
    preproject=None,
):
    i, first, last, lo, hi = window
    start = time.monotonic()
    print(
        f"Window {i}: SfM features/matching={device.name}, "
        f"person masks={device.name}, threads={threads}",
        flush=True,
    )
    scratch = decode_scratch(work, hi - lo + 1, probe_data["streams"][0]["width"])
    print("Temporary X4 images:", scratch, flush=True)
    # Keep the published dataset and atomic directory renames on the work volume.
    with (
        tempfile.TemporaryDirectory(dir=work, prefix=f"window-{i:03}-") as folder,
        tempfile.TemporaryDirectory(dir=scratch, prefix="raw-window-") as transient,
        ExitStack() as workers,
    ):
        tmp = Path(transient)
        frames, decode_backend = stage(
            "decode_and_sharp_selection",
            decoder,
            source,
            tmp,
            probe_data["streams"][0],
            lo,
            hi,
            options.fps,
        )
        print(
            f"Window {i}: {len(frames)} synchronized sharp captures; {decode_backend}",
            flush=True,
        )
        atomic_json(
            tmp / "sampling.json", {"sensorSide": probe_data["streams"][0]["width"]}
        )
        stage("sfm_images", run, X4 / "prepare_sfm.py", tmp)
        stage("factory_rig", run, X4 / "set_rig.py", tmp, source)
        stage(
            "person_masks",
            run,
            SCRIPTS / "colab/prepare_masks.py",
            tmp,
            "--device",
            device.name,
        )
        mask_report = tmp / "sfm/mask_profile.json"
        mask_stats = json.loads(mask_report.read_text()) if mask_report.exists() else {}
        if preproject is not None:
            # Lens calibration and masks suffice for RGB projection. Only the
            # final choice of views and 3D feature tracks needs camera poses.
            projector = workers.enter_context(
                preproject(
                    tmp,
                    Path(folder) / "projected",
                    sorted(frames),
                    lenses,
                    probe_data["streams"][0]["width"],
                    options.view_size,
                )
            )
        match(tmp, threads, device, stage=stage)
        records = []
        assigned = set()
        models = stage("mapping", mapping, tmp, frames, threads)
        registered = {n for _, poses, _ in models for n in poses}
        missing = {n for n in frames if first <= n <= last and n not in registered}
        if len(missing) >= 4:
            print(
                f"Recovering {len(missing)} missing core captures with additional candidate pairs",
                flush=True,
            )
            stage(
                "rescue_matching", rescue_matches, tmp / "sfm", missing, device, threads
            )
            models += stage("rescue_mapping", mapping, tmp, frames, threads)
            models.sort(key=lambda entry: (-len(entry[1]), entry[2]))
        for m, poses, error in models:
            ids = set(poses) & frames.keys()
            core = sorted(n for n in ids - assigned if first <= n <= last)
            if not core or (records and len(core) < 3):
                continue
            block_id = f"{i:03d}" + (f"-{len(records)}" if records else "")
            destination = work / "blocks" / block_id
            d = Path(folder) / "published" / block_id / "colmap"
            points, views = stage(
                "projection",
                projector,
                tmp,
                d,
                m,
                ids,
                lenses,
                probe_data["streams"][0]["width"],
                options.view_size,
            )
            if views != 10 * len(ids) or points < 32:
                raise ValueError(f"Incomplete projection for {block_id}")
            seeded = stage(
                "stereo",
                stereo_training_only,
                d,
                Path(folder),
                options.stereo_stride,
                threads,
            )
            if destination.exists():
                # A terminated attempt can leave unpublished images. Replace only our block directory.
                destination.rename(Path(folder) / ("previous-" + block_id))
            destination.parent.mkdir(parents=True, exist_ok=True)
            d.parent.rename(destination)
            d = destination / "colmap"
            row = {
                "id": block_id,
                "path": str(d.relative_to(work)),
                "window_index": i,
                "capture_indices": sorted(ids),
                "core_indices": core,
                "core_range": [first, last],
                "timestamps": {str(n): frames[n]["time"] for n in ids},
                "source_frames": {str(n): frames[n]["native_frame"] for n in ids},
                "poses": {str(n): poses[n] for n in ids},
                "reprojection_error_px": error,
                "sparse_points": m.num_points3D(),
                "projected_points": points,
                "projected_views": views,
            }
            if seeded:
                row["seeds"] = str((d.parent / "seeds.npz").relative_to(work))
            records.append(row)
            assigned.update(core)
        return {
            "window": i,
            "core_range": [first, last],
            "sampled_core_indices": sorted(n for n in frames if first <= n <= last),
            "sampled_source_frames": {
                str(n): v["native_frame"] for n, v in frames.items()
            },
            "window_range": [lo, hi],
            "blocks": records,
            "decoder": decode_backend,
            "sfm_device": device.name,
            "mapping_device": "cpu",
            "mask_device": device.name,
            "mask_profile": mask_stats,
            "threads": threads,
            "elapsed_seconds": round(time.monotonic() - start, 2),
        }


def pack_block(work, cache, b):
    folder = (work / b["path"]).parent
    zip_path = cache / "blocks" / (b["id"] + ".zip")
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    temp = work / f".{b['id']}.zip"
    with zipfile.ZipFile(temp, "w", allowZip64=True) as z:
        for p in sorted(folder.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(work))
    remote = zip_path.with_suffix(f".{uuid.uuid4().hex}.partial")
    shutil.copyfile(temp, remote)
    remote.replace(zip_path)
    temp.unlink()


def restore_block(work, cache, b):
    folder = work / b["path"]
    if (
        (folder / "sparse/images.bin").is_file()
        and len(list((folder / "images").glob("*/*.jpg"))) == b["projected_views"]
        and len(list((folder / "masks").glob("*/*.png"))) == b["projected_views"]
        and (not b.get("seeds") or (work / b["seeds"]).is_file())
    ):
        return
    print("Restoring registered block", b["id"], flush=True)
    with zipfile.ZipFile(cache / "blocks" / (b["id"] + ".zip")) as z:
        z.extractall(work)


def coverage_ranges(values):
    result = []
    for n in sorted(values):
        if result and result[-1][1] + 1 == n:
            result[-1][1] = n
        else:
            result.append([n, n])
    return result


def manifest(work, cache, windows, settings):
    records = [
        json.loads(f.read_text()) for f in sorted((cache / "windows").glob("*.json"))
    ]
    blocks = [b for w in records for b in w["blocks"]]
    links = assign_components(blocks)
    wanted = {n for _, a, b, _, _ in windows for n in range(a, b + 1)}
    sampled = {n for w in records for n in w["sampled_core_indices"]}
    recovered = {n for b in blocks for n in b["core_indices"]}
    done = {w["window"] for w in records}
    examined = {
        n for w in records for n in range(w["core_range"][0], w["core_range"][1] + 1)
    }
    missing = examined - recovered
    result = {
        **settings,
        "sample_fps": settings["fps"],
        "window_count": len(windows),
        "processed_windows": sorted(done),
        "window_runtime": [
            {
                k: w[k]
                for k in (
                    "window",
                    "decoder",
                    "sfm_device",
                    "mapping_device",
                    "mask_device",
                    "threads",
                    "elapsed_seconds",
                    "stage_seconds",
                    "gpu_profile",
                )
                if k in w
            }
            for w in records
        ],
        "pending_windows": [w[0] for w in windows if w[0] not in done],
        "complete": len(records) == len(windows),
        "expected_captures": len(wanted),
        "sampled_core_captures": len(sampled),
        "registered_core_captures": len(recovered),
        "coverage_fraction": len(recovered) / len(wanted),
        "examined_coverage_fraction": len(recovered) / max(1, len(examined)),
        "registered_ranges": coverage_ranges(recovered),
        "missing_ranges_in_processed_windows": coverage_ranges(missing),
        "component_count": len({b["component"] for b in blocks}),
        "links": links,
        "blocks": [{k: v for k, v in b.items() if k != "poses"} for b in blocks],
    }
    atomic_json(work / "large_preparation.json", result)
    return result


def execute(args, window_runner=window_poses):
    source, work = args.source.resolve(), args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    cache = (
        (args.drive.resolve() / "prepared-043")
        if args.drive
        else work / "prepared-cache"
    )
    cache.mkdir(parents=True, exist_ok=True)
    data = probe(source)
    stream = data["streams"][0]
    lenses = lens_parameters(source)
    rate = Fraction(stream["avg_frame_rate"])
    samples = 1 + math.floor((int(stream["nb_frames"]) - 1) / float(rate) * args.fps)
    count = math.ceil(samples / (args.block_seconds * args.fps))
    edges = [round(i * samples / count) for i in range(count + 1)]
    margin = round(args.overlap_seconds * args.fps)
    windows = [
        (
            i,
            edges[i] + 1,
            edges[i + 1],
            max(1, edges[i] + 1 - margin),
            min(samples, edges[i + 1] + margin),
        )
        for i in range(count)
    ]
    with source.open("rb") as f:
        f.seek(max(0, source.stat().st_size - (1 << 20)))
        fingerprint = hashlib.sha256(f.read()).hexdigest()
    settings = {
        "source": source.name,
        "input_bytes": source.stat().st_size,
        "tail_sha256": fingerprint,
        "duration_seconds": float(data["format"]["duration"]),
        "native_lens_width": stream["width"],
        "fps": args.fps,
        "block_seconds": args.block_seconds,
        "overlap_seconds": args.overlap_seconds,
        "view_size": args.view_size,
        "stereo_stride": args.stereo_stride,
        "schema": 1,
    }
    config = cache / "settings.json"
    if config.is_file() and json.loads(config.read_text()) != settings:
        raise ValueError(
            "Existing cache uses another input/configuration; choose a separate Drive output folder"
        )
    if not config.is_file():
        atomic_json(config, settings)
    selected = windows if args.block_index is None else [windows[args.block_index]]
    ran = 0
    for window in selected:
        i = window[0]
        path = cache / "windows" / f"{i:03d}.json"
        if path.is_file():
            for b in json.loads(path.read_text())["blocks"]:
                restore_block(work, cache, b)
        elif not args.index_only and (args.max_blocks is None or ran < args.max_blocks):
            print(
                f"Starting window {i + 1}/{count}; core captures {window[1]}–{window[2]}",
                flush=True,
            )
            with window_resources(args.sfm_device, args.threads) as (device, threads):
                w = window_runner(
                    source, work, window, data, lenses, args, device, threads
                )
            for b in w["blocks"]:
                pack_block(work, cache, b)
            atomic_json(path, w)
            ran += 1
        else:
            continue
        report = manifest(work, cache, windows, settings)
        print(
            f"Processed {len(report['processed_windows'])}/{count} windows; {report['registered_core_captures']} unique core captures; {report['component_count']} components",
            flush=True,
        )
    report = manifest(work, cache, windows, settings)
    # Per-window metadata and archives are independently resumable on Drive. A final report is deterministic.
    if args.drive and (args.block_index is None or report["complete"]):
        atomic_json(args.drive / "large_preparation.json", report)
    return report


def make_parser(description=__doc__):
    cli = argparse.ArgumentParser(description=description)
    cli.add_argument("--source", required=True, type=Path)
    cli.add_argument("--work", required=True, type=Path)
    cli.add_argument("--drive", type=Path)
    cli.add_argument("--fps", type=int, default=2)
    cli.add_argument("--block-seconds", type=int, default=80)
    cli.add_argument("--overlap-seconds", type=int, default=12)
    cli.add_argument("--view-size", type=int, default=1152)
    cli.add_argument("--stereo-stride", type=int, default=4)
    cli.add_argument(
        "--sfm-device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Device for SIFT, matching and people masks. CPU also releases the GPU for concurrent training.",
    )
    cli.add_argument(
        "--threads",
        type=int,
        default=12,
        help="Maximum CPU threads during each preparation window",
    )
    cli.add_argument("--block-index", type=int)
    cli.add_argument("--max-blocks", type=int)
    cli.add_argument(
        "--index-only",
        action="store_true",
        help="Restore previously archived datasets and refresh the index",
    )
    return cli


def parse_args(cli):
    args = cli.parse_args()
    if (
        min(
            args.block_seconds,
            args.overlap_seconds,
            args.view_size,
            args.fps,
            args.threads,
        )
        <= 0
        or args.overlap_seconds * 2 >= args.block_seconds
        or args.stereo_stride < 0
    ):
        cli.error("Invalid window, sampling, projection or stereo settings")
    return args


if __name__ == "__main__":
    execute(parse_args(make_parser()))
