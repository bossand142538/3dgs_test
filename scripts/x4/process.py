"""Run a calibrated X4 rig job inside Splat Studio's worker lock."""

import json
import os
import sqlite3
import struct
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import pycolmap
from source_clock import record_times
from video_sampling import rate_sampling_plan, sampling_plan
from x4.calibration import lens_parameters
from x4.pair_sampling import candidate_rate, select_captures

CODE = Path(__file__).resolve().parent
REPO = CODE.parents[1]


def verify_frames(raw):
    """Refuse to associate unpaired or missing observations across lenses."""
    left, right = [sorted(int(p.stem) for p in (raw / lens).glob("*.jpg")) for lens in "ab"]
    if left != right or len(left) < 3 or left != list(range(1, len(left) + 1)):
        raise ValueError("จำนวนเฟรมของเลนส์ทั้งสองไม่ตรงกัน หรือมีเฟรมไม่พอสำหรับสร้างฉาก")
    return len(left)


def verify_lenses(streams):
    if len(streams) != 2 or any(
        s["width"] != s["height"] or s["width"] != streams[0]["width"] for s in streams
    ):
        raise ValueError("ต้องใช้ไฟล์ INSV จาก X4 แบบ 360 ที่มีวิดีโอเลนส์สองฝั่งในไฟล์เดียว")
    for key in ("start_time", "nb_frames", "avg_frame_rate"):
        values = [s.get(key) for s in streams]
        if all(value not in (None, "N/A", "0/0") for value in values) and values[0] != values[1]:
            raise ValueError(f"ข้อมูลเวลาและจำนวนเฟรมของเลนส์ X4 ทั้งสองต้องตรงกัน ({key})")


def process(source, work, mode, probe, status, frame_count=None, resolution=None, frame_rate=None):
    """Compatibility entry point for callers processing INSV directly."""
    from scene_pipeline import process as run_pipeline

    return run_pipeline(source, work, mode, probe, status, frame_count, resolution, frame_rate)


def decode_pairs(source, raw_dir, frame_filter, limit, run, *, hardware=None):
    """Decode both streams with a single frame selector, including any pose-only samples."""
    for lens in "ab":
        (raw_dir / lens).mkdir(parents=True)
    args = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-protocol_whitelist",
        "file",
        "-format_whitelist",
        "mov",
        "-i",
        source,
    ]
    for i, lens in enumerate("ab"):
        args += [
            "-map",
            f"0:V:{i}",
            "-vf",
            frame_filter,
            "-fps_mode",
            "vfr",
            *limit,
            "-q:v",
            "2",
            "-threads",
            "3",
            *record_times(raw_dir / (lens + ".pts")),
            raw_dir / lens / "%04d.jpg",
        ]
    if hardware is True or (hardware is None and sys.platform == "darwin"):
        try:
            run("extract.log", args[0], "-hwaccel", "videotoolbox", *args[1:])
            return True
        except subprocess.CalledProcessError:
            if hardware is True:
                raise
            # Restart both streams together if hardware decoding fails partway.
            for frame in raw_dir.glob("[ab]/[0-9]*.jpg"):
                frame.unlink()
            for clock in raw_dir.glob("[ab].pts"):
                clock.unlink()
            run("extract-software.log", *args)
    else:
        run("extract.log", *args)
    return False


def masked_rig_features(work, run, sampled):
    """Extract in parallel with person detection. Only masked descriptors can reach the matcher."""
    from masked_features import apply_masks
    from scene_pipeline import mask_people

    sfm = work / "sfm"
    database = sfm / "features.db"
    expected = [f"{lens}/frame_{i:05d}.jpg" for i in range(1, sampled + 1) for lens in "ab"]

    def extract(target, log, *, with_masks):
        masks = ["--ImageReader.mask_path", sfm / "masks"] if with_masks else []
        run(
            log,
            Path(
                os.environ.get(
                    "SCENE_COLMAP_METAL",
                    REPO / ".tools/colmap-metal-deps/build/src/colmap/exe/colmap",
                )
            ),
            "feature_extractor",
            "--database_path",
            target,
            "--image_path",
            sfm / "images",
            *masks,
            "--ImageReader.single_camera_per_folder",
            "1",
            "--ImageReader.camera_model",
            "OPENCV_FISHEYE",
            "--FeatureExtraction.use_gpu",
            "1",
            "--FeatureExtraction.max_image_size",
            "1600",
            "--SiftExtraction.max_num_features",
            "6000",
        )

    with TemporaryDirectory(dir=sfm, prefix="unscreened-") as tmp, ThreadPoolExecutor(1) as pool:
        staged = Path(tmp) / "features.db"
        result = pool.submit(extract, staged, "features.log", with_masks=False)
        mask_people(work, run, rig=True)
        if any(not (sfm / "masks" / (name + ".png")).is_file() for name in expected):
            raise ValueError("Missing fisheye feature masks")
        try:
            result.result()
            start = perf_counter()
            summary = apply_masks(staged, sfm / "masks", expected, canonical=True, rig=True)
            run.seconds["feature-filter"] = round(perf_counter() - start, 3)
        except (subprocess.CalledProcessError, sqlite3.Error, ValueError) as exc:
            print(f"Retrying with the native rig mask filter after {exc}", flush=True)
            extract(database, "features-native.log", with_masks=True)
        else:
            staged.replace(database)
            (work / "filtered-features.json").write_text(json.dumps(summary, indent=2) + "\n")


def prepare_features(source, work, mode, probe, run, frame_count=None, frame_rate=None):
    """Decode, select and mask the same paired exposures for all pose solvers."""
    streams = probe["streams"]
    verify_lenses(streams)
    try:
        lens_parameters(source)
    except (
        ValueError,
        OSError,
        KeyError,
        IndexError,
        struct.error,
        OverflowError,
    ) as exc:
        raise ValueError("อ่านค่าคาลิเบรต X4 จากไฟล์ไม่ได้ กรุณาใช้ INSV ต้นฉบับจากกล้อง") from exc
    duration = float(probe["format"]["duration"])
    limit = []
    if frame_count is not None:
        frame_filter, maximum, fps = sampling_plan(streams[0], duration, frame_count)
        limit = ["-frames:v", str(maximum)]
    else:
        if frame_rate is None:
            frame_rate = {"preview": 1, "surface": 2, "detail": 3}[mode]
        frame_filter, fps = rate_sampling_plan(streams[0], frame_rate)
    rate = candidate_rate(streams[0], fps, mode, frame_count)
    if rate > fps:
        frame_filter, _ = rate_sampling_plan(streams[0], rate)
    for name in ["raw/a", "raw/b", "sfm/sparse", "logs"]:
        (work / name).mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(dir=work, prefix="capture-") as temp:
        raw_dir = Path(temp)
        hardware = decode_pairs(source, raw_dir, frame_filter, limit, run)
        sampled = select_captures(
            work,
            raw_dir,
            verify_frames(raw_dir),
            fps,
            rate,
            sensor_side=streams[0]["width"],
            hardware=hardware,
        )
    verify_frames(work / "raw")
    run.script("prepare_sfm", work)
    run.script("set_rig", work, source)
    masked_rig_features(work, run, sampled)
    return sampled, fps


def prepare(source, work, mode, probe, run, frame_count=None, frame_rate=None):
    from x4.pose_solver import METHODS, map_studio

    method = os.environ.get("SPLAT_X4_MAPPER", "incremental")
    if method not in METHODS:
        raise ValueError(f"SPLAT_X4_MAPPER must be one of {METHODS}")
    sampled, fps = prepare_features(source, work, mode, probe, run, frame_count, frame_rate)

    sfm = work / "sfm"
    # Fine modes validate physical lens parameters before making any
    # virtual views. Fast modes can overlap fixed factory maps with SfM.
    check_lenses = mode in {"detail", "ultra"} and sampled >= 15

    def project():
        run.script("project_views", "both", work, log="project-images.log")

    with ThreadPoolExecutor(max_workers=1) as pool:
        projection = None if check_lenses else pool.submit(project)
        from x4.rig_pairs import optimize

        start = perf_counter()
        optimize(sfm)
        run.seconds["rig-retrieval"] = round(perf_counter() - start, 3)
        if method == "incremental":
            run("mapping.log", "bash", CODE / "map_rig.sh", work)
        else:
            run("mapping.log", "bash", CODE / "map_rig.sh", work, "--match-only")
            binary = Path(
                os.environ.get(
                    "SCENE_COLMAP_METAL",
                    REPO / ".tools/colmap-metal-deps/build/src/colmap/exe/colmap",
                )
            )
            run.seconds.update(map_studio(binary, sfm, method, sampled))
        if projection is not None:
            projection.result()
    models = [
        pycolmap.Reconstruction(d)
        for d in (sfm / "sparse").iterdir()
        if (d / "images.bin").exists()
    ]
    if not models or max(m.num_reg_frames() for m in models) < 3:
        raise ValueError("หาตำแหน่งกล้องไม่พอสำหรับสร้างฉาก 360")
    raw = max(models, key=lambda m: m.num_reg_frames())
    del models
    if check_lenses and raw.num_reg_frames() < sampled:
        from x4.rig_support import recover

        raw = recover(source, work, raw, run)
    if check_lenses:
        from x4.refine_lenses import apply

        start = perf_counter()
        raw = apply(sfm, raw)
        run.seconds["refine-lenses"] = round(perf_counter() - start, 3)
        project()
    captures = sorted(
        int(Path(im.name).stem.split("_")[-1])
        for im in raw.images.values()
        if im.name.startswith("a/")
    )
    (work / "captures.json").write_text(json.dumps(captures))
    run.script("project_views", "model", work, log="project-model.log")
    return raw, sampled, fps


def prefer_cleanup(comparison):
    """Use measured geometry only when image quality and surface coverage hold up."""
    comparison = comparison.get("selection", comparison)
    before, after = comparison["baseline"], comparison["enhanced"]
    return (
        comparison["depth_views"] >= 3
        and comparison["depth_captures"] >= 3
        and comparison.get("rgb_views", 1) > 0
        and after["too_near_percent"] < before["too_near_percent"]
        and after["too_far_or_missing_percent"] <= before["too_far_or_missing_percent"] + 0.25
        and after["psnr"] >= before["psnr"] - 0.10
        and after["ssim"] >= before["ssim"] - 0.003
        and after.get("aligned_edge_fraction", 0) >= before.get("aligned_edge_fraction", 0) - 0.01
    )
