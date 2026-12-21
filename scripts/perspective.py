"""Automated perspective keyframes, masked SfM and calibrated mask remapping."""

import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pycolmap
from video_sampling import rate_sampling_plan, sampling_plan

CODE = Path(__file__).resolve().parent
REPO = CODE.parent
METAL = REPO / ".tools/colmap-metal-deps/build/src/colmap/exe/colmap"


def match_pairs(names):
    """Dense short tracks, longer baselines and potential loop closures."""
    pairs = set()
    for i in range(len(names)):
        for gap in (1, 2, 3, 5, 8, 13, 21, 34):
            if i + gap < len(names):
                pairs.add((i, i + gap))
    if len(names) > 80:
        for i in range(0, 18, 2):
            for j in range(len(names) - 1, len(names) - 19, -2):
                pairs.add((i, j))
    return [(names[i], names[j]) for i, j in sorted(pairs)]


def model_info(model, names):
    images = sorted(model.images.values(), key=lambda im: im.name)
    if len(images) < 3 or not model.num_points3D():
        return None
    positions = np.stack([im.projection_center() for im in images])
    jumps = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    index = {n: i for i, n in enumerate(names)}
    ids = np.array([index[im.name] for im in images])
    speeds = jumps / np.maximum(1, np.diff(ids))
    typical = np.percentile(speeds, 70)
    error = model.compute_mean_reprojection_error()
    if not np.isfinite(positions).all() or not np.isfinite(error) or typical < 1e-10:
        return None
    ratios = [
        cam.mean_focal_length() / max(cam.width, cam.height) for cam in model.cameras.values()
    ]
    if not all(0.17 < r < 5.0 for r in ratios):
        return None
    return dict(
        registered=len(images),
        points=model.num_points3D(),
        coverage=len(images) / len(names),
        reprojectionPixels=error,
        temporalCoverage=float((ids[-1] - ids[0] + 1) / len(names)),
        largestGap=int(np.diff(ids).max()),
        peakRelativeMotion=float(speeds.max() / typical),
        meanTrackLength=model.compute_mean_track_length(),
        focalRatios=ratios,
    )


def reliable(stats):
    return (
        stats["coverage"] >= 0.94
        and stats["temporalCoverage"] >= 0.97
        and stats["peakRelativeMotion"] < 9
        and stats["largestGap"] <= 6
        and stats["reprojectionPixels"] < 1.4
        and stats["points"] >= 250
    )


def rank(stats):
    # Avoid a head-to-tail jump between disconnected parts of the scene.
    quality = stats["coverage"] + 0.15 * stats["temporalCoverage"]
    quality -= 0.03 * min(5, stats["reprojectionPixels"]) + 0.01 * min(
        20, stats["peakRelativeMotion"]
    )
    return reliable(stats), quality, stats["points"]


def joint_adjustment(model):
    """Refit camera parameters and 3D tracks once, then remove bad observations."""
    observations = pycolmap.ObservationManager(model)
    observations.filter_all_points3D(7.0, 1.0)
    options = pycolmap.BundleAdjustmentOptions()
    options.min_track_length = 3
    options.print_summary = False
    options.refine_principal_point = False
    options.ceres.use_gpu = False
    options.ceres.loss_function_type = pycolmap.LossFunctionType.HUBER
    options.ceres.loss_function_scale = 0.65
    solver = options.ceres.solver_options
    solver.num_threads = 8
    solver.max_num_iterations = 10
    solver.function_tolerance = 5e-5
    pycolmap.bundle_adjustment(model, options)
    observations.filter_all_points3D(2.0, 1.0)
    model.update_point_3d_errors()


def accept_triangulation(coarse, refined):
    """Only take the fast path when it retains the tracks and camera coverage."""
    return (
        refined is not None
        and reliable(refined)
        and refined["coverage"] >= coarse["coverage"]
        and refined["points"] >= coarse["points"]
        and refined["meanTrackLength"] >= 3
        and refined["reprojectionPixels"] <= 0.9
    )


def bounded_mapping(work, binary, database, names, run, mapper):
    """Use a single triangulation pass on well-connected long camera paths."""
    poses = work / "poses"
    poses.mkdir()
    run("map.log", *mapper, "--output_path", poses, "--GlobalMapper.skip_retriangulation", "1")
    source = poses / "0"
    if not (source / "images.bin").is_file():
        return False
    coarse = model_info(pycolmap.Reconstruction(source), names)
    if coarse is None or not reliable(coarse):
        return False

    # Start from all matched image points. Do not train directly on the small
    # subset retained by global positioning. Training colours are recomputed
    # later from observations outside person masks and held-out captures.
    points = work / "triangulated"
    points.mkdir()
    run(
        "triangulate.log",
        binary,
        "point_triangulator",
        "--database_path",
        database,
        "--image_path",
        work / "frames",
        "--input_path",
        source,
        "--output_path",
        points,
        "--Mapper.num_threads",
        "8",
        "--Mapper.random_seed",
        "21",
        "--Mapper.ba_use_gpu",
        "0",
        "--Mapper.ba_global_max_num_iterations",
        "8",
        "--Mapper.ba_global_max_refinements",
        "1",
        "--Mapper.ba_global_function_tolerance",
        "0.0001",
        "--Mapper.extract_colors",
        "0",
    )
    start = perf_counter()
    model = pycolmap.Reconstruction(points)
    joint_adjustment(model)
    run.seconds["joint-adjustment"] = round(perf_counter() - start, 3)
    refined = model_info(model, names)
    if not accept_triangulation(coarse, refined):
        return False
    output = work / "global/0"
    output.mkdir()
    model.write(output)
    return True


def prepare(source, work, mode, probe, run, frame_count=None, frame_rate=None):
    stream, duration = probe["streams"][0], float(probe["format"]["duration"])
    if frame_count is not None:
        selection, maximum, fps = sampling_plan(stream, duration, frame_count)
        budget = maximum
    else:
        rate = frame_rate or {"preview": 4, "surface": 5, "detail": 8}[mode]
        selection, fps = rate_sampling_plan(stream, rate)
        maximum = 0
        budget = {"preview": 176, "surface": 300, "detail": 448}[mode]
    for path in ("logs", "colmap", "sparse", "global"):
        (work / path).mkdir(parents=True, exist_ok=True)
    edge = 1920 if mode == "detail" else 1600
    run(
        "extract.log",
        sys.executable,
        "-u",
        CODE / "auto_frames.py",
        source,
        work,
        "--selection",
        selection,
        "--limit",
        str(maximum),
        "--edge",
        str(edge),
        "--max-frames",
        str(budget),
    )
    sampled = json.loads((work / "sampling.json").read_text())
    names = sorted(p.name for p in (work / "frames").glob("frame_*.jpg"))
    from scene_pipeline import mask_people

    pairs = "\n".join(f"{a} {b}" for a, b in match_pairs(names))
    (work / "pairs.txt").write_text(pairs + "\n")

    backend = os.environ.get("SCENE_SFM_BACKEND", "auto")
    if backend not in {"auto", "metal", "cpu"}:
        raise ValueError("SCENE_SFM_BACKEND must be auto, metal or cpu")
    binary = Path(os.getenv("SCENE_COLMAP_METAL", METAL))
    use_metal = backend == "metal" or (backend == "auto" and os.access(binary, os.X_OK))
    if not use_metal:
        binary = "colmap"
    options = subprocess.run(
        [binary, "feature_extractor", "-h"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=True,
    ).stdout
    modern = "FeatureExtraction.use_gpu" in options
    fe = "FeatureExtraction" if modern else "SiftExtraction"
    fm = "FeatureMatching" if modern else "SiftMatching"
    database, frames = work / "database.db", work / "frames"
    features = [
        "--ImageReader.single_camera",
        "1",
        "--ImageReader.camera_model",
        "SIMPLE_RADIAL",
        f"--{fe}.use_gpu",
        str(int(use_metal)),
        f"--{fe}.num_threads",
        "8",
        f"--{fe}.max_image_size",
        "1600",
        "--SiftExtraction.max_num_features",
        "6144",
    ]

    def extract(target, with_masks, log):
        masks = ["--ImageReader.mask_path", work / "feature-masks"] if with_masks else []
        run(
            log,
            binary,
            "feature_extractor",
            "--database_path",
            target,
            "--image_path",
            frames,
            *masks,
            *features,
        )

    if use_metal and modern:
        # Upstream SIFT applies MaskFeatures after scaling the keypoints
        # back to the original image. Do the same after both processes exit.
        # Keep the private database outside the matcher until fully filtered.
        import sqlite3
        from masked_features import apply_masks

        with TemporaryDirectory(dir=work, prefix="sift-") as tmp, ThreadPoolExecutor(1) as pool:
            staged = Path(tmp) / "features.db"
            query = pool.submit(extract, staged, False, "features.log")
            mask_people(work, run, rig=False)
            try:
                query.result()
                begin = perf_counter()
                report = apply_masks(staged, work / "feature-masks", names)
                run.seconds["feature-filter"] = round(perf_counter() - begin, 3)
            except (subprocess.CalledProcessError, sqlite3.Error, ValueError) as error:
                # A different COLMAP schema can still use the built-in filter.
                print(f"Retrying native masked SIFT after {error}", flush=True)
                extract(database, True, "features-native.log")
            else:
                staged.replace(database)
                (work / "filtered-features.json").write_text(json.dumps(report, indent=2) + "\n")
    else:
        mask_people(work, run, rig=False)
        extract(database, True, "features.log")
    run(
        "match.log",
        binary,
        "matches_importer",
        "--database_path",
        database,
        "--match_type",
        "pairs",
        "--match_list_path",
        work / "pairs.txt",
        f"--{fm}.use_gpu",
        str(int(use_metal)),
        f"--{fm}.num_threads",
        "8",
    )
    candidates = {}
    bounded = False

    def collect(folder):
        for path in sorted((work / folder).iterdir()):
            if (path / "images.bin").is_file():
                stats = model_info(pycolmap.Reconstruction(path), names)
                if stats:
                    candidates[str(path.relative_to(work))] = stats

    if use_metal and len(names) >= 28:
        calibrated = work / "global.db"
        shutil.copyfile(database, calibrated)
        try:
            run("calibrate.log", binary, "view_graph_calibrator", "--database_path", calibrated)
            mapper = (
                binary,
                "global_mapper",
                "--database_path",
                calibrated,
                "--image_path",
                frames,
                "--GlobalMapper.num_threads",
                "8",
                "--GlobalMapper.random_seed",
                "21",
                "--GlobalMapper.gp_use_gpu",
                "0",
                "--GlobalMapper.gp_max_num_iterations",
                "38",
                "--GlobalMapper.track_required_tracks_per_view",
                "1100",
                "--GlobalMapper.ba_ceres_use_gpu",
                "0",
                "--GlobalMapper.ba_ceres_max_num_iterations",
                "25",
                "--GlobalMapper.keep_max_num_tracks",
                "90000",
                "--GlobalMapper.ba_num_iterations",
                "2",
            )
            if len(names) >= 160:
                try:
                    bounded = bounded_mapping(work, binary, calibrated, names, run, mapper)
                except (
                    subprocess.CalledProcessError,
                    RuntimeError,
                    ValueError,
                    AttributeError,
                ) as exc:
                    print(f"Retrying standard global registration after {exc}", flush=True)
            if not bounded:
                log = "map-standard.log" if (work / "logs/map.log").exists() else "map.log"
                run(log, *mapper, "--output_path", work / "global")
            collect("global")
        except subprocess.CalledProcessError as exc:
            print(f"Global registration failed, retrying incrementally: {exc}", flush=True)
        finally:
            calibrated.unlink(missing_ok=True)
    if not any(reliable(stats) for stats in candidates.values()):
        extra = ["--Mapper.random_seed", "21"] if modern else []
        run(
            "map-incremental.log" if (work / "logs/map.log").exists() else "map.log",
            binary,
            "mapper",
            "--database_path",
            database,
            "--image_path",
            frames,
            "--output_path",
            work / "sparse",
            "--Mapper.num_threads",
            "8",
            "--Mapper.ba_global_frames_ratio",
            "1.35",
            "--Mapper.ba_global_points_ratio",
            "1.35",
            "--Mapper.ba_global_max_num_iterations",
            "35",
            "--Mapper.ba_global_max_refinements",
            "2",
            *extra,
        )
        collect("sparse")
    if not candidates:
        raise ValueError("หาตำแหน่งกล้องที่ต่อเนื่องไม่ได้ กรุณาใช้วิดีโอที่เดินถ่ายให้เห็นวัตถุเดิมจากหลายมุม")
    chosen = max(candidates, key=lambda name: rank(candidates[name]))
    summary = dict(
        backend="metal" if use_metal else "cpu",
        selected=chosen,
        candidates=candidates,
        boundedTriangulation=bounded,
    )
    (work / "registration.json").write_text(json.dumps(summary, indent=2) + "\n")
    if candidates[chosen]["reprojectionPixels"] > 3 or candidates[chosen]["coverage"] < 0.40:
        raise ValueError("ตำแหน่งกล้องไม่ครอบคลุมคลิปหรือมีความคลาดเคลื่อนสูงเกินไป")
    (work / "sparse-model.txt").write_text(chosen + "\n")
    raw = pycolmap.Reconstruction(work / chosen)
    run(
        "undistort.log",
        binary,
        "image_undistorter",
        "--image_path",
        frames,
        "--input_path",
        work / chosen,
        "--output_path",
        work / "colmap",
        "--output_type",
        "COLMAP",
        "--max_image_size",
        str(edge),
    )
    run("undistort-masks.log", sys.executable, "-u", CODE / "mask_video.py", work, "--undistort")
    return raw, sampled["selected"], fps
