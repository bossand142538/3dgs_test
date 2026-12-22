"""Automated perspective keyframes, masked SfM and calibrated mask remapping."""

import json
import os
import shutil
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pycolmap
from pose_support import MIN_LANDMARKS, extend_poses, perspective_times, supported_candidate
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
        minimumLandmarks=min(im.num_points3D for im in images),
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
        and stats.get("minimumLandmarks", MIN_LANDMARKS) >= MIN_LANDMARKS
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


def well_constrained(stats):
    return reliable(stats) and stats["meanTrackLength"] >= 3 and stats["reprojectionPixels"] <= 0.9


def accept_triangulation(coarse, refined):
    """Only take the fast path when it retains the tracks and camera coverage."""
    return (
        refined is not None
        and well_constrained(refined)
        and refined["coverage"] >= coarse["coverage"]
        and refined["points"] >= coarse["points"]
    )


def bounded_mapping(
    work, binary, database, names, run, mapper, initial, *, frames=None, prefix="", timeline=None
):
    """Use a single triangulation pass on well-connected long camera paths."""
    poses = work / "poses"
    poses.mkdir()
    run(
        prefix + "map.log",
        *mapper,
        "--output_path",
        poses,
        "--GlobalMapper.skip_retriangulation",
        "1",
    )
    source = poses / "0"
    if not (source / "images.bin").is_file():
        return False
    motion = {}
    supported = supported_candidate(
        work, source, len(names), timeline=timeline, motion_report=motion
    )
    if not supported:
        return False
    source, cameras, rejected = supported
    coarse = model_info(cameras, names)
    del cameras, supported
    if coarse is None:
        return False
    initial[str(source.relative_to(work))] = dict(coarse, removedLowSupport=rejected, removedIsolated=motion)
    if not reliable(coarse):
        return False

    # Start from all matched points. Keep the measured pose set available if
    # retriangulation invalidates cameras. Colours are recomputed later using
    # unmasked observations outside the held-out captures.
    points = work / "triangulated"
    points.mkdir()
    run(
        prefix + "triangulate.log",
        binary,
        "point_triangulator",
        "--database_path",
        database,
        "--image_path",
        frames or work / "frames",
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
    run.seconds[prefix + "joint-adjustment"] = round(perf_counter() - start, 3)
    refined = model_info(model, names)
    if not accept_triangulation(coarse, refined):
        return False
    output = work / "global/0"
    output.mkdir()
    model.write(output)
    return True


def global_mapper(binary, calibrated, frames, threads=8, *, distant=False):
    # This extra solver budget is reserved for the last, independently
    # validated attempt. Small angular baselines can still constrain rotation.
    geometry = ()
    if distant:
        from loop_resection import ANGLE

        geometry = (
            "--GlobalMapper.min_tri_angle_deg", ANGLE,
            "--GlobalMapper.tri_min_angle", ANGLE,
        )
    return (
        binary,
        "global_mapper",
        "--database_path",
        calibrated,
        "--image_path",
        frames,
        "--GlobalMapper.num_threads",
        str(threads),
        "--GlobalMapper.random_seed",
        "21",
        "--GlobalMapper.gp_use_gpu",
        "0",
        "--GlobalMapper.gp_max_num_iterations",
        "85" if distant else "38",
        *geometry,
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


def review_registration(work, binary, names, sampled, run, chosen, candidates):
    """A failed or inferior second reconstruction must leave the first intact."""
    import loop_closure as loops

    times = sampled.get("times", [])
    baseline = pycolmap.Reconstruction(work / chosen)
    movement = loops.dynamics(baseline, names, times)
    if not loops.needs_review(candidates[chosen], movement):
        return chosen
    evidence = dict(original=dict(geometry=candidates[chosen], motion=movement), accepted=False)
    try:
        with TemporaryDirectory(dir=work, prefix="revisit-") as temp:
            folder = Path(temp)
            build_revisits(work, folder, binary, names, run, evidence)
            observations = None
            for tag in ("revisit", "parallax", "resection"):
                if tag == "parallax":
                    start = perf_counter()
                    report = loops.balance_parallax(folder / "calibrated.db", baseline)
                    run.seconds["parallax-filter"] = round(perf_counter() - start, 3)
                    evidence["parallax"] = report
                    if not report["pairs"]:
                        continue
                if tag == "resection":
                    if evidence["proposedPairs"] < 6 or not perspective_times(sampled):
                        continue
                    trial, stats = recover_revisits(
                        work, folder, binary, names, run, evidence, baseline, sampled
                    )
                else:
                    trial, stats = solve_revisits(work, folder, binary, names, run, evidence, tag)
                if trial is None:
                    continue
                candidate = pycolmap.Reconstruction(work / trial)
                proposed = dict(
                    geometry=stats,
                    motion=loops.dynamics(candidate, names, times),
                    reliable=reliable(stats),
                )
                evidence[tag + "Attempt"] = proposed
                if not proposed["reliable"]:
                    continue
                if observations is None:
                    observations = validate_revisits(folder, binary, names, run, evidence)
                    evidence["original"]["validation"] = loops.consistency(baseline, observations)
                proposed["validation"] = loops.consistency(candidate, observations)
                if tag == "resection":
                    from loop_resection import improves_revisits

                    if not improves_revisits(evidence["original"], proposed):
                        continue
                if loops.prefer_revisit(evidence["original"], proposed):
                    # The training model and its database must have the same
                    # image IDs. Never promote the validation copy.
                    (folder / "database.db").replace(work / "database.db")
                    candidates[trial] = stats
                    chosen = trial
                    evidence.update(candidate=proposed, accepted=True)
                    break
    except (
        AttributeError,
        IndexError,
        KeyError,
        RuntimeError,
        ValueError,
        OSError,
        sqlite3.Error,
        subprocess.CalledProcessError,
    ) as exc:
        evidence["failed"] = type(exc).__name__
        print(f"Keeping original camera registration after revisit check: {exc}", flush=True)
    evidence["selected"] = chosen
    (work / "loop-closure.json").write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n")
    print(f"Camera registration: {chosen}", flush=True)
    return chosen


def match_revisits(run, binary, database, pairs, log):
    run(
        log,
        binary,
        "matches_importer",
        "--database_path",
        database,
        "--match_type",
        "pairs",
        "--match_list_path",
        pairs,
        "--FeatureMatching.use_gpu",
        "1",
        "--FeatureMatching.num_threads",
        "7",
        "--SiftMatching.max_ratio",
        "0.79",
        "--TwoViewGeometry.random_seed",
        "21",
        "--TwoViewGeometry.min_num_inliers",
        "20",
        "--TwoViewGeometry.max_error",
        "2.5",
        "--TwoViewGeometry.use_degensac",
        "1",
    )


def build_revisits(work, folder, binary, names, run, evidence):
    """Match weak texture at source resolution and revisit visually similar areas."""
    from masked_features import apply_masks
    from loop_closure import checks, retrieve

    duplicate = folder / "database.db"
    frames = work / "frames"
    run(
        "revisit-features.log",
        binary,
        "feature_extractor",
        "--database_path",
        duplicate,
        "--image_path",
        frames,
        "--ImageReader.single_camera",
        "1",
        "--ImageReader.camera_model",
        "SIMPLE_RADIAL",
        "--FeatureExtraction.use_gpu",
        "1",
        "--FeatureExtraction.num_threads",
        "6",
        "--FeatureExtraction.max_image_size",
        "1920",
        "--SiftExtraction.max_num_features",
        "6144",
        "--SiftExtraction.peak_threshold",
        "0.0038",
    )
    start = perf_counter()
    evidence["features"] = apply_masks(duplicate, work / "feature-masks", names, canonical=True)
    proposals = retrieve(duplicate, names)
    run.seconds["revisit-retrieval"] = round(perf_counter() - start, 3)
    used = sorted(set(match_pairs(names)).union(proposals))
    evidence["proposedPairs"] = len(proposals)
    path = folder / "pairs.txt"
    path.write_text("".join(f"{a} {b}\n" for a, b in used))
    match_revisits(run, binary, duplicate, path, "revisit-match.log")
    validation = checks(names, proposals, used, duplicate)
    evidence["validationPairs"] = validation
    calibrated = folder / "calibrated.db"
    shutil.copyfile(duplicate, calibrated)
    run("revisit-calibrate.log", binary, "view_graph_calibrator", "--database_path", calibrated)


def solve_revisits(work, folder, binary, names, run, evidence, tag):
    frames = work / "frames"
    calibrated = folder / "calibrated.db"
    destination = work / tag
    (destination / "global").mkdir(parents=True)
    mapper = global_mapper(binary, calibrated, frames, threads=6, distant=tag == "epipolar")
    initial = {}
    refined = bounded_mapping(
        destination,
        binary,
        calibrated,
        names,
        run,
        mapper,
        initial,
        frames=frames,
        prefix=tag + "-",
        timeline=perspective_times(json.loads((work / "sampling.json").read_text())),
    )
    evidence[tag + "Initial"] = initial
    if not refined:
        if not initial:
            return None, None
        source, stats = next(iter(initial.items()))
        return tag + "/" + source, stats
    result = destination / "global/0"
    stats = model_info(pycolmap.Reconstruction(result), names)
    return (str(result.relative_to(work)), stats) if stats else (None, None)


def recover_revisits(work, folder, binary, names, run, evidence, baseline, sample):
    """Try a measured resection only after the two cheaper camera passes fail."""
    from loop_resection import epipolar_graph, resect

    report = evidence["resection"] = {}
    graph = epipolar_graph(folder, baseline, binary, run, report)
    if graph is None:
        return None, None
    trial, stats = solve_revisits(work, graph, binary, names, run, evidence, "epipolar")
    if trial is None or stats["coverage"] < 0.80 or stats["reprojectionPixels"] > 1.4:
        return None, None
    report["anchors"] = stats["registered"]
    result = resect(
        work, folder, work / trial, len(names), perspective_times(sample), binary, run, report
    )
    if result is None:
        return None, None
    measured = model_info(pycolmap.Reconstruction(result), names)
    return (result.name, measured) if measured else (None, None)


def validate_revisits(folder, binary, names, run, evidence):
    from loop_closure import observed_pairs

    unused = evidence["validationPairs"]
    if not unused:
        return []
    check = folder / "check.db"
    shutil.copyfile(folder / "database.db", check)
    path = folder / "validation.txt"
    path.write_text("".join(f"{a} {b}\n" for a, b in unused))
    match_revisits(run, binary, check, path, "revisit-audit.log")
    return list(observed_pairs(check, names, unused))


def undistort(binary, frames, registered, output, edge):
    """Use the same pinhole projection when independently replaying a capture."""
    return (
        binary,
        "image_undistorter",
        "--image_path",
        frames,
        "--input_path",
        registered,
        "--output_path",
        output,
        "--output_type",
        "COLMAP",
        "--max_image_size",
        str(edge),
    )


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
    timeline = perspective_times(sampled)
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
        from masked_features import apply_masks

        with TemporaryDirectory(dir=work, prefix="sift-") as tmp, ThreadPoolExecutor(1) as pool:
            staged = Path(tmp) / "features.db"
            query = pool.submit(extract, staged, False, "features.log")
            mask_people(work, run, rig=False)
            try:
                query.result()
                begin = perf_counter()
                report = apply_masks(staged, work / "feature-masks", names, canonical=True)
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
        *(["--TwoViewGeometry.random_seed", "21"] if use_metal and modern else []),
    )
    candidates = {}
    initial = {}
    bounded = False
    recovery = {}

    def supported(path):
        motion = {}
        result = supported_candidate(
            work, path, len(names), timeline=timeline, motion_report=motion
        )
        if result is None:
            return None
        safe, model, removed = result
        stats = model_info(model, names)
        if stats is None:
            return None
        stats["removedLowSupport"] = removed
        stats["removedIsolated"] = motion
        return str(safe.relative_to(work)), stats

    def collect(folder):
        for path in sorted((work / folder).iterdir()):
            if (path / "images.bin").is_file():
                candidate = supported(path)
                if candidate:
                    candidates[candidate[0]] = candidate[1]

    def retry_parallax(seed):
        # Try once with the earlier, observed poses. A failed attempt must
        # leave the regular mapper and its original database available.
        if not seed or recovery or not modern:
            return
        anchor, evidence = seed
        if not evidence["removedLowSupport"] or evidence["points"] < 250:
            return
        recovery.update(anchor=anchor, evidence=evidence)
        try:
            result = extend_poses(work, binary, run, work / anchor, recovery)
            if result:
                candidate = supported(result)
                if candidate:
                    candidates[candidate[0]] = candidate[1]
        except (
            AttributeError,
            KeyError,
            RuntimeError,
            ValueError,
            sqlite3.Error,
            subprocess.CalledProcessError,
        ) as exc:
            recovery["failed"] = type(exc).__name__
            print(
                f"Could not re-localize missing views, continuing with original pairs: {exc}",
                flush=True,
            )

    if use_metal and len(names) >= 28:
        calibrated = work / "global.db"
        shutil.copyfile(database, calibrated)
        try:
            run("calibrate.log", binary, "view_graph_calibrator", "--database_path", calibrated)
            mapper = global_mapper(binary, calibrated, frames)
            if len(names) >= 160:
                try:
                    bounded = bounded_mapping(
                        work, binary, calibrated, names, run, mapper, initial, timeline=timeline
                    )
                except (
                    subprocess.CalledProcessError,
                    RuntimeError,
                    ValueError,
                    AttributeError,
                ) as exc:
                    print(f"Retrying standard global registration after {exc}", flush=True)
            if not bounded and initial:
                seed = next(iter(initial.items()))
                # A failed retriangulation does not invalidate the measured
                # anchors. Preserve them before starting any optional retry.
                if well_constrained(seed[1]):
                    candidates[seed[0]] = seed[1]
                elif not reliable(seed[1]):
                    retry_parallax(seed)
            if not bounded and not any(reliable(v) for v in candidates.values()):
                log = "map-standard.log" if (work / "logs/map.log").exists() else "map.log"
                run(log, *mapper, "--output_path", work / "global")
            collect("global")
            if candidates and not any(reliable(v) for v in candidates.values()):
                retry_parallax(max(candidates.items(), key=lambda item: rank(item[1])))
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
    if mode != "preview" and modern and use_metal and len(names) >= 48:
        chosen = review_registration(work, binary, names, sampled, run, chosen, candidates)
    summary = dict(
        backend="metal" if use_metal else "cpu",
        selected=chosen,
        candidates=candidates,
        initial=initial,
        boundedTriangulation=bounded,
        relocalization=recovery,
    )
    (work / "registration.json").write_text(json.dumps(summary, indent=2) + "\n")
    if candidates[chosen]["reprojectionPixels"] > 3 or candidates[chosen]["coverage"] < 0.40:
        raise ValueError("ตำแหน่งกล้องไม่ครอบคลุมคลิปหรือมีความคลาดเคลื่อนสูงเกินไป")
    (work / "sparse-model.txt").write_text(chosen + "\n")
    raw = pycolmap.Reconstruction(work / chosen)
    run("undistort.log", *undistort(binary, frames, work / chosen, work / "colmap", edge))
    run("undistort-masks.log", sys.executable, "-u", CODE / "mask_video.py", work, "--undistort")
    return raw, sampled["selected"], fps
