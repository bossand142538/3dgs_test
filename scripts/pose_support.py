"""Ground perspective poses in measured correspondences before training."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pycolmap

MIN_LANDMARKS = 16


def drop_unsupported(model):
    """Deregister weak frames to a fixed point. Never interpolate a missing pose."""
    manager = pycolmap.ObservationManager(model)
    removed = {}
    while True:
        weak = {
            im.frame_id: (im.name, im.num_points3D)
            for im in model.images.values()
            if im.has_pose and im.num_points3D < MIN_LANDMARKS
        }
        if not weak:
            return removed
        # Removing a frame can invalidate two-view landmarks on other images.
        for frame, (name, count) in weak.items():
            manager.deregister_frame(frame)
            removed[name] = count


def supported_candidate(work, source, count):
    """Keep the raw mapper output and write a separate, supported subset if necessary."""
    model = pycolmap.Reconstruction(source)
    removed = drop_unsupported(model)
    if model.num_reg_frames() < max(3, 0.4 * count):
        return None
    if removed:
        source = work / "supported" / source.relative_to(work)
        source.mkdir(parents=True)
        model.write_binary(source)
        # Binary serialization omits unregistered frames and their observations.
        model = pycolmap.Reconstruction(source)
    if any(not im.has_pose or im.num_points3D < MIN_LANDMARKS for im in model.images.values()):
        raise ValueError("Unsupported perspective frame in training poses")
    return source, model, removed


def recheck_planar_pairs(database, destination):
    """Re-estimate epipolar support where a dominant plane can hide parallax.

    An almost stationary distant background can win a homography test while
    nearby objects move in the image. Use the actual masked matches and the
    uncalibrated fundamental matrix test. Keep the original database immutable.
    """
    if destination.exists():
        raise FileExistsError(destination)
    with (
        closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as source,
        closing(sqlite3.connect(destination)) as db,
    ):
        source.backup(db)
        cameras = db.execute("SELECT model, width, height, params FROM cameras").fetchall()
        if len(cameras) != 1 or cameras[0][0] != int(pycolmap.CameraModelId.SIMPLE_RADIAL):
            return 0
        _, width, height, params = cameras[0]
        camera = pycolmap.Camera.create_from_model_name(
            1, "SIMPLE_RADIAL", np.frombuffer(params, "<f8")[0], width, height
        )
        camera.has_prior_focal_length = False
        pairs = db.execute(
            """SELECT p.pair_id, p.rows, m.data FROM two_view_geometries p
               JOIN matches m USING(pair_id) WHERE p.config=? AND m.rows>=40""",
            (int(pycolmap.TwoViewGeometryConfiguration.PLANAR_OR_PANORAMIC),),
        ).fetchall()
        if not pairs:
            return 0
        keypoints = {
            idx: np.ascontiguousarray(np.frombuffer(data, "<f4").reshape(-1, n)[:, :2], "f8")
            for idx, n, data in db.execute(
                "SELECT image_id, cols, data FROM keypoints WHERE rows>0"
            )
        }
        options = pycolmap.TwoViewGeometryOptions(max_H_inlier_ratio=1.0, use_degensac=True)
        options.ransac.random_seed = 21
        options.ransac.max_error = 2.0

        def recheck(job):
            key, previous, data = job
            left, right = divmod(key, 2**31 - 1)
            matches = np.frombuffer(data, "<u4").reshape(-1, 2)
            first, second = keypoints[left], keypoints[right]
            if (matches.max(0) >= [len(first), len(second)]).any():
                raise ValueError("Correspondence outside the masked feature set")
            pair = pycolmap.estimate_two_view_geometry(
                camera, first, camera, second, matches, options
            )
            if (
                pair.config != int(pycolmap.TwoViewGeometryConfiguration.UNCALIBRATED)
                or pair.F is None
                or not np.isfinite(pair.F).all()
                or len(pair.inlier_matches) < max(20, 0.93 * previous)
            ):
                return None
            return (
                len(pair.inlier_matches),
                pair.inlier_matches.astype("<u4").tobytes(),
                pair.config,
                pair.F.astype("<f8").tobytes(),
                None if pair.H is None else pair.H.astype("<f8").tobytes(),
                key,
            )

        with ThreadPoolExecutor(4) as pool, db:
            replacements = [v for v in pool.map(recheck, pairs) if v is not None]
            db.executemany(
                """UPDATE two_view_geometries SET rows=?, data=?, config=?, F=?, H=?,
                   E=NULL, qvec=NULL, tvec=NULL WHERE pair_id=?""",
                replacements,
            )
        return len(replacements)


def extend_poses(work, binary, run, anchors, report):
    """Recover cameras by real 2D–3D resection, followed by bundle adjustment."""
    with TemporaryDirectory(dir=work, prefix="epipolar-") as folder:
        retry = Path(folder) / "verified.db"
        start = perf_counter()
        report["pairs"] = recheck_planar_pairs(work / "database.db", retry)
        run.seconds["verify-parallax"] = round(perf_counter() - start, 3)
        if not report["pairs"]:
            return None
        destination = work / "relocalized"
        destination.mkdir()
        run(
            "map-relocalized.log",
            binary,
            "mapper",
            "--input_path",
            anchors,
            "--database_path",
            retry,
            "--image_path",
            work / "frames",
            "--output_path",
            destination,
            "--Mapper.multiple_models",
            "0",
            "--Mapper.structure_less_registration_fallback",
            "0",
            "--Mapper.abs_pose_max_error",
            "4",
            "--Mapper.abs_pose_min_num_inliers",
            "24",
            "--Mapper.abs_pose_min_inlier_ratio",
            "0.14",
            "--Mapper.filter_min_tri_angle",
            "0.85",
            "--Mapper.tri_min_angle",
            "0.85",
            "--Mapper.ba_global_frames_ratio",
            "1.3",
            "--Mapper.ba_global_points_ratio",
            "1.4",
            "--Mapper.ba_global_max_num_iterations",
            "26",
            "--Mapper.ba_global_max_refinements",
            "2",
            "--Mapper.num_threads",
            "5",
            "--Mapper.random_seed",
            "21",
        )
        return destination if (destination / "images.bin").is_file() else None
