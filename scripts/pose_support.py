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


def perspective_times(sample):
    """Only physical timestamps can distinguish fast motion from uneven sampling."""
    from source_clock import capture_times

    if sample.get("clock") != "decoded" or sample.get("paired"):
        return {}
    return {f"frame_{i:05d}.jpg": t for i, t in capture_times(sample).items()}


def isolated_pose_errors(model, timeline):
    """Flag a weak, one-sided detour only when neighbours share stable landmarks.

    Real reversals and rotations are allowed. A high speed alone, a gap alone,
    or an unobstructed view shared with both sides never warrants removal.
    """
    if not timeline or len(timeline) < 48:
        return {}
    images = sorted((im for im in model.images.values() if im.has_pose), key=lambda im: im.name)
    if len(images) < 0.94 * len(timeline) or any(im.name not in timeline for im in images):
        return {}
    order = {name: i for i, name in enumerate(sorted(timeline))}
    dt = np.diff([timeline[im.name] for im in images])
    if not np.isfinite(dt).all() or dt.min() <= 0:
        return {}
    delta = np.diff([im.projection_center() for im in images], axis=0)
    distance = np.linalg.norm(delta, axis=1)
    speeds = distance / dt
    scale = np.percentile(speeds, 70)
    if not np.isfinite(speeds).all() or scale < 1e-10 or speeds.max() < 9 * scale:
        return {}
    speeds /= scale
    support = [im.num_points3D for im in images]

    def landmarks(views):
        return {p.point3D_id for im in views for p in im.points2D if p.has_point3D()}

    found = {}
    for i in range(3, len(images) - 3):
        incoming, outgoing = speeds[i - 1 : i + 1]
        if max(incoming, outgoing) < 9 or min(incoming, outgoing) < 3:
            continue
        if support[i] >= 4 * MIN_LANDMARKS or support[i] * 4 > np.median(support[i - 3 : i + 4]):
            continue
        if order[images[i + 1].name] - order[images[i - 1].name] > 4:
            continue
        chord = np.linalg.norm(delta[i - 1] + delta[i])
        if chord > 0.2 * (distance[i - 1] + distance[i]) or chord > 3 * scale * (dt[i - 1] + dt[i]):
            continue
        before = landmarks(images[i - 3 : i])
        after = landmarks(images[i + 1 : i + 4])
        current = landmarks([images[i]])
        shared = len(before & after)
        if shared < 2 * MIN_LANDMARKS:
            continue
        # Include remote revisits too. Local masks or fast rotations can
        # temporarily hide good tracks which reappear later in the clip.
        earlier, later = set(), set()
        for point in current:
            for occurrence in model.points3D[point].track.elements:
                other = model.images[occurrence.image_id].name
                if other < images[i].name:
                    earlier.add(point)
                elif other > images[i].name:
                    later.add(point)
        if earlier and later:
            continue
        found[images[i].name] = dict(
            landmarks=support[i], sharedAcross=shared,
            sharedBefore=len(earlier), sharedAfter=len(later),
            speedIn=float(incoming), speedOut=float(outgoing),
        )
    # A repeated pattern is evidence of a larger registration problem.
    return found if len(found) <= max(1, len(images) // 100) else {}


def supported_candidate(work, source, count, *, timeline=None, motion_report=None):
    """Keep the raw mapper output and write a separate, supported subset if necessary."""
    model = pycolmap.Reconstruction(source)
    removed = drop_unsupported(model)
    if model.num_reg_frames() < max(3, 0.4 * count):
        return None
    isolated = isolated_pose_errors(model, timeline)
    if isolated:
        manager = pycolmap.ObservationManager(model)
        for im in list(model.images.values()):
            if im.has_pose and im.name in isolated:
                manager.deregister_frame(im.frame_id)
        if drop_unsupported(model) or model.num_reg_frames() < 0.94 * count:
            # Reject any cascading change. Keep the original support filter.
            return supported_candidate(work, source, count)
        if motion_report is not None:
            motion_report.update(isolated)
    if removed or isolated:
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
