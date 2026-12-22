"""Last recovery pass for videos with a mix of flat, distant and close features.

Only a candidate derived from actual masked image coordinates is built here.
The pose solvers never receive matches reserved for independent validation.
"""

from time import perf_counter
import shutil

import cv2
import numpy as np
import pycolmap
from scipy.optimize import least_squares

from loop_closure import balance_parallax
from pose_support import drop_unsupported, recheck_planar_pairs


# Degrees. Distant rays support orientation during the recovery pass.
ANGLE = "0.32"


def improves_revisits(original, candidate):
    """Require new cross-pass evidence even if motion or point counts improve."""
    before = original["validation"]["revisits"]
    after = candidate["validation"]["revisits"]
    return (
        after["pairs"] == before["pairs"]
        and after["pairs"] >= 6
        and after["agreement"] - before["agreement"] >= 0.045
    )


def epipolar_graph(folder, baseline, binary, run, report):
    """Re-test planar matches and solve with both nearby and distant structure."""
    raw = folder / "verified.db"
    start = perf_counter()
    count = recheck_planar_pairs(folder / "database.db", raw)
    run.seconds["resection-verification"] = round(perf_counter() - start, 3)
    report["recheckedPairs"] = count
    if not count:
        return None
    graph = folder / "epipolar"
    graph.mkdir()
    calibrated = graph / "calibrated.db"
    shutil.copyfile(raw, calibrated)
    run(
        "epipolar-calibrate.log",
        binary,
        "view_graph_calibrator",
        "--database_path",
        calibrated,
    )
    report["parallax"] = balance_parallax(calibrated, baseline)
    return graph


def refine_distant(model, clock):
    """Fit existing poses to measured pixels, softly penalizing sudden motion.

    For distant-only tracks, tiny angular errors can put a camera far along a
    viewing ray. Do not regularize nearby views, endpoints, missing views, or
    gaps in the decoded clock. No image or correspondence is added here.
    """
    images = sorted((im for im in model.images.values() if im.has_pose), key=lambda im: im.name)
    if len(images) < 4 or not clock or any(im.name not in clock for im in images):
        return {}
    dt = np.diff([clock[im.name] for im in images])
    if not np.isfinite(dt).all() or dt.min() <= 0:
        return {}
    interval = np.median(dt)
    centers = np.stack([im.projection_center() for im in images])
    velocity = np.diff(centers, axis=0) / dt[:, None]
    scale = np.percentile(np.linalg.norm(velocity, axis=1), 70)
    if not np.isfinite(velocity).all() or scale < 1e-10:
        return {}
    changes = np.linalg.norm(np.diff(velocity, axis=0), axis=1) / scale
    if changes.max() < 1.4:
        return {}
    step = interval * scale
    observed = {}
    # Correcting an outlier can expose a second one beside it. Include one
    # neighbouring pose on each side, preserving the same pixel checks.
    nearby = np.convolve(changes > 0.65, np.ones(3), mode="full")[1:-1] > 0
    for i in np.flatnonzero(nearby) + 1:
        im = images[i]
        if im.num_points3D < 30 or max(dt[i - 1], dt[i]) > 2.5 * interval:
            continue
        matches = [(model.points3D[p.point3D_id].xyz, p.xy) for p in im.points2D if p.has_point3D()]
        xyz, uv = map(np.stack, zip(*matches, strict=True))
        if np.percentile(np.linalg.norm(xyz - centers[i], axis=1), 10) < 100 * step:
            continue
        camera = model.cameras[im.camera_id]
        rotation = im.cam_from_world().rotation.matrix()
        projected = camera.img_from_cam((xyz - centers[i]) @ rotation.T)
        errors = np.linalg.norm(projected - uv, axis=1)
        if np.isfinite(errors).all():
            observed[i] = (camera, rotation, xyz, uv, errors, centers[i].copy())

    changed = {}
    for sweep in range(3):
        for i in sorted(observed, reverse=bool(sweep % 2)):
            left = (centers[i] - centers[i - 1]) / dt[i - 1]
            right = (centers[i + 1] - centers[i]) / dt[i]
            if np.linalg.norm(left - right) <= 0.65 * scale:
                continue
            measured = observed[i]
            result = fit_pose(
                measured, step, scale, centers[i - 1], centers[i + 1], dt[i - 1], dt[i]
            )
            if result is None:
                continue
            center, rotation, error = result
            im = images[i]
            pose = pycolmap.Rigid3d(pycolmap.Rotation3d(rotation), -rotation @ center)
            model.frames[im.frame_id].set_cam_from_world(im.camera_id, pose)
            centers[i] = center
            changed[im.name] = dict(
                points=im.num_points3D, before=float(measured[4].mean()), after=error
            )
    if changed:
        pycolmap.ObservationManager(model).filter_all_points3D(2.5, 0.0)
        model.update_point_3d_errors()
    return changed


def fit_pose(measured, step, scale, prev, following, dt_before, dt_after):
    # Back off temporal influence when the pixels disagree. Each attempt uses
    # the original measurements and keeps the same reprojection thresholds.
    for weight in (0.25, 0.125, 0.0625):
        result = _fit_pose(measured, step, scale, prev, following, dt_before, dt_after, weight)
        if result is not None:
            return result
    return None


def _fit_pose(measured, step, scale, prev, following, dt_before, dt_after, weight):
    camera, rotation, xyz, uv, errors, origin = measured
    weights = np.minimum(1, 1 / np.maximum(errors, 1e-6))[:, None]

    def unpack(x):
        r = cv2.Rodrigues(x[:3])[0] @ rotation
        c = origin + x[3:] * step
        pixels = camera.img_from_cam((xyz - c) @ r.T) - uv
        return c, r, pixels

    def residual(x):
        c, _, pixels = unpack(x)
        change = (c - prev) / dt_before - (following - c) / dt_after
        # A few mismatched nearby rays otherwise carry enough leverage to
        # move a distant-only camera by several frame intervals. Use bounded
        # Geman-McClure reprojection residuals at the mapper rejection scale.
        squared = np.sum(np.square(pixels), axis=1, keepdims=True)
        robust = pixels * weights / np.sqrt(1 + squared / (2.5**2))
        return np.concatenate((robust.ravel(), weight * np.sqrt(len(uv)) * change / scale))

    result = least_squares(residual, np.zeros(6), method="lm", max_nfev=24)
    params = result.x
    travel = np.linalg.norm(params[3:])
    if travel > 3:
        # Bound translation, then re-fit rotation to the actual observations.
        fixed = params[3:] * (3 / travel)
        rotation_fit = least_squares(
            lambda r: residual(np.r_[r, fixed]), params[:3], method="lm", max_nfev=20
        )
        params = np.r_[rotation_fit.x, fixed]
    center, fitted, pixels = unpack(params)
    after = np.linalg.norm(pixels, axis=1)
    valid = after <= 2.5
    if (
        not np.isfinite(after).all()
        or valid.mean() < 0.99
        or after[valid].mean() > errors[valid].mean() + 0.075
        or np.percentile(after, 95) > np.percentile(errors, 95) + 0.22
    ):
        return None
    return center, fitted, float(after[valid].mean())


def resect(work, folder, anchors, count, clock, binary, run, report):
    """Register missing cameras from real 2D-3D matches with fixed anchors first."""
    output = folder / "registered"
    output.mkdir()
    run(
        "resection.log",
        binary,
        "mapper",
        "--input_path",
        anchors,
        "--image_path",
        work / "frames",
        "--database_path",
        folder / "verified.db",
        "--output_path",
        output,
        "--Mapper.multiple_models",
        "0",
        "--Mapper.structure_less_registration_fallback",
        "0",
        "--Mapper.abs_pose_max_error",
        "4",
        "--Mapper.abs_pose_min_num_inliers",
        "20",
        "--Mapper.abs_pose_min_inlier_ratio",
        "0.13",
        "--Mapper.filter_min_tri_angle",
        ANGLE,
        "--Mapper.tri_min_angle",
        ANGLE,
        "--Mapper.ba_global_max_num_iterations",
        "15",
        "--Mapper.ba_global_max_refinements",
        "2",
        "--Mapper.num_threads",
        "5",
        "--Mapper.random_seed",
        "21",
        "--Mapper.fix_existing_frames",
        "1",
        "--Mapper.ba_refine_focal_length",
        "0",
        "--Mapper.ba_refine_extra_params",
        "0",
    )
    if not (output / "images.bin").is_file():
        return None
    model = pycolmap.Reconstruction(output)
    if model.num_reg_frames() < 0.94 * count:
        return None
    start = perf_counter()
    # Refit the measured image tracks with one shared calibrated lens.
    # Filtering by an angle above a degree would drop distant landmarks.
    options = pycolmap.BundleAdjustmentOptions(
        refine_focal_length=False,
        refine_extra_params=False,
        refine_principal_point=False,
        print_summary=False,
        min_track_length=3,
    )
    options.ceres.use_gpu = False
    options.ceres.loss_function_type = pycolmap.LossFunctionType.HUBER
    options.ceres.loss_function_scale = 0.65
    options.ceres.solver_options.num_threads = 6
    options.ceres.solver_options.max_num_iterations = 6
    pycolmap.bundle_adjustment(model, options)
    pycolmap.ObservationManager(model).filter_all_points3D(2.5, 0.0)
    model.update_point_3d_errors()
    report["removedLowSupport"] = drop_unsupported(model)
    if model.num_reg_frames() < 0.94 * count:
        return None
    report["distantRefit"] = refine_distant(model, clock)
    report["removedAfterFit"] = drop_unsupported(model)
    result = work / "resection"
    result.mkdir()
    model.write_binary(result)
    run.seconds["resection-fit"] = round(perf_counter() - start, 3)
    return result
