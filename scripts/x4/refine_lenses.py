"""Validate a small correction to factory fisheye calibration before projection.

Both candidates use the same raw feature detections. A reserved set of complete
tracks takes no part in either fit. Score each detection using a 3D point
triangulated from the other observations on its track. All photometric holdout
times are also excluded from this calibration experiment.
"""

import json
import numpy as np
import pycolmap as pc
from video_sampling import holdout_positions
from x4.stereo_seeds import capture


def angular_grid(params):
    """Signed sensor radius and derivative out to the physical mask limit."""
    theta = np.linspace(0.0, np.deg2rad(93.5), 192)
    radial = theta.copy()
    slope = np.ones_like(theta)
    for i, k in enumerate(params[4:], 1):
        radial += k * theta ** (2 * i + 1)
        slope += k * (2 * i + 1) * theta ** (2 * i)
    return radial[:, None] * np.array(params[:2]), slope


def plausible(before, after):
    """Reject ill-conditioned estimates, including extrapolation at the lens rim."""
    a, b = np.asarray(before), np.asarray(after)
    if (
        a.shape != (8,)
        or b.shape != (8,)
        or not np.isfinite([a, b]).all()
        or min(*a[:2], *b[:2]) < 1
        or not np.array_equal(a[2:4], b[2:4])
        or np.max(np.abs(b[:2] / a[:2] - 1)) > 0.02
    ):
        return False
    left, initial = angular_grid(a)
    right, corrected = angular_grid(b)
    return bool(
        corrected.min() > 0.5
        and np.max(np.abs(initial - corrected)) < 0.35
        and np.max(np.abs(left - right)) < 6.0
    )


def adjust(model, refine):
    options = pc.BundleAdjustmentOptions()
    options.refine_focal_length = refine
    options.refine_extra_params = refine
    options.refine_principal_point = False
    options.refine_sensor_from_rig = True
    options.ceres.loss_function_type = pc.LossFunctionType.SOFT_L1
    options.ceres.loss_function_scale = 0.7
    # Two synchronized sensors share a single pose in each X4 frame.
    # Ceres selects its solver by image count, so use the rig frame budget.
    if hasattr(options.ceres, "max_num_images_direct_sparse_cpu_solver"):
        options.ceres.max_num_images_direct_sparse_cpu_solver = 2000
    options.ceres.solver_options.num_threads = 5
    options.ceres.solver_options.max_num_iterations = 35
    options.print_summary = False
    pc.bundle_adjustment(model, options)
    model.update_point_3d_errors()


def triangulate_others(eyes, rays, groups):
    """Closest point to the other rays, refusing nearly parallel configurations."""
    n = int(np.max(groups)) + 1
    system = np.eye(3) - rays[:, :, None] * rays[:, None, :]
    rhs = system @ eyes[..., None]
    total = np.zeros((n, 3, 3))
    vector = np.zeros((n, 3, 1))
    np.add.at(total, groups, system)
    np.add.at(vector, groups, rhs)
    total = total[groups] - system
    vector = vector[groups] - rhs
    valid = np.linalg.eigvalsh(total)[:, 0] > 0.0005
    xyz = np.zeros_like(eyes)
    xyz[valid] = np.linalg.solve(total[valid], vector[valid])[..., 0]
    return xyz, valid


def validation_tracks(model):
    """Retain complete long tracks and at most one detection per physical time."""
    candidates = sorted(
        k for k, p in model.points3D.items() if p.track.length() >= 6 and p.error < 2.0
    )
    if len(candidates) < 500:
        return {}, {}
    selected = np.random.default_rng(0).choice(
        candidates, min(len(candidates) // 5, 4000), replace=False
    )
    reserved = {}
    observations = {}
    for pid in selected:
        by_time = {}
        for element in model.points3D[int(pid)].track.elements:
            im = model.images[element.image_id]
            cam = model.cameras[im.camera_id]
            xy = im.points2D[element.point2D_idx].xy.copy()
            if np.linalg.norm((xy - cam.params[2:4]) / cam.params[:2]) > 1.55:
                continue
            by_time.setdefault(capture(im.name), (im.image_id, xy))
        if len(by_time) < 5:
            continue
        group = len(reserved)
        reserved[int(pid)] = group
        for image, coords in by_time.values():
            observations.setdefault(image, []).append((group, *coords))
    return reserved, {key: np.asarray(items) for key, items in observations.items()}


def score(model, observations):
    rays, eyes, groups = [], [], []
    for index, rows in observations.items():
        im = model.images[index]
        xy = model.cameras[im.camera_id].cam_from_img(rows[:, 1:])
        local = np.column_stack([xy, np.ones(len(xy))])
        local /= np.linalg.norm(local, axis=1, keepdims=True)
        rays.append(local @ im.cam_from_world().rotation.matrix())
        eyes.append(np.repeat(im.projection_center()[None], len(rows), axis=0))
        groups.append(rows[:, 0].astype(int))
    xyz, valid = triangulate_others(
        np.concatenate(eyes), np.concatenate(rays), np.concatenate(groups)
    )
    result = {}
    first = 0
    for index, rows in observations.items():
        im = model.images[index]
        camera = model.cameras[im.camera_id]
        part = slice(first, first + len(rows))
        local = im.cam_from_world() * xyz[part]
        usable = valid[part] & (local[:, 2] > 0)
        residual = np.full(len(rows), 4.0)
        if usable.any():
            measured = camera.img_from_cam(local[usable])
            residual[usable] = np.linalg.norm(measured - rows[usable, 1:], axis=1)
        result.setdefault(im.name.split("/")[0], []).append(residual)
        first += len(rows)
    return {lens: statistics(np.concatenate(values)) for lens, values in result.items()}


def statistics(errors):
    e = np.minimum(np.nan_to_num(errors, nan=4.0), 4.0)
    return dict(
        count=len(e),
        median=float(np.median(e)),
        p90=float(np.percentile(e, 90)),
        rms=float(np.sqrt(np.mean(e**2))),
    )


def accept(before, after):
    if set(before) != set(after) or set(before) != {"a", "b"}:
        return False
    for lens in before:
        a, b = before[lens], after[lens]
        for stats in (a, b):
            values = np.array([stats[k] for k in ("median", "rms", "p90")])
            if not np.isfinite(values).all() or (values < 0).any():
                return False
        if a["count"] < 400 or b["count"] != a["count"]:
            return False
        if (
            b["median"] > 0.98 * a["median"]
            or b["rms"] > 0.99 * a["rms"]
            or b["p90"] > 1.01 * a["p90"]
        ):
            return False
    return True


def fit(raw):
    """Return a new calibrated reconstruction only on a supported improvement."""
    frames = {capture(im.name): im.frame_id for im in raw.images.values() if im.has_pose}
    times = sorted(frames)
    report = dict(
        applied=False, registered=len(frames), factory=float(raw.compute_mean_reprojection_error())
    )
    if (
        len(frames) < 15
        or len(raw.cameras) != 2
        or any(c.model_name != "OPENCV_FISHEYE" or c.width != 1600 for c in raw.cameras.values())
    ):
        return raw, dict(report, reason="insufficient calibrated pairs")
    held = [times[i] for i in holdout_positions(len(times))]
    report["withheld"] = sorted(held)
    baseline = pc.Reconstruction(raw)
    for t in held:
        baseline.deregister_frame(frames[t])
    reserved, observations = validation_tracks(baseline)
    report["reservedTracks"] = len(reserved)
    if len(reserved) < 100:
        return raw, dict(report, reason="insufficient independent tracks")
    for pid in reserved:
        baseline.delete_point3D(pid)
    candidate = pc.Reconstruction(baseline)
    adjust(baseline, False)
    adjust(candidate, True)
    if not all(plausible(c.params, candidate.cameras[k].params) for k, c in raw.cameras.items()):
        return raw, dict(report, reason="unsafe extrapolation at the rim")
    report["before"] = score(baseline, observations)
    report["after"] = score(candidate, observations)
    if not accept(report["before"], report["after"]):
        return raw, dict(report, reason="independent reprojections did not improve on both lenses")
    updated = pc.Reconstruction(raw)
    for k, c in candidate.cameras.items():
        updated.cameras[k].params = c.params.copy()
    # Ordinary SfM still registers all camera poses. The chosen intrinsics
    # remain locked and no validation photograph is used by the colour model.
    adjust(updated, False)
    report["refitted"] = float(updated.compute_mean_reprojection_error())
    if not (0 < report["refitted"] < report["factory"]):
        return raw, dict(report, reason="inconsistent final camera fit")
    report["applied"] = True
    return updated, report


def calibration(raw, rig):
    """The two physical camera IDs may differ between COLMAP runs."""
    calibrated = json.loads(json.dumps(rig))
    params = {}
    for image in raw.images.values():
        if not image.has_pose:
            continue
        folder = image.name.split("/", 1)[0] + "/"
        camera = raw.cameras[image.camera_id]
        if params.setdefault(folder, camera.params.tolist()) != camera.params.tolist():
            raise ValueError("Inconsistent intrinsics within a physical sensor")
    if set(params) != {"a/", "b/"}:
        raise ValueError("Incomplete physical camera pair")
    if sorted(c["image_prefix"] for c in calibrated[0]["cameras"]) != sorted(params):
        raise ValueError("The calibrated rig must specify both physical cameras once")
    for camera in calibrated[0]["cameras"]:
        camera["camera_params"] = params[camera["image_prefix"]]
    return calibrated


def check_review(report, held):
    if "withheld" in report and report["withheld"] != sorted(held):
        raise ValueError("Lens review and training reserved different exposures")
    if report["applied"] and (
        "withheld" not in report
        or report["reservedTracks"] < 100
        or not accept(report["before"], report["after"])
        or not 0 < report["refitted"] < report["factory"]
    ):
        raise ValueError("Lens correction lacks independent support")


def verify(sfm, held):
    """Cross-check the selected physical cameras against the recorded lens trial."""
    report = json.loads((sfm / "lens-review.json").read_text())
    check_review(report, held)
    applied = report["applied"]
    factory = sfm / "factory-sparse"
    original = sfm / "factory-rig.json"
    if factory.is_dir() != applied or original.is_file() != applied:
        raise ValueError("Factory lens backup disagrees with the accepted camera model")
    if not applied:
        return
    rig = json.loads((sfm / "calibrated-rig.json").read_text())
    initial = json.loads(original.read_text())
    mapped = pc.Reconstruction(sfm / "sparse/0")
    raw = max(
        (pc.Reconstruction(d) for d in factory.iterdir() if (d / "images.bin").is_file()),
        key=lambda model: model.num_reg_frames(),
    )
    if (
        calibration(raw, initial) != initial
        or calibration(mapped, initial) != rig
        or raw.num_reg_frames() != report["registered"]
        or not np.isclose(raw.compute_mean_reprojection_error(), report["factory"])
        or not np.isclose(mapped.compute_mean_reprojection_error(), report["refitted"])
        or {i.name for i in raw.images.values() if i.has_pose}
        != {i.name for i in mapped.images.values() if i.has_pose}
        or not all(plausible(c.params, mapped.cameras[k].params) for k, c in raw.cameras.items())
    ):
        raise ValueError("Saved physical cameras disagree with the accepted calibration")
    # Count support from the mapper's original tracks. A second fit would
    # include small solver-dependent numerical differences.
    frames = {capture(im.name): im.frame_id for im in raw.images.values() if im.has_pose}
    for t in sorted(held):
        raw.deregister_frame(frames[t])
    reserved, observations = validation_tracks(raw)
    counts = {"a": 0, "b": 0}
    for image, rows in observations.items():
        counts[raw.images[image].name.split("/")[0]] += len(rows)
    if len(reserved) != report["reservedTracks"] or any(
        counts[key] != report["before"][key]["count"] for key in counts
    ):
        raise ValueError("Lens calibration support differs from the original detections")


def apply(sfm, raw):
    """Preserve the mapper result and publish only one model for all later projections."""
    adjusted, report = fit(raw)
    if report["applied"]:
        factory = sfm / "calibrated-rig.json"
        original = json.loads(factory.read_text())
        rig = calibration(adjusted, original)
        if calibration(raw, original) != original:
            raise ValueError("The factory calibration differs from the mapped cameras")
        if any((sfm / p).exists() for p in ("factory-sparse", "factory-rig.json", "refined")):
            raise FileExistsError("Lens refinement requires a fresh reconstruction")
        destination = sfm / "refined/0"
        destination.mkdir(parents=True)
        adjusted.write(destination)
        if calibration(pc.Reconstruction(destination), rig) != rig:
            raise ValueError("Saved model and camera calibration differ")
        (sfm / "sparse").rename(sfm / "factory-sparse")
        factory.rename(sfm / "factory-rig.json")
        factory.write_text(json.dumps(rig, indent=2, allow_nan=False) + "\n")
        destination.parent.rename(sfm / "sparse")
    with (sfm / "lens-review.json").open("x") as out:
        out.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return adjusted
