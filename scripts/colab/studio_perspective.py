"""Calibrate a single-lens recording and produce masked pinhole targets for CUDA 3DGS."""

import math
import subprocess
import time
from pathlib import Path

import cv2
import gpu_prepare_solver as ceres
import numpy as np
import pycolmap as pc
from gpu_prepare import feature_log, observed_sift
from gpu_prepare_projection import validate
from prepare import run
from video_sampling import rate_sampling_plan


def decode(source, sfm, stream, plan, cuda, edge=1600):
    """Select on-device before downloading each retained frame, if NVDEC is usable."""
    dest = sfm / "images/main"
    dest.mkdir(parents=True, exist_ok=True)
    modern = b"-fps_mode" in subprocess.check_output(
        ["ffmpeg", "-hide_banner", "-h", "full"], stderr=subprocess.STDOUT
    )
    selection, _ = rate_sampling_plan(stream, plan.fps)
    scale = (
        f"scale='min({edge},iw)':'min({edge},ih)':"
        "force_original_aspect_ratio=decrease:force_divisible_by=2"
    )
    fmt = "p010le" if "10" in stream.get("pix_fmt", "") else "nv12"
    for hardware in [True, False] if cuda else [False]:
        args = [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-protocol_whitelist",
            "file",
            "-format_whitelist",
            "mov,matroska,webm",
            "-threads",
            "4",
            "-ss",
            str(plan.start_seconds),
            "-t",
            str(plan.duration_seconds),
        ]
        filters = [selection]
        if hardware:
            args += ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]
            filters += ["hwdownload", "format=" + fmt]
        args += [
            "-i",
            str(source),
            "-map",
            "0:V:0",
            "-filter_threads",
            "2",
            "-vf",
            ",".join([*filters, scale]),
            "-frames:v",
            str(plan.limit),
            "-fps_mode" if modern else "-vsync",
            "vfr",
            "-threads",
            "2",
            "-q:v",
            "2",
            str(dest / "frame_%05d.jpg"),
        ]
        result = subprocess.run(args, check=False)
        files = sorted(dest.glob("frame_*.jpg"))
        if result.returncode == 0 and len(files) >= 4:
            return len(files), "NVDEC" if hardware else "software"
        if not hardware:
            result.check_returncode()
            raise ValueError(
                "Fewer than four sampled frames. Select a longer interval or increase FPS."
            )
        for path in files:
            path.unlink()
        print(
            "NVDEC unavailable for this input, retrying with software decode",
            flush=True,
        )


def match(sfm, device, threads, stage, report):
    """Use the same SIMPLE_RADIAL model, max feature count and overlap as reconstruct.sh."""
    db = sfm / "features.db"
    cuda = device == pc.Device.cuda
    options = pc.FeatureExtractionOptions(
        use_gpu=cuda, num_threads=threads, max_image_size=1600
    )
    options.sift.max_num_features = 6144
    report["sift"] = {}

    def observed(name, fn, *args, **kwargs):
        log = sfm / (name + ".log")
        try:
            with feature_log(log):
                stage(name, fn, *args, **kwargs)
        finally:
            report["sift"][name] = observed_sift(log)
            print(f"{name}: {report['sift'][name]}", flush=True)

    observed(
        "feature_extraction",
        pc.extract_features,
        db,
        sfm / "images",
        camera_mode=pc.CameraMode.SINGLE,
        reader_options=pc.ImageReaderOptions(
            camera_model="SIMPLE_RADIAL", mask_path=str(sfm / "masks")
        ),
        extraction_options=options,
        device=device,
    )
    observed(
        "feature_matching",
        pc.match_sequential,
        db,
        matching_options=pc.FeatureMatchingOptions(use_gpu=cuda, num_threads=threads),
        pairing_options=pc.SequentialPairingOptions(overlap=10),
        device=device,
    )


def map_cameras(sfm, count, threads, cuda, stage, report):
    """Try global mapping; retain the largest usable model after any recovery."""
    models = []
    attempts = report["mapping_runs"] = []
    config = pc.GlobalPipelineOptions(num_threads=threads, random_seed=21)
    solver = stage("ceres_probe", ceres.probe) if cuda and count >= 50 else {}
    request = ceres.configure_global(config, count, solver)

    def solve(label, mapper, options):
        path = sfm / label
        path.mkdir(exist_ok=True)
        record = {"method": label}
        attempts.append(record)
        log = sfm / (label + ".log")
        try:
            if label == "global":
                record["request"] = request
                with ceres.record_global(log):
                    result = mapper(sfm / "features.db", sfm / "images", path, options)
            else:
                with feature_log(log):
                    result = mapper(sfm / "features.db", sfm / "images", path, options)
        except (RuntimeError, ValueError) as exc:
            record["error"] = str(exc)[:500]
            print(f"{label} solve failed: {record['error']}", flush=True)
            return
        finally:
            if label == "global" and log.is_file():
                record["audit"] = ceres.audit_global(log)
        record["components"] = []
        for model in result.values():
            model.update_point_3d_errors()
            n = model.num_reg_images()
            error = model.compute_mean_reprojection_error()
            usable = (
                n >= 4
                and model.num_points3D() >= 32
                and math.isfinite(error)
                and 0 <= error < 2.5
                and len(model.cameras) == 1
                and not next(iter(model.cameras.values())).has_bogus_params(0.1, 10, 1)
            )
            record["components"].append(
                {
                    "images": n,
                    "points": model.num_points3D(),
                    "error_px": error if math.isfinite(error) else None,
                    "usable": usable,
                }
            )
            if usable:
                models.append((n, error, label, model))

    stage("global_mapping", solve, "global", pc.global_mapping, config)
    if not any(n >= 0.95 * count and err <= 1.3 for n, err, _, _ in models):
        options = pc.IncrementalPipelineOptions(
            num_threads=threads,
            random_seed=21,
            min_model_size=min(10, count),
            ba_use_gpu=False,
        )
        print(
            "Trying incremental recovery for coverage or reprojection error", flush=True
        )
        stage(
            "incremental_mapping", solve, "incremental", pc.incremental_mapping, options
        )
    if not models:
        raise ValueError(
            "No connected perspective model with at least 4 cameras and 32 points. "
            "Choose a moving clip with overlapping, textured views."
        )
    n, err, method, model = min(models, key=lambda entry: (-entry[0], entry[1]))
    report["selected_mapper"] = method
    print(
        f"Selected {method}: {n}/{count} cameras, {err:.3f}px mean reprojection error",
        flush=True,
    )
    return model


def pinhole_maps(camera, max_size):
    """COLMAP's intrinsics use pixel centres at 0.5, OpenCV's at 0."""
    if camera.model_name != "SIMPLE_RADIAL":
        raise ValueError("Expected a single radial distortion coefficient")
    target = pc.undistort_camera(
        pc.UndistortCameraOptions(max_image_size=max_size), camera
    )
    kin, kout = camera.calibration_matrix(), target.calibration_matrix()
    kin[:2, 2] -= 0.5
    kout[:2, 2] -= 0.5
    u, v = cv2.initUndistortRectifyMap(
        kin,
        np.array([camera.params[3], 0.0, 0.0, 0.0]),
        None,
        kout,
        (target.width, target.height),
        cv2.CV_32FC1,
    )
    valid = (u >= 0) & (v >= 0) & (u <= camera.width - 1) & (v <= camera.height - 1)
    small = cv2.convertMaps(u, v, cv2.CV_16SC2, nninterpolation=True)[0]
    return target, {"main": (cv2.convertMaps(u, v, cv2.CV_16SC2), small, valid)}


def pinhole_model(model, target):
    """Retain the track IDs while moving all observations to the undistorted plane."""
    output = pc.Reconstruction(model)
    camera = next(iter(output.cameras.values()))
    for image in output.images.values():
        if not image.has_pose or not len(image.points2D):
            continue
        obs = np.asarray([pt.xy for pt in image.points2D])
        uv = camera.cam_from_img(obs)
        xy = target.img_from_cam(np.column_stack((uv, np.ones(len(uv)))))
        if not np.isfinite(xy).all():
            raise ValueError("Invalid calibrated camera observation")
        for point, pixel in zip(image.points2D, xy):
            point.xy = pixel
    camera.model = target.model
    camera.width, camera.height, camera.params = (
        target.width,
        target.height,
        target.params,
    )
    output.update_point_3d_errors()
    return output


def remapper(maps, camera, image, moving, cuda, report):
    mapping, nearest, valid = maps["main"]

    def cpu(rgb, mask):
        frame = cv2.remap(rgb, *mapping, cv2.INTER_LINEAR)
        static = valid & (cv2.remap(mask, nearest, None, cv2.INTER_NEAREST) == 0)
        return frame, static.astype("uint8") * 255

    report["selected"] = "opencv_cpu"
    if not cuda:
        return cpu
    try:
        from gpu_prepare_remap import plan

        render = plan(maps, camera.width, camera.height, (camera.width, camera.height))
        report["parity"] = validate(render, maps, image, moving)
        if not report["parity"]["exact"]:
            raise ValueError("CUDA remap disagrees with OpenCV")

        def gpu(rgb, mask):
            images, masks = render(rgb, mask)
            return images[0], masks[0]

        # Render performs both H2D and D2H transfers and synchronizes on the CPU read.
        elapsed = {"cpu": [], "cuda": []}
        for key in ("cpu", "cuda", "cuda", "cpu"):
            fn = cpu if key == "cpu" else gpu
            started = time.perf_counter()
            for _ in range(3):
                fn(image, moving)
            elapsed[key].append(1000 * (time.perf_counter() - started) / 3)
        report["remap_ms_including_transfers"] = elapsed
        if sum(elapsed["cuda"]) <= 0.95 * sum(elapsed["cpu"]):
            report["selected"] = "cuda_triton"
            return gpu
    except (ImportError, RuntimeError, ValueError, AssertionError) as exc:
        report["fallback"] = str(exc)[:400]
    return cpu


def project(sfm, out, model, size, cuda, report):
    camera = next(iter(model.cameras.values()))
    target, maps = pinhole_maps(camera, size)
    for name in ("images/main", "masks/main", "sparse"):
        (out / name).mkdir(parents=True, exist_ok=True)
    render = None
    for im in sorted(model.images.values(), key=lambda item: item.name):
        if not im.has_pose:
            continue
        image = cv2.imread(str(sfm / "images" / im.name))
        mask = cv2.imread(str(sfm / "masks" / (im.name + ".png")), cv2.IMREAD_GRAYSCALE)
        if (
            image is None
            or mask is None
            or image.shape[:2] != mask.shape
            or mask.shape != (camera.height, camera.width)
        ):
            raise ValueError(f"Invalid registered image or mask for {im.name}")
        moving = 255 - mask
        if render is None:
            render = remapper(maps, camera, image, moving, cuda, report)
            print(f"Undistortion: {report}", flush=True)
        try:
            frame, static = render(image, moving)
        except RuntimeError as exc:
            if report["selected"] != "cuda_triton":
                raise
            report["fallback"] = str(exc)[:400]
            render = remapper(maps, camera, image, moving, False, report)
            frame, static = render(image, moving)
        if not cv2.imwrite(
            str(out / "images" / im.name), frame, [cv2.IMWRITE_JPEG_QUALITY, 95]
        ):
            raise OSError(f"Failed writing {im.name}")
        if not cv2.imwrite(str(out / "masks" / (im.name + ".png")), static):
            raise OSError(f"Failed writing mask for {im.name}")
    pinhole_model(model, target).write(out / "sparse")


def prepare_perspective(source, work, stream, plan, device, threads):
    sfm = work / "sfm"
    cuda = device == pc.Device.cuda
    times, profile = {}, {}
    cv2.setNumThreads(min(4, threads))

    def stage(name, fn, *args, **kwargs):
        started = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            times[name] = round(time.perf_counter() - started, 3)
            print(f"{name}: {times[name]:.3f}s", flush=True)

    count, decoder = stage("decode", decode, source, sfm, stream, plan, cuda)
    stage(
        "person_masks",
        run,
        Path(__file__).with_name("prepare_masks.py"),
        work,
        "--device",
        device.name,
        "--perspective",
    )
    match(sfm, device, threads, stage, profile)
    model = map_cameras(sfm, count, threads, cuda, stage, profile)
    profile["projection"] = {}
    stage(
        "undistortion",
        project,
        sfm,
        work / "colmap",
        model,
        plan.view_size,
        cuda,
        profile["projection"],
    )
    return {
        "sampled_captures": count,
        "registered_captures": model.num_reg_images(),
        "projected_views": model.num_reg_images(),
        "sparse_points": model.num_points3D(),
        "reprojection_error_px": model.compute_mean_reprojection_error(),
        "video_decoder": decoder,
        "stage_seconds": times,
        "gpu_profile": profile,
        "mask_device": device.name,
        "sfm_device": device.name,
    }
