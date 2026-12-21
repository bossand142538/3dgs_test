"""Run a calibrated X4 rig job inside Splat Studio's worker lock."""

import json
import os
import struct
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
from pathlib import Path

import numpy as np
import pycolmap
from export_scene import camera_shot, export_model, write_metadata
from x4.calibration import lens_parameters
from video_sampling import sampling_plan, rate_sampling_plan

CODE = Path(__file__).resolve().parent
REPO = CODE.parents[1]


def verify_frames(raw):
    """Refuse to associate unpaired or missing observations across lenses."""
    left, right = [
        sorted(int(p.stem) for p in (raw / lens).glob("*.jpg")) for lens in "ab"
    ]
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
    start = perf_counter()
    elapsed = {}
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
    for name in ["raw/a", "raw/b", "sfm/sparse", "logs"]:
        (work / name).mkdir(parents=True, exist_ok=True)

    def run(log, *cmd):
        begin = perf_counter()
        with (work / "logs" / log).open("w") as output:
            subprocess.run(
                cmd, stdout=output, stderr=subprocess.STDOUT, cwd=REPO, check=True
            )

        elapsed[Path(log).stem] = round(perf_counter() - begin, 3)
        print(f"{log} completed in {elapsed[Path(log).stem]:.2f}s", flush=True)

    def script(name, *args, log=None):
        run(log or name + ".log", sys.executable, "-u", CODE / (name + ".py"), *args)

    status("reconstruct")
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
            f"{frame_filter},scale=3840:3840",
            "-fps_mode", "vfr", *limit,
            "-q:v",
            "2",
            "-threads",
            "3",
            work / "raw" / lens / "%04d.jpg",
        ]
    raw_dir = work / "raw"
    if sys.platform == "darwin" and not any(raw_dir.glob("[ab]/[0-9]*.jpg")):
        try:
            run("extract.log", args[0], "-hwaccel", "videotoolbox", *args[1:])
        except subprocess.CalledProcessError:
            (work / "logs/extract.log").replace(work / "logs/extract-videotoolbox.log")
            # Restart both streams together if hardware decoding fails partway.
            for frame in raw_dir.glob("[ab]/[0-9]*.jpg"):
                frame.unlink()
            run("extract.log", *args)
    else:
        run("extract.log", *args)
    sampled = verify_frames(raw_dir)
    script("prepare_sfm", work)
    script("set_rig", work, source)
    script("mask_people", work)
    sfm = work / "sfm"
    # The pinhole remaps depend on calibration and masks, never on the
    # recovered poses. Build each map once while COLMAP solves the trajectory.
    with ThreadPoolExecutor(max_workers=1) as pool:
        projection = pool.submit(script, "project_views", "both", work, log="project-images.log")
        run(
            "features.log",
            REPO / ".tools/colmap-metal-deps/build/src/colmap/exe/colmap",
            "feature_extractor",
            "--database_path",
            sfm / "features.db",
            "--image_path",
            sfm / "images",
            "--ImageReader.mask_path",
            sfm / "masks",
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
        run("mapping.log", "bash", CODE / "map_rig.sh", work)
        projection.result()
    models = [
        pycolmap.Reconstruction(d)
        for d in (sfm / "sparse").iterdir()
        if (d / "images.bin").exists()
    ]
    if not models or max(m.num_reg_frames() for m in models) < 3:
        raise ValueError("หาตำแหน่งกล้องไม่พอสำหรับสร้างฉาก 360")
    raw = max(models, key=lambda m: m.num_reg_frames())
    if destination := os.environ.get("SPLAT_STUDIO_LIVE_DIR"):
        from live_scene import publish_cameras
        try:
            publish_cameras(raw, Path(destination))
        except Exception as exc:
            print(f"Skipping camera preview: {exc}", flush=True)
    captures = sorted(int(Path(im.name).stem.split("_")[-1]) for im in raw.images.values()
                      if im.name.startswith("a/"))
    (work / "captures.json").write_text(json.dumps(captures))
    script("project_views", "model", work, log="project-model.log")
    data = work / "colmap"
    if mode != "preview":
        status("surface")
        script("stereo_seeds", "--work", work, "--size", "512", "--stride", "1", "--save-depth")
        if (work / "stereo/seeds.npz").exists():
            script("add_seeds", work)
            data = work / "colmap-stereo"
    steps = 1200 if mode == "preview" else 5200
    prepared = perf_counter()
    status("train", steps=steps)
    training = work / "training"
    script(
        "train_x4",
        "--data",
        data,
        "--out",
        training,
        "--size",
        str(min(resolution, 704) if resolution and mode == "detail" else (resolution or 704)),
        "--steps",
        str(steps),
        log="training.log",
    )
    if mode == "detail":
        status("detail")
        detail = work / "detail"
        script(
            "train_x4",
            "--data",
            data,
            "--out",
            detail,
            "--size",
            str(resolution or 960),
            "--steps",
            "2600",
            "--holdout-from",
            training / "split.json",
            "--checkpoint",
            training / "trained_model_params.npz",
            log="detail.log",
        )
        training = detail
        steps += 2600
    trained = perf_counter()
    cleanup = None
    if mode != "preview" and (work / "stereo/seeds.npz").exists():
        status("surface")
        candidate = work / "cleanup"
        try:
            script("refine_x4", "--work", work, "--training", training, "--output", candidate,
                   "--steps", "600" if mode == "detail" else "300")
            report = json.loads((candidate / "training_summary.json").read_text())
            if report["applied"]:
                split = training / "split.json"
                script("stereo_seeds", "--work", work, "--size", "512", "--audit",
                       "--holdout-from", split, log="stereo-audit.log")
                script("evaluate_cleanup", "--work", work, "--split", split,
                       "--baseline", training / "trained_model_params.npz",
                       "--enhanced", candidate / "trained_model_params.npz",
                       "--output", work / "comparison", "--size", str(report["width"]), "--no-images")
                cleanup = candidate
        except subprocess.CalledProcessError as exc:
            # A failed optional pass must not strand a successfully trained model.
            print(f"X4 cleanup skipped, see reconstruction/logs: {exc}", flush=True)
    ready = perf_counter()
    status("export")
    publish(source, work, training, raw, streams, duration, fps, steps, cleanup)
    finished = perf_counter()
    timings = {
        "mode": mode,
        "sampled": sampled,
        "registered": len(captures),
        "steps": steps,
        "prepareSeconds": round(prepared - start, 3),
        "trainingSeconds": round(trained - prepared, 3),
        "refinementAndEvaluationSeconds": round(ready - trained, 3),
        "exportSeconds": round(finished - ready, 3),
        "totalSeconds": round(finished - start, 3),
        "subprocessSecondsIncludingOverlap": elapsed,
    }
    (work / "timings.json").write_text(json.dumps(timings, indent=2) + "\n")
    print(json.dumps(timings), flush=True)


def prefer_cleanup(comparison):
    """Use measured geometry only when image quality and surface coverage hold up."""
    before, after = comparison["baseline"], comparison["enhanced"]
    return (
        comparison["depth_views"] >= 3
        and comparison["depth_captures"] >= 3
        and after["too_near_percent"] < before["too_near_percent"]
        and after["too_far_or_missing_percent"] <= before["too_far_or_missing_percent"] + 0.25
        and after["psnr"] >= before["psnr"] - 0.10
        and after["ssim"] >= before["ssim"] - 0.003
    )


def cleanup_variant(scene, base, cleanup, comparison):
    report = json.loads((cleanup / "training_summary.json").read_text())
    variant = export_model(cleanup, report, scene, "surfaces")
    base.update(label="ก่อนลดฝุ่น", evalPsnr=comparison["baseline"]["psnr"])
    variant.update(id="surfaces", label="ลดฝุ่น 360°", evalSize=report["width"],
                   evalPsnr=comparison["enhanced"]["psnr"], surfaceEvidence=report)
    return variant


def publish(source, work, training, raw, streams, duration, fps, steps, cleanup=None):
    from x4.render_flight import render_thumbnails

    scene = work.parent / "scene"
    scene.mkdir(exist_ok=True)
    summary = json.loads((training / "training_summary.json").read_text())
    variant = export_model(training, summary, scene, "model")
    variant["steps"] = steps
    quality = json.loads((training / "quality.json").read_text())
    variant.update(evalPsnr=quality["metrics"]["final_psnr"], evalSize=summary["width"])
    models, default = [variant], variant["id"]
    if cleanup:
        comparison = json.loads((work / "comparison/metrics.json").read_text())
        improved = cleanup_variant(scene, variant, cleanup, comparison)
        models.append(improved)
        if prefer_cleanup(comparison):
            default = improved["id"]
    registered = pycolmap.Reconstruction(work / "colmap/sparse")
    views = sorted(
        (im for im in registered.images.values() if im.name.startswith("a_mid/")),
        key=lambda im: im.name,
    )
    positions = np.array([im.projection_center() for im in views])
    focus = positions.mean(axis=0)
    radius = max(float(np.median(np.linalg.norm(positions - focus, axis=1))), 0.01)
    up = -np.mean([im.cam_from_world().rotation.matrix()[1] for im in views], axis=0)
    up /= max(np.linalg.norm(up), 1e-8)
    shots = []
    indices = np.linspace(0, len(views) - 1, min(8, len(views))).round().astype(int)
    selected = [views[i] for i in indices]
    checkpoint = cleanup if default == "surfaces" else training
    thumbnails = render_thumbnails(checkpoint / "trained_model_params.npz", registered, selected)
    for im, thumbnail in zip(selected, thumbnails, strict=True):
        target = (
            im.projection_center() + radius * im.cam_from_world().rotation.matrix()[2]
        )
        shot = camera_shot(
            im,
            registered.cameras[im.camera_id],
            work / "colmap",
            scene,
            target,
            radius,
            fps,
            True,
            thumbnail=thumbnail,
        )
        shot["fov"] = 72
        shots.append(shot)

    def flight(checkpoint, destination, log_name):
        with (work / "logs" / log_name).open("w") as log:
            subprocess.run(
                [
                    sys.executable,
                    CODE / "render_flight.py",
                    "--data", work / "colmap",
                    "--checkpoint", checkpoint / "trained_model_params.npz",
                    "--out-dir", destination,
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )

    flight(training, scene, "render_flight.log")
    if cleanup and (scene / "preview.mp4").exists():
        # Both variants use the same camera flight. Never offer a different
        # checkpoint's video when switching the active model in the viewer.
        improved["preview"] = None
        try:
            flight(cleanup, cleanup / "flight", "render-cleanup.log")
            (cleanup / "flight/preview.mp4").replace(scene / "surfaces.mp4")
            improved["preview"] = "surfaces.mp4"
        except (OSError, subprocess.CalledProcessError) as exc:
            print(f"X4 cleanup flight unavailable: {exc}", flush=True)
    write_metadata(
        dict(
            title=source.stem,
            walk=True,
            preview=("preview.mp4" if (scene / "preview.mp4").exists() else None),
            evalFrames=len(quality["evaluations"]),
            models=models,
            defaultModel=default,
            homeView=shots[0]["name"],
            shots=shots,
            focus=focus.tolist(),
            radius=radius,
            up=up.tolist(),
            video=dict(
                name=source.name,
                width=streams[0]["width"],
                height=streams[0]["height"],
                duration=duration,
            ),
            stats=dict(
                frames=raw.num_reg_frames(),
                sampledFrames=len(list((work / "raw/a").glob("*.jpg"))),
                points=raw.num_points3D(),
                reprojectionError=raw.compute_mean_reprojection_error(),
            ),
        ),
        scene / "scene.json",
    )
