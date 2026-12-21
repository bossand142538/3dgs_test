"""Run a calibrated X4 rig job inside Splat Studio's worker lock."""

import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pycolmap
from export_scene import camera_shot, export_model, write_metadata
from x4.calibration import lens_parameters
from video_sampling import sampling_plan, rate_sampling_plan

CODE = Path(__file__).resolve().parent
REPO = CODE.parents[1]


def detail_captures(work, model):
    # Retain the regular baseline, then include sharper interleaved views or larger motion gaps.
    registered = sorted(
        (im for im in model.images.values() if im.name.startswith("a/")),
        key=lambda im: im.name,
    )
    centers = {
        int(Path(im.name).stem.split("_")[-1]): im.projection_center()
        for im in registered
    }
    baseline = [n for n in centers if n % 2]
    if len(baseline) < 3:
        return sorted(centers)

    def sharpness(n):
        scores = []
        for lens in "ab":
            frame = cv2.imread(
                str(work / "sfm/images" / lens / f"frame_{n:05d}.jpg"),
                cv2.IMREAD_REDUCED_GRAYSCALE_2,
            )
            patch = frame[200:550, 170:630]
            scores.append(cv2.Laplacian(patch, cv2.CV_32F).var())
        return np.mean(scores)

    sharp = {n: sharpness(n) for n in centers}
    distance = np.median(
        [
            np.linalg.norm(centers[b] - centers[a])
            for a, b in zip(baseline, baseline[1:])
        ]
    )
    ranked = []
    for n in centers:
        if n % 2 or n - 1 not in centers or n + 1 not in centers:
            continue
        clarity = sharp[n] / max(sharp[n - 1], sharp[n + 1], 1e-6)
        gap = np.linalg.norm(centers[n + 1] - centers[n - 1]) / max(distance, 1e-6)
        if clarity > 1.03 or gap > 1.3:
            ranked.append((max(clarity, gap / 1.3), n))
    return sorted(
        baseline + [n for _, n in sorted(ranked, reverse=True)[: len(baseline) // 4]]
    )


def process(source, work, mode, probe, status, frame_count=None, resolution=None, frame_rate=None):
    streams = probe["streams"]
    if len(streams) != 2 or any(
        s["width"] != s["height"] or s["width"] != streams[0]["width"] for s in streams
    ):
        raise ValueError("ต้องใช้ไฟล์ INSV จาก X4 แบบ 360 ที่มีวิดีโอเลนส์สองฝั่งในไฟล์เดียว")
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
        with (work / "logs" / log).open("w") as output:
            subprocess.run(
                cmd, stdout=output, stderr=subprocess.STDOUT, cwd=REPO, check=True
            )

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
            f"0:v:{i}",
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
    script("prepare_sfm", work)
    script("set_rig", work, source)
    sfm = work / "sfm"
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
    script("mask_people", work)
    for phase in ("images", "masks", "model"):
        script("project_views", phase, work, log=f"project-{phase}.log")
    data = work / "colmap"
    if mode != "preview":
        status("surface")
        script("stereo_seeds", "--work", work, "--size", "512", "--stride", "1")
        if (work / "stereo/seeds.npz").exists():
            script("add_seeds", work)
            data = work / "colmap-stereo"
    steps = 1200 if mode == "preview" else 5200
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
    status("export")
    publish(source, work, training, raw, streams, duration, fps, steps)


def publish(source, work, training, raw, streams, duration, fps, steps):
    scene = work.parent / "scene"
    scene.mkdir(exist_ok=True)
    summary = json.loads((training / "training_summary.json").read_text())
    variant = export_model(training, summary, scene, "model")
    variant["steps"] = steps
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
    for index in np.linspace(0, len(views) - 1, min(8, len(views))).round().astype(int):
        im = views[index]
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
        )
        shot["fov"] = 72
        shots.append(shot)
    with (work / "logs/render_flight.log").open("w") as log:
        subprocess.run(
            [
                sys.executable,
                CODE / "render_flight.py",
                "--data",
                work / "colmap",
                "--checkpoint",
                training / "trained_model_params.npz",
                "--out-dir",
                scene,
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    quality = json.loads((training / "quality.json").read_text())
    variant.update(evalPsnr=quality["metrics"]["final_psnr"], evalSize=summary["width"])
    write_metadata(
        dict(
            title=source.stem,
            walk=True,
            preview=("preview.mp4" if (scene / "preview.mp4").exists() else None),
            evalFrames=len(quality["evaluations"]),
            models=[variant],
            defaultModel=variant["id"],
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
