#!/usr/bin/env python3
"""Export the trained MLX model and its COLMAP camera views for the local viewer."""

import argparse
import json
from pathlib import Path
from statistics import mean
import struct
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from plyfile import PlyData, PlyElement
import pycolmap


def export_ply(checkpoint: Path, output: Path) -> int:
    with np.load(checkpoint) as model:
        positions = model["means"][0]
        scales = model["log_scales"][0]
        rotations = model["quats_wxyz"][0]
        opacity = model["opacity_logits"][0].reshape(-1, 1)
        dc = model["features_dc"][0]
        num_rest = (int(model["active_sh_degree"]) + 1) ** 2 - 1
        # The 3DGS PLY format stores higher SH coefficients in RGB channel order.
        rest = model["features_rest"][0, :, :num_rest, :].transpose(0, 2, 1)
        rest = rest.reshape(len(positions), num_rest * 3)

    names = (
        ["x", "y", "z", "nx", "ny", "nz"]
        + [f"f_dc_{index}" for index in range(3)]
        + [f"f_rest_{index}" for index in range(num_rest * 3)]
        + ["opacity"]
        + [f"scale_{index}" for index in range(3)]
        + [f"rot_{index}" for index in range(4)]
    )
    values = np.column_stack(
        [positions, np.zeros_like(positions), dc, rest, opacity, scales, rotations]
    )
    if not np.isfinite(values).all():
        raise ValueError("The model contains non-finite Gaussian parameters.")
    vertices = np.ascontiguousarray(values, dtype="<f4").view(
        dtype=[(name, "<f4") for name in names]
    ).reshape(-1)
    temporary = output.with_suffix(".tmp")
    PlyData([PlyElement.describe(vertices, "vertex")], byte_order="<").write(temporary)
    temporary.replace(output)
    return len(vertices)


def packing_options(precise=False):
    """Retain the viewer's SPZ v3 layout even with newer Niantic bindings."""
    import spz

    pack = spz.PackOptions()
    pack.from_coord = spz.RDF
    if hasattr(pack, "version"):
        pack.version = 3
    if precise:
        if not hasattr(pack, "sh_rest_bits"):
            raise RuntimeError("อัปเดตตัวส่งออก SPZ ด้วย scripts/setup_mlx.sh ก่อนเริ่มงาน")
        pack.sh1_bits = pack.sh_rest_bits = 8
    return pack


def export_spz(ply_path: Path, output: Path, count: int, *, precise=False):
    import spz

    unpack = spz.UnpackOptions()
    unpack.to_coord = spz.RDF
    pack = packing_options(precise)
    cloud = spz.load_splat_from_ply(str(ply_path), unpack)
    temporary = output.with_suffix(".tmp")
    if cloud.num_points != count or not spz.save_spz(cloud, pack, str(temporary)):
        raise RuntimeError("Could not export the compressed SPZ model.")
    temporary.replace(output)


def floor_up(points: np.ndarray, focus: np.ndarray, rough_up: np.ndarray, radius: float):
    """Find the floor underneath the center of the orbit in the sparse cloud."""
    offsets = points - focus
    heights = offsets @ rough_up
    horizontal = offsets - heights[:, None] * rough_up
    candidates = points[
        (np.linalg.norm(horizontal, axis=1) < radius * 1.3)
        & (heights < -radius * 0.12)
        & (heights > -radius * 0.8)
    ]
    if len(candidates) < 30:
        return rough_up

    rng = np.random.default_rng(42)
    tolerance = radius * 0.012
    best = np.zeros(len(candidates), dtype=bool)
    for _ in range(180):
        first, second, third = candidates[rng.choice(len(candidates), 3, replace=False)]
        normal = np.cross(second - first, third - first)
        length = np.linalg.norm(normal)
        if length < 1e-8:
            continue
        normal /= length
        if abs(normal @ rough_up) < 0.92:
            continue
        inliers = np.abs((candidates - first) @ normal) < tolerance
        if inliers.sum() > best.sum():
            best = inliers
    if best.sum() < 30:
        return rough_up

    floor = candidates[best]
    _, _, vectors = np.linalg.svd(floor - floor.mean(axis=0), full_matrices=False)
    normal = vectors[-1]
    return normal if normal @ rough_up > 0 else -normal


def video_metadata(video: Path) -> dict:
    output = subprocess.check_output(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
            "stream=width,height,duration:format=duration", "-of", "json", str(video),
        ],
        text=True,
    )
    data = json.loads(output)
    video_stream = data["streams"][0]
    return {
        "width": video_stream["width"],
        "height": video_stream["height"],
        "duration": float(video_stream.get("duration") or data["format"]["duration"]),
    }


def write_metadata(metadata: dict, output: Path):
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output)


def framing(views, rig):
    """Use orbit controls only for cameras converging on a common subject."""
    positions = np.stack([im.projection_center() for im in views])
    rotations = np.stack([im.cam_from_world().rotation.matrix() for im in views])
    up = -np.mean(rotations[:, 1], axis=0)
    if np.linalg.norm(up) < 0.35:
        up = -rotations[0, 1]
    up /= np.linalg.norm(up)
    center = np.median(positions, axis=0)
    scale = max(0.01, float(np.median(np.linalg.norm(positions - center, axis=1))))
    if rig:
        return center, scale, up, True
    directions = rotations[:, 2]
    cross_sections = np.eye(3) - directions[:, :, None] * directions[:, None, :]
    rays = np.einsum("nij,nj->ni", cross_sections, positions)
    focus = np.linalg.lstsq(cross_sections.sum(0), rays.sum(0), rcond=None)[0]
    delta = focus - positions
    distances = np.linalg.norm(delta, axis=1)
    cosines = np.sum(directions * delta, axis=1) / np.maximum(distances, 1e-8)
    if np.mean(cosines > 0.76) < 0.75 or np.linalg.norm(focus - center) > 2.8 * scale:
        return center, scale, up, True
    return focus, max(0.01, float(np.median(distances))), up, False


def camera_shot(image, camera, dataset, output, focus, radius, fps, large, *, thumbnail=None):
    position = image.projection_center()
    orientation = image.cam_from_world().rotation.matrix()
    direction = orientation[2]
    target = position + direction * max(float((focus - position) @ direction), radius * .5)
    thumb = Path("views") / Path(image.name).with_suffix(".webp")
    (output / thumb).parent.mkdir(parents=True, exist_ok=True)
    if thumbnail is None:
        with Image.open(dataset / "images" / image.name) as frame:
            frame.thumbnail((720, 440) if large else (360, 220))
            frame.save(output / thumb, quality=84)
    else:
        thumbnail.save(output / thumb, quality=84)
    k = camera.calibration_matrix()
    return {"name": image.name, "time": (int(Path(image.name).stem.split("_")[-1]) - 1) / fps,
            "image": thumb.as_posix(), "position": position.tolist(), "target": target.tolist(),
            "up": (-orientation[1]).tolist(), "focalRatio": float(k[0, 0] / k[1, 1]),
            "principalPoint": [float(k[0, 2] / camera.width), float(k[1, 2] / camera.height)],
            "imageAspect": camera.width / camera.height,
            "fov": float(np.degrees(2 * np.arctan(camera.height / (2 * k[1, 1]))))}


def export_model(training: Path, summary: dict, output: Path, stem: str, *, precise=False) -> dict:
    if summary["normalize_world_space"]:
        raise ValueError("Train in the original COLMAP coordinate system for camera alignment.")
    ply_path = output / f"{stem}.ply"
    count = export_ply(training / "trained_model_params.npz", ply_path)
    spz_path = output / f"{stem}.spz"
    export_spz(ply_path, spz_path, count, precise=precise)
    print(f"Exported {count:,} Gaussian splats to {ply_path}")
    return {
        "id": f'{summary["height"]}p',
        "width": summary["width"],
        "height": summary["height"],
        "model": spz_path.name,
        **({"spzSHBits": 8} if precise else {}),
        "download": ply_path.name,
        # SPZ stores RUB axes, while the camera poses use COLMAP's axes.
        "rotation": [1, 0, 0, 0],
        "splats": count,
        "steps": summary["steps"],
        "engine": "MLX / Metal",
    }


def export_glb(ply: Path, output: Path):
    with TemporaryDirectory(dir=output.parent) as staging:
        temporary = Path(staging) / output.name
        subprocess.run(["npm", "exec", "--yes", "--prefer-offline", "--package=@playcanvas/splat-transform@3.11.2",
                        "--", "splat-transform", str(ply), str(temporary)], check=True)
        linearize_glb_fallback(temporary)
        temporary.replace(output)


def linearize_glb_fallback(path: Path):
    """Store linear COLOR_0 for general glTF loaders, preserving the splat SH."""
    with path.open("r+b") as glb:
        magic, version, length = struct.unpack("<4sII", glb.read(12))
        json_size, json_type = struct.unpack("<I4s", glb.read(8))
        if (magic, version, json_type) != (b"glTF", 2, b"JSON"):
            raise ValueError("Expected a glTF 2 binary asset")
        document = json.loads(glb.read(json_size))
        bin_size, bin_type = struct.unpack("<I4s", glb.read(8))
        bin_start = glb.tell()
        if bin_type != b"BIN\0" or bin_start + bin_size != length:
            raise ValueError("Expected one embedded GLB binary chunk")

        primitive = document["meshes"][0]["primitives"][0]
        extension = "KHR_gaussian_splatting"
        if primitive["extensions"][extension]["colorSpace"] != "srgb_rec709_display":
            raise ValueError("Expected splats trained in sRGB")

        def location(name, component, shape, stride):
            accessor = document["accessors"][primitive["attributes"][name]]
            view = document["bufferViews"][accessor["bufferView"]]
            if (accessor["componentType"], accessor["type"], view.get("byteStride", stride)) != (component, shape, stride):
                raise ValueError(f"Unexpected GLB layout for {name}")
            offset = bin_start + view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
            return offset, accessor["count"]

        sh_offset, count = location(f"{extension}:SH_DEGREE_0_COEF_0", 5126, "VEC3", 12)
        color_offset, color_count = location("COLOR_0", 5121, "VEC4", 4)
        if color_count != count:
            raise ValueError("Color and splat counts differ")
        glb.seek(sh_offset)
        sh = np.frombuffer(glb.read(count * 12), dtype="<f4").reshape(count, 3)
        srgb = np.clip(0.5 + 0.28209479177387814 * sh, 0, 1)
        linear = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
        glb.seek(color_offset)
        rgba = np.frombuffer(glb.read(count * 4), dtype=np.uint8).reshape(count, 4).copy()
        rgba[:, :3] = np.rint(linear * 255).astype(np.uint8)
        glb.seek(color_offset)
        glb.write(rgba.tobytes())


def add_1080p(training: Path, output: Path):
    path = output / "scene.json"
    metadata = json.loads(path.read_text())
    baseline = next((model for model in metadata.get("models", []) if model["id"] == "540p"), None)
    if baseline is None and metadata.get("model"):
        baseline = {
            "id": "540p", "width": 960, "height": 540,
            "model": metadata["model"], "download": metadata["download"],
            "rotation": metadata["modelRotation"],
            **{key: metadata["stats"][key] for key in ("splats", "steps", "engine")},
        }
    if baseline is None:
        raise ValueError("Export the baseline 540p model before adding the 1080p model.")

    summary = json.loads((training / "training_summary.json").read_text())
    if (summary["width"], summary["height"]) != (1920, 1080):
        raise ValueError("Expected a 1920 × 1080 training result.")
    if summary["initialization"].get("initial_gaussians") != baseline["splats"]:
        raise ValueError("The 1080p run must start from the viewer's baseline checkpoint.")
    frames = summary["eval_frame_summaries"]
    baseline["evalPsnr"] = mean(frame["initial_psnr"] for frame in frames)
    model = export_model(training, summary, output, "chair-1080p")
    model["evalPsnr"] = mean(frame["final_psnr"] for frame in frames)
    metadata.update(models=[baseline, model], defaultModel=model["id"], evalFrames=len(frames))
    write_metadata(metadata, path)


def add_chair(training: Path, output: Path):
    path = output / "scene.json"
    metadata = json.loads(path.read_text())
    models = [model for model in metadata["models"] if model["id"] != "chair"]
    summary = json.loads((training / "training_summary.json").read_text())
    source = next(model for model in models if model["id"] == "1080p")
    if summary["sourceSplats"] != source["splats"]:
        raise ValueError("The chair should be refined from the scene's 1080p model.")
    variant = export_model(training, summary, output, "chair-isolated")
    variant.update(id="chair", label="เก้าอี้ล้วน", width=summary["crop"][0], isolated=True)
    metadata.update(models=[*models, variant], defaultModel=variant["id"])
    write_metadata(metadata, path)
    return variant


def publish_chair(training: Path, output: Path):
    from pipeline_state import PIPELINE, update

    if PIPELINE.parent != output.resolve():
        add_chair(training, output)
        return
    update("export", "running", "กำลังเขียน PLY และบีบอัด SPZ สำหรับเว็บ")
    try:
        variant = add_chair(training, output)
    except Exception as error:
        update("export", "error", str(error))
        raise
    filename = f"refine-{variant['steps']:04d}.webp"
    images = [{"path": filename, "label": "เรนเดอร์สุดท้ายและแผนที่ความทึบ"}] if (PIPELINE / filename).is_file() else []
    update("export", "done", "โมเดลเก้าอี้ล้วนพร้อมเปิดและสลับเทียบในเว็บ 3D",
           current=1, total=1, images=images,
           metrics={"Gaussian splats": variant["splats"],
                    "ขนาด SPZ": f"{(output / variant['model']).stat().st_size / 1e6:.2f} MB"})


def add_room(training: Path, output: Path):
    path = output / "scene.json"
    metadata = json.loads(path.read_text())
    models = [model for model in metadata["models"] if model["id"] != "room-depth"]
    baseline = next(model for model in models if model["id"] == "1080p")
    summary = json.loads((training / "training_summary.json").read_text())
    if summary["sourceSplats"] != baseline["splats"]:
        raise ValueError("The refined room must use the viewer's 1080p baseline.")
    variant = export_model(training, summary, output, "room-depth")
    baseline.update(label="1080p เดิม", evalPsnr=mean(frame["initialPsnr"] for frame in summary["eval"]))
    variant.update(id="room-depth", label="ฉากเต็ม + Depth",
                   evalPsnr=mean(frame["finalPsnr"] for frame in summary["eval"]))
    models.insert(models.index(baseline) + 1, variant)
    metadata.update(models=models, defaultModel=variant["id"], evalFrames=len(summary["eval"]))
    write_metadata(metadata, path)
    return variant, summary


def publish_room(training: Path, output: Path):
    from room_pipeline import ROOM, publish

    if ROOM.parent.parent != output.resolve():
        add_room(training, output)
        return
    publish("export", "running", "กำลังเขียน PLY และบีบอัด SPZ ของฉากเต็ม")
    try:
        variant, summary = add_room(training, output)
    except Exception as error:
        publish("export", "error", str(error))
        raise
    comparison = sorted(ROOM.glob("eval-*.webp"))
    images = [{"path": file.name, "label": f"เฟรมทดสอบ {int(file.stem.split('-')[-1]) + 1} · ภาพจริง / 1080p เดิม / ฉากเต็ม + Depth"}
              for file in comparison]
    images.extend({"path": file.name, "label": f"เฟรมทดสอบ {int(file.stem.split('-')[-1]) + 1} · สีแดงคือโมเดลอยู่ใกล้กล้องเกิน 20% เทียบกับ stereo depth"}
                  for file in sorted(ROOM.glob("depth-audit-*.webp")))
    frames = summary["eval"]
    rgb_before = mean(row["initialPsnr"] for row in frames)
    rgb_after = mean(row["finalPsnr"] for row in frames)
    depth_frames = [row for row in frames if "initialMedianDepthError" in row]
    metrics = {"เฟรมเพิ่ม": summary["addedFrames"], "แผนที่ความลึก": summary["depthMaps"],
               "Gaussian splats": variant["splats"], "PSNR ที่ 1080p": f"{rgb_before:.2f} → {rgb_after:.2f} dB"}
    if depth_frames:
        depth_before = mean(row["initialMedianDepthError"] for row in depth_frames)
        depth_after = mean(row["finalMedianDepthError"] for row in depth_frames)
        metrics["คลาดเคลื่อนเทียบ stereo depth"] = f"{depth_before:.2%} → {depth_after:.2%}"
    publish("export", "done", "เปิดฉากเต็มที่ปรับแล้วและสลับเทียบกับ 1080p เดิมได้จากมุมเดิม",
            current=1, total=1, images=images, metrics=metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("work/colmap"))
    parser.add_argument("--frames", type=Path, default=Path("work/frames"))
    parser.add_argument("--training", type=Path, default=Path("work/training"))
    parser.add_argument("--output", type=Path, default=Path("web/public/scene"))
    parser.add_argument("--video", type=Path, default=Path("input.mp4"))
    parser.add_argument("--fps", type=float, default=5)
    parser.add_argument("--front-frame", type=int, default=91)
    parser.add_argument("--audit", type=Path, help="Fixed-pose evaluation directory containing the omitted front frame")
    parser.add_argument("--title")
    parser.add_argument("--model-stem", default="chair")
    parser.add_argument("--glb", action="store_true", help="Export glTF splats with colored point fallback")
    parser.add_argument("--cameras-only", action="store_true")
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--add-surfaces", type=Path, metavar="TRAINING_DIR")
    variants.add_argument("--add-1080p", type=Path, metavar="TRAINING_DIR")
    variants.add_argument("--add-chair", type=Path, metavar="TRAINING_DIR")
    variants.add_argument("--add-room", type=Path, metavar="TRAINING_DIR")
    args = parser.parse_args()
    if args.add_surfaces:
        path = args.output / "scene.json"
        meta = json.loads(path.read_text())
        summary = json.loads((args.add_surfaces / "training_summary.json").read_text())
        base = meta["models"][0]
        if base["splats"] != summary["sourceSplats"]:
            raise ValueError("Surface refinement must use this scene's preview checkpoint")
        if summary["applied"]:
            key = "detail" if summary.get("detailSteps") else "surfaces"
            variant = export_model(args.add_surfaces, summary, args.output, key)
            base["label"] = "พรีวิวเดิม"
            label = "ปรับผิวละเอียด" if key == "detail" else "ลดฝุ่นและเติมผิว"
            variant.update(id=key, label=label, surfaceEvidence=summary)
            meta["models"] = [m for m in meta["models"] if m["id"] != key] + [variant]
            meta["defaultModel"] = variant["id"]
            meta.pop("surfaceNote", None)
            texture_index = Path("texture-views/index.json")
            if (args.output / texture_index).is_file() and json.loads((args.output / texture_index).read_text())["views"]:
                meta["viewTextures"] = texture_index.as_posix()
        else:
            meta["models"] = [m for m in meta["models"] if m["id"] not in ("surfaces", "detail")]
            meta["defaultModel"] = base["id"]
            meta.pop("viewTextures", None)
            meta["surfaceNote"] = "มุมกล้องยืนยันความลึกได้น้อย จึงแสดงพรีวิวเดิม"
        write_metadata(meta, path)
        return
    if args.add_1080p:
        add_1080p(args.add_1080p, args.output)
        return
    if args.add_chair:
        publish_chair(args.add_chair, args.output)
        return
    if args.add_room:
        publish_room(args.add_room, args.output)
        return

    reconstruction = pycolmap.Reconstruction(str(args.dataset / "sparse"))
    images = sorted(reconstruction.images.values(), key=lambda image: image.name)
    positions = np.array([image.projection_center() for image in images])
    rotations = np.array([image.cam_from_world().rotation.matrix() for image in images])
    forward = rotations[:, 2, :]
    projectors = np.eye(3) - forward[:, :, None] * forward[:, None, :]
    focus = np.linalg.lstsq(
        projectors.sum(axis=0), np.einsum("nij,nj->i", projectors, positions), rcond=None
    )[0]
    radius = float(np.median(np.linalg.norm(positions - focus, axis=1)))
    rough_up = -rotations[:, 1, :].mean(axis=0)
    rough_up /= np.linalg.norm(rough_up)
    points = np.array([point.xyz for point in reconstruction.points3D.values()])
    up = floor_up(points, focus, rough_up, radius)

    frame_numbers = np.array([int(Path(image.name).stem.split("_")[-1]) for image in images])
    front = int(np.argmin(np.abs(frame_numbers - args.front_frame)))
    samples = set(np.linspace(0, len(images) - 1, num=min(len(images), 8)).round().astype(int))
    if front not in samples:
        samples.remove(min(samples, key=lambda index: abs(index - front)))
        samples.add(front)

    args.output.mkdir(parents=True, exist_ok=True)
    home = images[front].name
    shots = [camera_shot(im, reconstruction.cameras[im.camera_id], args.dataset, args.output,
                         focus, radius, args.fps, im.name == home) for im in (images[i] for i in sorted(samples))]
    if args.audit:
        audit_dir = args.audit / "colmap"
        registered = json.loads((args.audit / "registration.json").read_text())["localized"]
        home = f"frame_{args.front_frame:05d}.jpg"
        if home not in registered or home in {im.name for im in images}:
            raise ValueError("The audit front frame must be localized and absent from the training sequence")
        audit_model = pycolmap.Reconstruction(str(audit_dir / "sparse"))
        photo = next(im for im in audit_model.images.values() if im.name == home)
        shot = camera_shot(photo, audit_model.cameras[photo.camera_id], audit_dir, args.output,
                           focus, radius, args.fps, True)
        shot["withheld"] = True
        shots.append(shot)
        shots.sort(key=lambda item: item["time"])

    metadata = {
        "video": video_metadata(args.video),
        "focus": focus.tolist(),
        "up": up.tolist(),
        "radius": radius,
        "homeView": home,
        "shots": shots,
        "stats": {
            "frames": len(images),
            "sampledFrames": len(list(args.frames.glob("frame_*.jpg"))),
            "points": reconstruction.num_points3D(),
            "reprojectionError": reconstruction.compute_mean_reprojection_error(),
        },
    }
    if args.title:
        metadata["title"] = args.title
        metadata["video"]["name"] = args.video.name
    if not args.cameras_only:
        summary = json.loads((args.training / "training_summary.json").read_text())
        variant = export_model(args.training, summary, args.output, args.model_stem)
        if args.glb:
            model_path = args.output / variant["download"]
            glb_path = model_path.with_suffix(".glb")
            export_glb(model_path, glb_path)
            variant["glb"] = glb_path.name
        metadata["models"] = [variant]

    write_metadata(metadata, args.output / "scene.json")


if __name__ == "__main__":
    main()
