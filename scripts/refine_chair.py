#!/usr/bin/env python3
"""Carve and refine a chair-only 3D Gaussian model using COLMAP and masks."""

import argparse
from dataclasses import dataclass, replace
import json
from pathlib import Path
import sys
from time import perf_counter

import cv2
import mlx.core as mx
from mlx.optimizers import Adam
import numpy as np
from PIL import Image, ImageDraw

from metal_ssim import metal_ssim
from pipeline_state import PIPELINE, update

GSPLAT = Path(__file__).resolve().parents[1] / ".tools/gsplat-mlx/scripts/test"
sys.path.insert(0, str(GSPLAT))
from colmap_360_dataset import load_colmap_scene
from scanner_points_training_utils import (
    ScannerPointsSHModel,
    camera_batch_arrays,
    image_to_u8,
    normalize_quats,
    render_sh_model,
    save_model_parameters_npz,
)

FIELDS = ("means", "quats", "log_scales", "features_dc", "features_rest", "opacity_logits")
NPZ_FIELDS = ("means", "quats_wxyz", "log_scales", "features_dc", "features_rest", "opacity_logits")
SIZE = (1920, 1080)
BACKGROUND = 0.025
KEY_VIEWS = (24, 60, 90)


def capture(model, camera, width, height, proxy=None):
    viewmat, intrinsic = camera_batch_arrays([camera], [0])
    if proxy is None:
        proxy = mx.zeros((1, 1, model.means.shape[1], 2))
    result = render_sh_model(model, proxy, viewmat, intrinsic, width, height, 16, 3)
    return result["render_colors"], result["render_alphas"]


def model_from(arrays):
    return ScannerPointsSHModel.from_arrays(*[mx.array(a, dtype=mx.float32) for a in arrays])


def angle_support(points, cameras, masks, *, report=False):
    """Vote on projected Gaussian centers using tolerant silhouette boundaries."""
    near = np.zeros(len(points), dtype=np.uint16)
    outside = np.zeros(len(points), dtype=np.uint16)
    for index, (camera, mask) in enumerate(zip(cameras, masks, strict=True), start=1):
        cam_points = points @ camera.viewmat[:3, :3].T + camera.viewmat[:3, 3]
        pixels = cam_points @ camera.K.T
        uv = pixels[:, :2] / np.maximum(pixels[:, 2:], 1e-5)
        x, y = np.rint(uv).astype(np.int32).T
        w, h = SIZE
        valid = (cam_points[:, 2] > 0) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
        distance = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 3)
        samples = distance[np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)]
        near += valid & (samples < 10)
        outside += valid & (samples > 29)
        if report and index % 14 == 0:
            update("carve", "running", "กำลังฉายศูนย์กลาง splats ลงใน mask ของหลายมุมกล้อง",
                   current=index, total=len(cameras))
    return near / len(cameras), outside / len(cameras)


def media_panel(path, images, captions):
    thumbs = []
    for image in images:
        thumb = Image.fromarray(image)
        thumb.thumbnail((470, 392))
        thumbs.append(thumb)
    widths = sum(image.width for image in thumbs) + 8 * (len(thumbs) + 1)
    panel = Image.new("RGB", (widths, max(image.height for image in thumbs) + 36), "#232925")
    draw = ImageDraw.Draw(panel)
    x = 8
    for image, caption in zip(thumbs, captions, strict=True):
        draw.text((x + 3, 8), caption, fill="#e6eee6")
        panel.paste(image, (x, 29))
        x += image.width + 8
    panel.save(PIPELINE / path, "WEBP", quality=90)


def resized_camera(camera, width, height):
    intrinsic = camera.K.copy()
    intrinsic[0] *= width / SIZE[0]
    intrinsic[1] *= height / SIZE[1]
    return replace(camera, K=intrinsic)


def compare_carve(original, carved, cameras):
    images = []
    for index in KEY_VIEWS:
        scaled_camera = resized_camera(cameras[index], 960, 540)
        before, _ = capture(original, scaled_camera, 960, 540)
        after, _ = capture(carved, scaled_camera, 960, 540)
        file = f"carve-{index:03d}.webp"
        media_panel(file, [image_to_u8(np.asarray(before[0])), image_to_u8(np.asarray(after[0]))],
                    ["1080p full scene", "Multi-view carve"])
        images.append({"path": file, "label": f"ก่อนและหลังคัดจุด · เฟรม {index + 1:03d}"})
    return images


@dataclass
class Target:
    camera: object
    color: mx.array
    alpha: mx.array
    weight: mx.array


def load_targets(cameras, masks, carved):
    targets = []
    width, height = 832, 1080
    for camera, mask in zip(cameras, masks, strict=True):
        # Use the first carve as a spatial prior to reject shadows or other
        # chairs mistakenly joined to a silhouette in an individual view.
        _, alpha = capture(carved, resized_camera(camera, 640, 360), 640, 360)
        prior = cv2.resize(np.asarray(alpha[0, ..., 0]), SIZE, interpolation=cv2.INTER_LINEAR)
        guard = cv2.dilate((prior > 0.14).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (51, 51)))
        cleaned = mask * guard
        x0, _, box_w, _ = cv2.boundingRect(cleaned)
        if box_w == 0:
            raise RuntimeError(f"The cropped mask is empty for {camera.image_name}")
        left = int(np.clip(x0 + box_w // 2 - width // 2, 0, SIZE[0] - width))
        crop = np.s_[:, left:left + width]
        photo = cv2.imread(str(camera.image_path))
        if photo is None:
            raise FileNotFoundError(camera.image_path)
        rgb = cv2.cvtColor(cv2.resize(photo, SIZE, interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)[crop]
        binary = cleaned[crop]
        soft = cv2.GaussianBlur(binary.astype(np.float32), (5, 5), 0.9)[..., None]
        color = (rgb.astype(np.float32) / 255) * soft + BACKGROUND * (1 - soft)
        edge = cv2.dilate(binary, np.ones((7, 7), np.uint8)) - cv2.erode(binary, np.ones((7, 7), np.uint8))
        # Downweight the uncertain border of a predicted mask, and leave more
        # freedom in places where an existing chair surface was omitted by SAM.
        unresolved = (prior[crop] > 0.30) & (binary == 0) & (guard[crop] != 0)
        weight = np.where((edge != 0) | unresolved, 0.34, 1).astype(np.float32)
        intrinsic = camera.K.copy()
        intrinsic[0, 2] -= left
        targets.append(Target(replace(camera, K=intrinsic),
                              mx.array(color[None]), mx.array(soft[None]),
                              mx.array(weight[None, ..., None])))
    return targets, width, height


def measured(targets, model, width, height):
    ious = []
    errors = []
    for target in targets:
        rgb, alpha = capture(model, target.camera, width, height)
        reference = target.alpha > 0.5
        estimate = alpha > 0.5
        iou = mx.sum(reference & estimate) / mx.maximum(mx.sum(reference | estimate), 1)
        mae = mx.sum(mx.abs(rgb - target.color) * reference) / mx.maximum(3 * mx.sum(reference), 1)
        mx.eval(iou, mae)
        ious.append(iou.item())
        errors.append(mae.item())
    return {"maskIou": float(np.mean(ious)), "foregroundMae": float(np.mean(errors))}


def snapshot(step, target, model, width, height):
    rgb, alpha = capture(model, target.camera, width, height)
    file = f"refine-{step:04d}.webp"
    alpha_rgb = np.repeat(image_to_u8(np.asarray(alpha[0])), 3, axis=2)
    media_panel(file, [image_to_u8(np.asarray(target.color[0])), image_to_u8(np.asarray(rgb[0])), alpha_rgb],
                ["Masked input", f"Render at step {step}", "Rendered opacity"])
    return {"path": file, "label": f"รอบ {step:,} · ภาพใส่ mask, ภาพเรนเดอร์, ความทึบ"}


def refine(model, targets, width, height, steps, publish):
    learning_rates = (0.000042, 0.0006, 0.0013, 0.0014, 0.000065, 0.012)
    optimizers = [Adam(learning_rate=rate) for rate in learning_rates]
    proxy = mx.zeros((1, 1, model.means.shape[1], 2))

    def objective(params, target):
        predicted, alpha = capture(ScannerPointsSHModel.from_arrays(*params), target.camera, width, height, proxy)
        edge_aware = mx.mean(mx.abs(alpha - target.alpha) * target.weight)
        color_error = mx.mean(mx.abs(predicted - target.color) * target.weight)
        detail = 1.0 - metal_ssim(predicted, target.color, 7)
        return color_error * 0.84 + detail * 0.16 + edge_aware * 0.36

    value_and_grad = mx.value_and_grad(objective, argnums=0)
    rng = np.random.default_rng(43)
    order = rng.permutation(len(targets))
    for step in range(1, steps + 1):
        index = (step - 1) % len(targets)
        if index == 0 and step > 1:
            order = rng.permutation(len(targets))
        params = tuple(getattr(model, key) for key in FIELDS)
        value, gradients = value_and_grad(params, targets[order[index]])
        for field, grad, optimizer, rate in zip(FIELDS, gradients, optimizers, learning_rates, strict=True):
            optimizer.learning_rate = rate * 0.35 ** ((step - 1) / max(steps - 1, 1))
            optimizer.update(model, {field: grad})
        model.quats = normalize_quats(model.quats)
        mx.eval(value, *model.trainable_parameters().values())
        if step == 1 or step % 25 == 0 or step == steps:
            loss = float(value.item())
            if not np.isfinite(loss):
                raise ValueError(f"Loss is non-finite at step {step}")
            print(f"step={step:04d}/{steps} objective={loss:.6f}", flush=True)
            publish(step, loss)


def run(args):
    t0 = perf_counter()
    mx.set_default_device(mx.gpu)
    mx.set_cache_limit(2 * 1024**3)
    raw = json.loads((PIPELINE.parent / "scene.json").read_text())
    focus, up = np.asarray(raw["focus"]), np.asarray(raw["up"])
    radius = raw["radius"]
    scene = load_colmap_scene(args.dataset, factor=1, width=SIZE[0], height=SIZE[1],
                              test_every=12, normalize_world_space=False)
    cameras = scene.cameras
    masks = []
    for camera in cameras:
        path = args.masks / f"{Path(camera.image_name).stem}.png"
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(path)
        masks.append((cv2.resize(image, SIZE, interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8))
    train_frames = [i for i in range(len(cameras)) if i % 12 != 0 and 0.059 < masks[i].mean() < 0.187]
    if len(train_frames) < 60:
        raise RuntimeError("Too few reliable silhouettes")
    train_cams = [cameras[i] for i in train_frames]
    train_masks = [masks[i] for i in train_frames]
    with np.load(args.checkpoint) as checkpoint:
        arrays = [checkpoint[key] for key in NPZ_FIELDS]
    points = arrays[0][0]
    heights = (points - focus) @ up
    horizontal = points - focus - heights[:, None] * up
    nearby = (np.linalg.norm(horizontal, axis=1) < radius * 0.46) & (abs(heights) < radius * 0.5)
    candidates = np.flatnonzero(nearby)
    update("carve", "running", "กำลังเปรียบเทียบตำแหน่ง splats กับกรอบเก้าอี้จากหลายมุม",
           current=0, total=len(train_cams), metrics={"Splats ต้นฉบับ": len(points)})
    near, outside = angle_support(points[candidates], train_cams, train_masks, report=True)
    kept = candidates[(near > 0.74) & (outside < 0.12)]
    if not 3000 < len(kept) < len(points) * 0.5:
        raise RuntimeError(f"Unexpected carve result: {len(kept)}/{len(points)}")
    print(f"Kept {len(kept):,} / {len(points):,} from {len(train_cams)} camera silhouettes.", flush=True)
    model = model_from([value[:, kept] for value in arrays])
    media = compare_carve(model_from(arrays), model, cameras)
    update("carve", "done", "เก็บ splats ที่อยู่ในเงาร่างเก้าอี้สอดคล้องกันหลายมุม",
           current=len(train_cams), total=len(train_cams), images=media,
           metrics={"ก่อนคัด": len(points), "หลังคัด": len(kept), "มุมที่ใช้": len(train_cams)})

    args.output.mkdir(parents=True, exist_ok=True)
    update("refine", "running", "กำลังเตรียมภาพครอปจาก 1080p สำหรับเทรนบน MLX / Metal",
           current=0, total=args.steps)
    evaluation_frames = [i for i in range(0, len(cameras), 12)]
    views = train_frames + evaluation_frames + [90]
    targets, width, height = load_targets([cameras[i] for i in views], [masks[i] for i in views], model)
    evaluation_targets = targets[len(train_frames):-1]
    before = measured(evaluation_targets, model, width, height)
    print(f"Before refinement: {before}, crop size={width}x{height}", flush=True)
    gallery = [snapshot(0, targets[-1], model, width, height)]

    def publish(step, loss):
        if step % 100 == 0 or step == args.steps:
            gallery.append(snapshot(step, targets[-1], model, width, height))
        update("refine", "running", "กำลังปรับสี ขอบ และความทึบของเก้าอี้เทียบกับ mask ในแต่ละมุม",
               current=step, total=args.steps, images=gallery,
               metrics={"MLX loss ล่าสุด": f"{loss:.5f}", "ขนาดภาพครอป": f"{width} × {height}"})

    refine(model, targets[:len(train_frames)], width, height, args.steps, publish)
    # A final conservative cut removes very faint splats that remain outside
    # the consensus silhouette after refinement.
    near, outside = angle_support(np.asarray(model.means[0]), train_cams, train_masks)
    opacity = np.asarray(model.opacities[0])
    final_keep = ((near >= 0.67) & (outside < 0.17) & (opacity > 0.02))
    if np.count_nonzero(final_keep) < 3000:
        raise RuntimeError("Final pruning removed too much of the subject")
    model = model_from([np.asarray(getattr(model, field))[:, final_keep] for field in FIELDS])
    after = measured(evaluation_targets, model, width, height)
    last = snapshot(args.steps, targets[-1], model, width, height)
    gallery[-1] = last
    summary = {
        "normalize_world_space": False, "width": SIZE[0], "height": SIZE[1],
        "steps": args.steps, "crop": [width, height], "sourceSplats": len(points),
        "carvedSplats": len(kept), "splats": int(final_keep.sum()),
        "evalBefore": before, "evalAfter": after,
        "trainFrames": train_frames, "evalFrames": evaluation_frames,
        "elapsedSeconds": perf_counter() - t0,
    }
    save_model_parameters_npz(args.output / "trained_model_params.npz", model, "sh", 3, 3, summary)
    (args.output / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary, flush=True)
    update("refine", "done", "ปรับเก้าอี้และคัดจุดโปร่งจางนอกเงาร่างเรียบร้อย",
           current=args.steps, total=args.steps, images=gallery,
           metrics={"Splats หลังปรับ": int(final_keep.sum()), "IoU เทียบ mask": f"{after['maskIou']:.1%}"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("work/1080p/colmap"))
    parser.add_argument("--masks", type=Path, default=Path("work/chair-only/tracked"))
    parser.add_argument("--checkpoint", type=Path, default=Path("work/1080p/training/trained_model_params.npz"))
    parser.add_argument("--output", type=Path, default=Path("work/chair-only/training"))
    parser.add_argument("--steps", type=int, default=850)
    try:
        run(parser.parse_args())
    except Exception as error:
        status = json.loads((PIPELINE / "status.json").read_text())
        active = "refine" if status["stages"]["carve"]["state"] == "done" else "carve"
        update(active, "error", str(error))
        raise
