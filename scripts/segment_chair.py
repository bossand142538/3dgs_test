#!/usr/bin/env python3
"""Segment the centered scan subject in COLMAP frames without click prompts."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from pipeline_state import PIPELINE, update


def prompt_box(image, camera, center):
    point = image.cam_from_world() * center
    pixel = camera.img_from_cam(point)
    w, h = camera.width, camera.height
    # The optical axis follows the chair. Blend the common 3D focus into the
    # image center so occasional framing changes do not shift the prompt far.
    x = np.clip(0.4 * pixel[0] + 0.6 * w / 2, 0.44 * w, 0.56 * w)
    return np.array([x - w * 0.205, 0, x + w * 0.205, h - 1], dtype=np.float32)


def clean_mask(binary):
    count, components, stats, _ = cv2.connectedComponentsWithStats(np.ascontiguousarray(binary, dtype=np.uint8))
    if count <= 1:
        raise ValueError("SAM 2 returned an empty mask")
    root = int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1
    anchor = ((components == root).astype(np.uint8) ^ 1)
    distance = cv2.distanceTransform(anchor, cv2.DIST_L2, 3)
    kept = np.zeros(count, dtype=bool)
    kept[root] = True
    for region in range(1, count):
        if region != root and stats[region, cv2.CC_STAT_AREA] >= 35:
            x, y, w, h = stats[region, :4]
            zone = np.s_[y:y+h, x:x+w]
            kept[region] = np.min(distance[zone][components[zone] == region]) <= 42
    return kept[components].astype(np.uint8)


def write_overlay(photo, mask, path):
    tint = photo.copy()
    tint[mask != 0] = (95, 223, 114)
    overlay = cv2.addWeighted(photo, 0.63, tint, 0.37, 0)
    edges = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    cv2.drawContours(overlay, edges, -1, (148, 251, 188), 2)
    w = 740
    h = round(w * photo.shape[0] / photo.shape[1])
    cv2.imwrite(str(path), cv2.resize(overlay, (w, h), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_WEBP_QUALITY, 86])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("work/1080p/colmap"))
    parser.add_argument("--weights", type=Path, default=Path(".tools/sam2-weights/sam2.1_hiera_base_plus.pt"))
    parser.add_argument("--out", type=Path, default=Path("work/chair-only/masks"))
    parser.add_argument("--prepare", action="store_true", help="Write COLMAP prompts in a separate process")
    args = parser.parse_args()
    prompts_path = args.out.parent / "prompts.json"
    if args.prepare:
        import pycolmap

        reconstruction = pycolmap.Reconstruction(str(args.dataset / "sparse"))
        images = sorted(reconstruction.images.values(), key=lambda image: image.name)
        focus = np.asarray(json.loads((PIPELINE.parent / "scene.json").read_text())["focus"])
        prompts = {image.name: prompt_box(image, reconstruction.cameras[image.camera_id], focus).tolist() for image in images}
        prompts_path.parent.mkdir(parents=True, exist_ok=True)
        prompts_path.write_text(json.dumps(prompts, indent=2) + "\n")
        return

    # COLMAP and PyTorch load different OpenMP runtimes on macOS.
    import torch
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    prompts = json.loads(prompts_path.read_text())
    images = list(prompts)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    update("masks", "running", f"กำลังเตรียม SAM 2.1 และสร้างกรอบจากตำแหน่งกล้อง ({device.upper()})", current=0, total=len(images))
    predictor = SAM2ImagePredictor(build_sam2(
        "configs/sam2.1/sam2.1_hiera_b+.yaml", str(args.weights), device=device
    ))
    args.out.mkdir(parents=True, exist_ok=True)
    gallery = []
    metrics = []
    for index, name in enumerate(images):
        photo = cv2.imread(str(args.dataset / "images" / name))
        if photo is None:
            raise FileNotFoundError(name)
        box = np.asarray(prompts[name], dtype=np.float32)
        predictor.set_image(cv2.cvtColor(photo, cv2.COLOR_BGR2RGB))
        masks, scores, _ = predictor.predict(box=box, multimask_output=False)
        mask = clean_mask(masks[0])
        fraction = float(mask.mean())
        if not 0.035 <= fraction <= 0.30:
            # A narrow candidate excludes nearby chairs if the first box captured a group.
            inset = 0.035 * photo.shape[1]
            narrow = box + np.array([inset, 0, -inset, 0], dtype=np.float32)
            candidates, scores, _ = predictor.predict(box=narrow, multimask_output=True)
            for candidate in np.argsort(scores)[::-1]:
                alternative = clean_mask(candidates[candidate])
                if 0.035 <= alternative.mean() <= 0.30:
                    mask = alternative
                    fraction = float(mask.mean())
                    break
        if not 0.035 <= fraction <= 0.30:
            raise RuntimeError(f"Unexpected foreground coverage for {name}: {fraction:.1%}")
        path = args.out / f"{Path(name).stem}.png"
        if not cv2.imwrite(str(path), mask * 255):
            raise OSError(f"Couldn't write {path}")
        metrics.append({"frame": name, "coverage": fraction, "box": list(map(int, cv2.boundingRect(mask)))})
        if index in {0, 12, 24, 36, 48, 60, 72, 84, 90, 96}:
            filename = f"mask-{index:03d}.webp"
            write_overlay(photo, mask, PIPELINE / filename)
            gallery.append({"path": filename, "label": f"Mask เฟรม {index + 1:03d}"})
        if index % 4 == 0 or index + 1 == len(images):
            update("masks", "running", "SAM 2.1 กำลังแยกเก้าอี้จากเฟรม แล้วเก็บ mask สำหรับคัดจุด 3D",
                   current=index + 1, total=len(images), images=gallery,
                   metrics={"เฟรมที่มี mask": index + 1, "พื้นที่ mask ล่าสุด": f"{fraction:.1%}"})
            print(f"{name} {index+1}/{len(images)} area={fraction:.3f}", flush=True)
    (args.out.parent / "mask-summary.json").write_text(json.dumps(metrics, indent=2) + "\n")
    update("masks", "done", "สร้าง mask ของเก้าอี้ครบทุกเฟรมจากกรอบที่คำนวณโดยอัตโนมัติ",
           current=len(images), total=len(images), images=gallery,
           metrics={"เฟรมที่มี mask": len(images), "ขนาด mask เฉลี่ย": f"{np.mean([m['coverage'] for m in metrics]):.1%}"})


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        update("masks", "error", str(error))
        raise
