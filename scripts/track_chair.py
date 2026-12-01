#!/usr/bin/env python3
"""Refine the image masks with SAM 2 video tracking from automatic anchors."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from sam2.build_sam import build_sam2_video_predictor

from pipeline_state import PIPELINE, update
from segment_chair import clean_mask, write_overlay


def anchor_score(mask):
    h, w = mask.shape
    x, y, box_width, box_height = cv2.boundingRect(mask)
    area = mask.mean()
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    perimeter = sum(cv2.arcLength(contour, True) for contour in contours)
    return (
        1.6 * box_height / h - 5 * abs(area - 0.12)
        - 2.5 * abs((x + box_width / 2) / w - 0.5)
        - 5 * max(0, box_width / w - 0.36)
        - 0.14 * perimeter / h
    )


@torch.inference_mode()
def run(args):
    names = list(json.loads((args.masks.parent / "prompts.json").read_text()))
    frames = args.out.parent / "track-frames"
    frames.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    masks = []
    for index, name in enumerate(names):
        link = frames / f"{index:05d}.jpg"
        if not link.exists():
            link.symlink_to((args.dataset / "images" / name).resolve())
        masks.append(cv2.imread(str(args.masks / f"{Path(name).stem}.png"), cv2.IMREAD_GRAYSCALE) > 0)
    scores = [anchor_score(mask.astype(np.uint8)) for mask in masks]
    # At least one clear anchor per section of the orbit keeps the tracker from
    # drifting to neighbouring furniture when the chair turns around.
    anchors = [
        max(range(start, min(start + 18, len(names))), key=lambda i: scores[i])
        for start in range(0, len(names), 18)
    ]
    print(f"Automatic anchors: {anchors}", flush=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    update("masks", "running", "กำลังให้ SAM 2.1 ติดตามเก้าอี้ตามเวลาและตรวจเงาที่ติดมา", current=0, total=len(names))
    predictor = build_sam2_video_predictor("configs/sam2.1/sam2.1_hiera_b+.yaml", str(args.weights),
                                          device=device, apply_postprocessing=False)
    state = predictor.init_state(str(frames), offload_video_to_cpu=True, offload_state_to_cpu=True)
    for index in anchors:
        predictor.add_new_mask(state, index, 1, masks[index])
    gallery = []
    frame_stats = []
    for number, _, logits in predictor.propagate_in_video(state, start_frame_idx=0):
        stem = Path(names[number]).stem
        candidate = (logits[0, 0] > 0).cpu().numpy()
        mask = clean_mask(candidate) if candidate.any() else masks[number].astype(np.uint8)
        if mask.mean() < 0.045 or mask.mean() > 0.20:
            mask = masks[number].astype(np.uint8)
        if not cv2.imwrite(str(args.out / f"{stem}.png"), mask * 255):
            raise OSError(f"Couldn't write mask {stem}")
        intersection = np.count_nonzero(mask & masks[number])
        union = np.count_nonzero(mask | masks[number])
        frame_stats.append({"frame": names[number], "area": float(mask.mean()), "iouImageMask": intersection / union})
        if number in {0, 12, 24, 36, 48, 60, 72, 84, 90, 96}:
            filename = f"tracked-{number:03d}.webp"
            photo = cv2.imread(str(args.dataset / "images" / names[number]))
            write_overlay(photo, mask, PIPELINE / filename)
            gallery.append({"path": filename, "label": f"Mask ติดตาม เฟรม {number + 1:03d}"})
        if number % 8 == 0:
            update("masks", "running", "กำลังติดตามรูปทรงเก้าอี้ข้ามเฟรมด้วย SAM 2.1",
                   current=number + 1, total=len(names), images=gallery,
                   metrics={"เฟรมที่ตรวจแล้ว": number + 1, "เฟรมตั้งต้น": len(anchors)})
    (args.out.parent / "track-summary.json").write_text(json.dumps(frame_stats, indent=2) + "\n")
    update("masks", "done", "สร้างกรอบอัตโนมัติแล้วติดตามเก้าอี้ครบทุกมุมในวิดีโอ",
           current=len(names), total=len(names), images=gallery,
           metrics={"เฟรมที่มี mask": len(names), "เฟรมตั้งต้นอัตโนมัติ": len(anchors)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("work/1080p/colmap"))
    parser.add_argument("--weights", type=Path, default=Path(".tools/sam2-weights/sam2.1_hiera_base_plus.pt"))
    parser.add_argument("--masks", type=Path, default=Path("work/chair-only/masks"))
    parser.add_argument("--out", type=Path, default=Path("work/chair-only/tracked"))
    try:
        run(parser.parse_args())
    except Exception as error:
        update("masks", "error", str(error))
        raise
