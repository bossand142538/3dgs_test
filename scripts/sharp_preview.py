#!/usr/bin/env python3
"""Predict a nearby-view research preview from a photo or one frame of a video on Apple MPS."""

import argparse
import json
import logging
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from PIL import Image
from plyfile import PlyData, PlyElement
import torch
from sharp.cli.predict import predict_image
from sharp.models import PredictorParams, create_predictor
from sharp.utils import color_space, io
from sharp.utils.gaussians import convert_rgb_to_spherical_harmonics


ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "work/sharp/sharp_2572gikvuh.pt"
VIDEO_SUFFIXES = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi"}


def source_frame(source, at, temp):
    if source.suffix.lower() not in VIDEO_SUFFIXES:
        if at is not None:
            raise ValueError("--at selects a time in a video")
        return source, 0.0, 0.0
    duration = float(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(source),
    ]))
    seconds = duration / 2 if at is None else at
    if not 0 <= seconds < duration:
        raise ValueError(f"--at must be between 0 and {duration:.2f} seconds")
    frame = temp / "frame.png"
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-ss", str(seconds),
                    "-i", str(source), "-map", "0:V:0", "-frames:v", "1", str(frame)], check=True)
    if not frame.exists():
        raise ValueError(f"No frame at {seconds:.3f} seconds")
    return frame, seconds, duration


def export(gaussians, path):
    """Write a standard SH0 PLY using the upstream SHARP display-space convention."""
    positions = gaussians.mean_vectors[0]
    colors = convert_rgb_to_spherical_harmonics(color_space.linearRGB2sRGB(gaussians.colors[0]))
    logits = torch.logit(gaussians.opacities[0], eps=1e-7)
    scales = gaussians.singular_values[0].clamp_min(1e-12).log()
    rows = torch.cat((positions, colors, logits.reshape(-1, 1), scales, gaussians.quaternions[0]), dim=1)
    data = np.ascontiguousarray(rows.cpu().numpy(), dtype="<f4")
    if not np.isfinite(data).all():
        raise ValueError("SHARP produced nonfinite Gaussian parameters")
    names = ["x", "y", "z", *(f"f_dc_{i}" for i in range(3)), "opacity",
             *(f"scale_{i}" for i in range(3)), *(f"rot_{i}" for i in range(4))]
    vertices = data.view([(name, "<f4") for name in names]).reshape(-1)
    PlyData([PlyElement.describe(vertices, "vertex")], byte_order="<").write(path)
    front = data[(data[:, 2] > 0) & (data[:, 6] > -4), 2]
    if not len(front):
        raise ValueError("No visible geometry in front of the source camera")
    return len(data), float(np.median(front))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="Local Splat Studio scene directory")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--at", type=float, help="Video timestamp in seconds (default: midpoint)")
    parser.add_argument("--focal-px", type=float, help="Override SHARP's EXIF/30 mm focal-length estimate")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if not args.checkpoint.is_file():
        parser.error("Install Apple's research model using scripts/setup_sharp.sh")
    if not torch.backends.mps.is_available():
        parser.error("PyTorch MPS is unavailable on this machine")
    if args.focal_px is not None and (not math.isfinite(args.focal_px) or args.focal_px <= 0):
        parser.error("--focal-px must be finite and positive")

    started = perf_counter()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent, prefix=".sharp-") as folder:
        temp = Path(folder)
        frame, seconds, duration = source_frame(args.source, args.at, temp)
        pixels, _, focal = io.load_rgb(frame)
        focal = args.focal_px or float(focal)
        height, width = pixels.shape[:2]
        thumbnail = Image.fromarray(pixels)
        thumbnail.thumbnail((960, 720))
        thumbnail.save(temp / "source.webp", quality=90)
        load_start = perf_counter()
        model = create_predictor(PredictorParams())
        weights = torch.load(args.checkpoint, weights_only=True, map_location="cpu", mmap=True)
        model.load_state_dict(weights, assign=True)
        del weights
        model.eval().to("mps")
        torch.mps.synchronize()
        inference_start = perf_counter()
        with torch.inference_mode():
            prediction = predict_image(model, pixels, focal, torch.device("mps"))
        torch.mps.synchronize()
        export_start = perf_counter()
        del model
        torch.mps.empty_cache()
        count, focus_depth = export(prediction, temp / "model.ply")
        focus = [0, 0, focus_depth]
        elapsed = perf_counter() - started
        run = {
            "method": "sharp", "device": "mps", "torch": torch.__version__, "sourceSeconds": seconds,
            "focalPx": focal, "sourceSize": [width, height], "splats": count,
            "seconds": {"source": load_start - started, "load": inference_start - load_start,
                        "predictAndUnproject": export_start - inference_start,
                        "export": elapsed - (export_start - started), "total": elapsed},
            "modelLicense": "https://github.com/apple-aiml-research/ml-sharp/blob/main/LICENSE_MODEL",
        }
        meta = {
            "method": "sharp", "title": f"{args.source.stem} · พรีวิวมุมใกล้จากเฟรมเดียว",
            "video": {"name": args.source.name, "width": width, "height": height, "duration": duration},
            "focus": focus, "up": [0, -1, 0], "radius": focus_depth, "homeView": "source",
            "shots": [{"name": "source", "image": "source.webp", "time": seconds,
                       "position": [0, 0, 0], "target": focus, "imageAspect": width / height,
                       "fov": math.degrees(2 * math.atan(height / (2 * focal)))}],
            "stats": {"frames": 1, "sampledFrames": 1},
            "models": [{"id": "sharp", "width": width, "height": height, "splats": count,
                        "steps": 0, "engine": "Apple SHARP / PyTorch MPS",
                        "model": "model.ply", "download": "model.ply"}],
        }
        (temp / "run.json").write_text(json.dumps(run, indent=2) + "\n")
        (temp / "scene.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
        args.output.mkdir(exist_ok=True)
        for name in ("model.ply", "source.webp", "run.json", "scene.json"):
            (temp / name).replace(args.output / name)
        print(json.dumps(run, indent=2))


if __name__ == "__main__":
    main()
