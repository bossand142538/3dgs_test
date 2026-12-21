"""Fit higher-resolution RGB detail on the same training poses as a Studio surface checkpoint."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]


def train_detail(dataset, training, output, steps=540, long_edge=1280, depth=None):
    start = perf_counter()
    if steps < 4 or long_edge < 16:
        raise ValueError("Detail training requires at least four steps and a long edge of 16 pixels")
    source = json.loads((training / "training_summary.json").read_text())
    if source.get("normalize_world_space", True) or not source.get("applied"):
        raise ValueError("Detail training requires a calibrated, refined surface checkpoint")
    checkpoint = training / "trained_model_params.npz"
    with np.load(checkpoint) as data:
        degree = int(data["active_sh_degree"])
    photos = (p for p in sorted((dataset / "images").rglob("*"))
              if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff"})
    photo = next(photos, None)
    if photo is None:
        raise FileNotFoundError(f"No training images under {dataset / 'images'}")
    with Image.open(photo) as image:
        scale = min(1, long_edge / max(image.size))
        width, height = [max(2, 2 * round(side * scale / 2)) for side in image.size]
    if output.resolve() == training.resolve() or (output / "training_summary.json").exists():
        raise ValueError("Use a new detail output directory to preserve the existing model")
    output.mkdir(parents=True, exist_ok=True)
    from refine_room import FILE_FIELDS, load_colmap_scene, model_from, save_model_parameters_npz
    from refine_surfaces import fit
    from surface_evidence import verify_training_evidence
    import mlx.core as mx

    depth = depth if depth is not None else training.parent / "surface-depth"
    info = json.loads((depth / "summary.json").read_text())
    every = source["testEvery"]
    scene = load_colmap_scene(dataset, 1, width, height, test_every=every, normalize_world_space=False)
    verify_training_evidence(scene.cameras, (width, height), every, depth, info)
    if len(info["maps"]) < 3:
        raise ValueError("Detail training requires the original training-only stereo evidence")
    # Limit density changes in the first phase and reapply stereo supervision
    # after splitting: image-only optimization can place geometry in free space.
    rgb_steps = max(3, 2 * steps // 3)
    stereo_steps = steps - rgb_steps
    color_dir = output / "rgb-stage"
    subprocess.run([
        sys.executable, "-u", ROOT / "scripts/train_preview_metal_ssim.py",
        "--data", dataset, "--data-factor", "1", "--out-dir", color_dir,
        "--init-model-npz", checkpoint, "--no-normalize-world-space", "--no-write-train-comparisons",
        "--width", str(width), "--height", str(height), "--sh-degree", str(degree),
        "--test-every", str(every), "--eval-max-frames", "10", "--steps", str(rgb_steps),
        "--means-lr", "1.4e-5", "--scales-lr", "0.0012", "--opacities-lr", "0.010",
        "--sh0-lr", "0.0014", "--shn-lr", "0.00008", "--quats-lr", "0.0005",
        "--refine-start-iter", str(max(1, rgb_steps // 6)), "--refine-stop-iter", str(max(3, 2 * rgb_steps // 3)),
        "--refine-every", str(max(1, rgb_steps // 4)), "--refine-grow-grad2d", "0.00032",
        "--refine-reset-every", str(steps + 1), "--mlx-cache-limit-gb", "2", "--log-interval", "100",
    ], check=True)
    mx.set_default_device(mx.gpu)
    mx.set_cache_limit(2 * 1024 ** 3)
    with np.load(color_dir / checkpoint.name) as data:
        model = model_from([data[key] for key in FILE_FIELDS])
        maximum = int(data["max_sh_degree"])
    fit(model, scene.cameras, (width, height), depth, info, stereo_steps, degree, scene.scene_scale, False,
        preview_phase="detail", step_offset=rgb_steps)
    report = {**source, "width": width, "height": height,
              "detailSteps": steps, "steps": source["steps"] + steps,
              "detailRgbSteps": rgb_steps, "detailStereoSteps": stereo_steps,
              "detailInputSplats": source["splats"], "splats": int(model.means.shape[1])}
    temp_model = output / "pending.npz"
    save_model_parameters_npz(temp_model, model, "sh", degree, maximum, report)
    temp_model.replace(output / checkpoint.name)
    report["detailSeconds"] = round(perf_counter() - start, 3)
    pending = output / "training_summary.tmp"
    pending.write_text(json.dumps(report, indent=2) + "\n")
    pending.replace(output / "training_summary.json")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--training", type=Path, required=True, help="Surface refinement output")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=540)
    parser.add_argument("--long-edge", type=int, default=1280)
    parser.add_argument("--depth", type=Path, help="Original training stereo evidence (default: sibling surface-depth)")
    print(json.dumps(train_detail(**vars(parser.parse_args()))), flush=True)
