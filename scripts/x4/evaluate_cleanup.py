"""Compare X4 checkpoints on the saved RGB split and held-out stereo references."""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from x4.stereo_seeds import capture, load_depth
from x4.train_x4 import image_rgba, masked_loss


def evaluation_views(cameras, split, audit):
    """Check the split at the physical capture level, across both lenses."""
    held = set(split["holdout_capture_indices"])
    if audit["split"] != "audit" or set(audit["holdout_times"]) != held:
        raise ValueError("Expected an audit of the checkpoint's exact held-out times")
    withheld = {name for name in cameras if capture(name) in held}
    if withheld != set(split["withheld"]) or {capture(n) for n in withheld} != held:
        raise ValueError("The saved split does not match these X4 cameras")
    rgb = set(split["scored"])
    if not rgb or not rgb <= withheld or len(rgb) != len(split["scored"]):
        raise ValueError("Expected unique, held-out RGB views")
    depth = set()
    training = cameras.keys() - withheld
    for row in audit["maps"]:
        name, peers = row["name"], set(row["peers"])
        if name in depth or name not in withheld:
            raise ValueError(f"Duplicate or non-held-out stereo reference {name}")
        if not peers <= training or len({capture(p) for p in peers}) < 2:
            raise ValueError(f"Expected independent training peers for {name}")
        depth.add(name)
    return rgb, depth


def depth_errors(inverse, measured):
    """Use the same stereo denominator for both models, including empty rays."""
    sampled = cv2.resize(inverse, measured.shape[::-1], interpolation=cv2.INTER_LINEAR)
    valid = measured > 0
    values = sampled[valid]
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("Nonfinite or negative rendered inverse depth")
    # Missing foreground must not improve the score by shrinking its denominator.
    present = values > 0
    ratio = np.full(values.shape, np.inf, dtype=np.float64)
    np.divide(1.0, values * measured[valid], out=ratio, where=present)
    near = ratio < 0.8
    far = ratio > 1.2
    stats = {
        "median_relative_error": (
            float(np.median(np.abs(ratio[present] - 1))) if present.any() else None
        ),
        "too_near_pixels": int(near.sum()),
        "too_near_percent": float(100 * near.mean()),
        "too_far_or_missing_pixels": int(far.sum()),
        "missing_pixels": int((~present).sum()),
    }
    overlay = np.zeros_like(valid)
    overlay[valid] = near
    return stats, overlay


def summarize(rows, label):
    colors = [row[label] for row in rows if "psnr" in row[label]]
    depth = [row[label] for row in rows if "depth_pixels" in row]
    metrics = {key: float(np.mean([r[key] for r in colors])) for key in ("psnr", "ssim")}
    if depth:
        total = sum(row.get("depth_pixels", 0) for row in rows)
        for key in ("too_near", "too_far_or_missing", "missing"):
            count = sum(r[key + "_pixels"] for r in depth)
            metrics[key + "_pixels"] = count
            metrics[key + "_percent"] = 100 * count / total
        errors = [r["median_relative_error"] for r in depth if r["median_relative_error"] is not None]
        metrics["mean_view_median_relative_error"] = (
            float(np.mean(errors)) if errors else None
        )
    return metrics


def save_panels(output, kind, name, panels, headers):
    path = Path(kind) / Path(name).with_suffix(".png")
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Expected a relative X4 camera name, got {name!r}")
    (output / path).parent.mkdir(parents=True, exist_ok=True)
    h, w = panels[0].shape[:2]
    sheet = Image.new("RGB", (3 * w, h + 36), "#18202a")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=16)
    for i, (pixels, title) in enumerate(zip(panels, headers, strict=True)):
        sheet.paste(Image.fromarray(pixels), (i * w, 36))
        draw.text((i * w + 8, 8), title, fill="white", font=font)
    sheet.save(output / path, compress_level=2)
    return path.as_posix()


def trajectory_scale(previous, current, held):
    """Scale old depths to the new reconstruction using training lens positions only."""
    names = sorted(
        name for name in previous.keys() & current.keys()
        if name.startswith("a_mid/") and capture(name) not in held
    )
    if len(names) < 3:
        raise ValueError("Need at least three shared training positions to compare runs")

    def centered(cameras):
        poses = np.array([cameras[name].viewmat for name in names], dtype=np.float64)
        centers = -np.einsum("nji,nj->ni", poses[:, :3, :3], poses[:, :3, 3])
        return centers - centers.mean(axis=0)

    before, after = centered(previous), centered(current)
    if min(np.linalg.norm(before), np.linalg.norm(after)) < 1e-6:
        raise ValueError("Cannot estimate relative scale from stationary cameras")
    left, _, right = np.linalg.svd(before.T @ after)
    if np.linalg.det(left @ right) < 0:
        left[:, -1] *= -1
    rotated = before @ left @ right
    scale = float((rotated * after).sum() / (before ** 2).sum())
    relative_error = float(np.linalg.norm(rotated * scale - after) / np.linalg.norm(after))
    if not np.isfinite(relative_error) or relative_error > 0.03 or scale <= 0:
        raise ValueError("Camera trajectories do not align closely enough to compare depth")
    return {"training_positions": len(names), "depth_scale": scale, "relative_error": relative_error}


def compare(work, split, baseline, enhanced, output, size=960, images=True, *,
            baseline_work=None, baseline_split=None):
    import mlx.core as mx
    from refine_room import camera_batch_arrays, image_to_u8, load_colmap_scene, render
    from train_360_points_multiview_3dgs_mlx import load_sh_checkpoint

    data = work / "colmap"
    audit_dir = work / "stereo-audit"
    sources = (data, work / "stereo", audit_dir, split.parent, baseline.parent, enhanced.parent)
    if output.resolve() in {source.resolve() for source in sources}:
        raise ValueError("Choose a comparison directory separate from the inputs")
    audit = json.loads((audit_dir / "metrics.json").read_text())
    saved = json.loads(split.read_text())
    scene = load_colmap_scene(data, 1, size, size, normalize_world_space=False)
    cameras = {cam.image_name: cam for cam in scene.cameras}
    rgb_names, depth_names = evaluation_views(cameras, saved, audit)
    if (baseline_work is None) != (baseline_split is None):
        raise ValueError("Comparing runs requires both baseline-work and baseline-split")
    original = cameras
    alignment = None
    if baseline_work is not None:
        old = load_colmap_scene(baseline_work / "colmap", 1, size, size, normalize_world_space=False)
        original = {cam.image_name: cam for cam in old.cameras}
        previous = json.loads(baseline_split.read_text())
        if evaluation_views(original, previous, audit) != (rgb_names, depth_names):
            raise ValueError("Models must have the same held-out evaluation views")
        for name in rgb_names | depth_names:
            current, prior = cameras[name], original[name]
            if not np.allclose(current.K, prior.K) or (
                Path(current.image_path).read_bytes() != Path(prior.image_path).read_bytes()
            ):
                raise ValueError(f"Source view or calibration differs for {name}")
        alignment = trajectory_scale(original, cameras, set(audit["holdout_times"]))
    mx.set_cache_limit(2 * 1024**3)
    models = {}
    for label, path in (("baseline", baseline), ("enhanced", enhanced)):
        with np.load(path) as checkpoint:
            degree = int(checkpoint["active_sh_degree"])
        model = load_sh_checkpoint(path, degree)
        models[label] = model, degree, mx.zeros((1, 1, model.means.shape[1], 2))

    rows = []
    output.mkdir(parents=True, exist_ok=True)
    for name in sorted(rgb_names | depth_names):
        camera = cameras[name]
        rgba = image_rgba(camera, size, size, data / "masks")
        target = mx.array(rgba[None]).astype(mx.float32) / 255.0
        row = {"name": name}
        photos = [rgba[..., :3]]
        measured = None
        if name in depth_names:
            w, h = audit["size"]
            measured = load_depth(audit_dir, camera, (w, h), size)
            valid = measured > 0
            row["depth_pixels"] = int(valid.sum())
            if images:
                thumb = cv2.resize(photos[0], (w, h), interpolation=cv2.INTER_AREA)
                evidence = np.where(valid[..., None], thumb, thumb // 5)
                overlays = [evidence]
        for label, (model, degree, proxy) in models.items():
            view, k = camera_batch_arrays([original[name] if label == "baseline" else camera], [0])
            pred, inverse = render(model, view, k, size, size, proxy, measured is not None, degree)
            scores = {}
            if name in rgb_names:
                mask = target[..., 3:4]
                mse = mx.mean(mx.square(pred - target[..., :3]) * mask) / mx.mean(mask)
                ssim = masked_loss(pred, target, 0.2, 11)["ssim"]
                mx.eval(mse, ssim)
                scores["psnr"] = float(-10 * np.log10(max(mse.item(), 1e-12)))
                scores["ssim"] = ssim.item()
            if images:
                photos.append(image_to_u8(np.asarray(pred[0])))
            if measured is not None:
                scale = alignment["depth_scale"] if alignment and label == "baseline" else 1.0
                stats, near = depth_errors(np.asarray(inverse[0]) / scale, measured)
                scores.update(stats)
                if images:
                    overlay = evidence.copy()
                    overlay[near] = [255, 54, 20]
                    overlays.append(overlay)
            row[label] = scores
        if images:
            titles = [f"Reference   {name}", "Previous model", "New model"]
            row["comparison"] = save_panels(output, "rgb", name, photos, titles)
        if images and measured is not None:
            titles = [f"Stereo coverage   {name}"] + [
                f"{title}   {row[key]['too_near_percent']:.2f}% too near (red)"
                for key, title in (("baseline", "Before"), ("enhanced", "After"))
            ]
            row["overlay"] = save_panels(output, "depth", name, overlays, titles)
        rows.append(row)

    depth_pixels = sum(r.get("depth_pixels", 0) for r in rows)
    held_pixels = len(saved["withheld"]) * int(np.prod(audit["size"]))
    summary = {
        "render_size": size,
        "split": str(split),
        "holdout_times": audit["holdout_times"],
        "withheld_views": len(saved["withheld"]),
        "rgb_views": len(rgb_names),
        "depth_views": len(depth_names),
        "depth_captures": len({capture(name) for name in depth_names}),
        "depth_pixels": depth_pixels,
        "depth_coverage_all_withheld_percent": 100 * depth_pixels / held_pixels,
        "depth_size": audit["size"],
        "checkpoints": {"baseline": str(baseline), "enhanced": str(enhanced)},
        "rgb_rule": "Mean per scored view with the same X4 masks for both models and training SSIM.",
        "depth_rule": (
            "Pooled valid held-out stereo pixels only. Alpha-normalized inverse depth, "
            "per-splat Z floored at 0.25. Red if rendered Z < 0.8 x stereo Z. "
            "Far includes missing depth and rendered Z > 1.2 x stereo Z. "
            "Median relative errors use nonempty rays."
        ),
        **{label: summarize(rows, label) for label in models},
    }
    if alignment:
        summary["baseline_alignment"] = {**alignment, "split": str(baseline_split)}
    tmp = output / "metrics.json.tmp"
    tmp.write_text(json.dumps(dict(**summary, views=rows), indent=2, allow_nan=False) + "\n")
    tmp.replace(output / "metrics.json")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "split", "baseline", "enhanced", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--size", type=int, default=960)
    parser.add_argument("--baseline-work", type=Path, help="Earlier reconstruction of this same clip")
    parser.add_argument("--baseline-split", type=Path, help="Original held-out split for that run")
    parser.add_argument("--no-images", action="store_false", dest="images",
                        help="Only write metrics.json for repeated comparisons")
    args = parser.parse_args()
    if args.size <= 0:
        parser.error("The render size must be positive")
    compare(**vars(args))
