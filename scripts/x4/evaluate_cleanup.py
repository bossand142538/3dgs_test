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
from x4.train_x4 import image_rgba, masked_loss, with_observations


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


def edge_agreement(reference, prediction, valid):
    """Contrast aligned with real edges. Unrelated sharpening noise gains no credit."""

    from pixel_fidelity import gradient

    target = gradient(reference)
    actual = gradient(prediction)
    norm = np.sum(target**2, axis=-1)
    mask = cv2.erode(valid.astype(np.uint8), np.ones((5, 5), "uint8"))
    strong = (norm > 0.035**2) & (mask > 0)
    if np.count_nonzero(strong) < 64:
        return None
    dot = np.sum(target[strong] * actual[strong], axis=-1)
    return float(np.mean(np.clip(dot / norm[strong], 0, 1)))


def depth_regions(measured, valid):
    """Separate nearby texture from the background in each scored view."""
    observed = measured > 0
    if observed.sum() < 256:
        return None
    close, middle = np.percentile(measured[observed], (20, 60))
    if close >= middle:
        return None
    labels = observed.astype(np.uint8)
    labels += measured > close
    labels += measured > middle
    h, w = valid.shape
    return cv2.resize(labels, (w, h), interpolation=cv2.INTER_NEAREST_EXACT) * valid


def regional_error(labels, truth, rendered):
    mse = np.mean(np.square(rendered - truth), axis=2)
    bins = labels.ravel()
    sizes = np.bincount(bins, minlength=4)
    errors = np.bincount(bins, weights=mse.ravel(), minlength=4)
    return {
        label: dict(pixels=int(sizes[i]), squared_error=float(errors[i]))
        for i, label in enumerate(("near", "middle", "far"), 1)
        if sizes[i] > 0
    }


def region_summary(colors):
    result = {}
    for label in ("near", "middle", "far"):
        bins = [c.get("regions", {}).get(label) for c in colors]
        samples = [row for row in bins if row]
        pixels = sum(row["pixels"] for row in samples)
        if pixels:
            error = sum(row["squared_error"] for row in samples)
            result[label] = dict(
                pixels=pixels,
                views=len(samples),
                psnr=float(-10 * np.log10(max(error / pixels, 1e-12))),
            )
    return result


def summarize(rows, label):
    colors = [row[label] for row in rows if "psnr" in row[label]]
    depth = [row[label] for row in rows if "depth_pixels" in row]
    metrics = {key: float(np.mean([r[key] for r in colors])) for key in ("psnr", "ssim")}
    edges = [
        r["aligned_edge_fraction"] for r in colors if r.get("aligned_edge_fraction") is not None
    ]
    if edges:
        metrics["aligned_edge_fraction"] = float(np.mean(edges))
    if regions := region_summary(colors):
        metrics["region_psnr"] = regions
    if depth:
        if "early_alpha_pixels" in depth[0]:
            from x4.foreground_audit import summarize_weight
            metrics.update(summarize_weight(depth))
        total = sum(row.get("depth_pixels", 0) for row in rows)
        for key in ("too_near", "too_far_or_missing", "missing"):
            count = sum(r[key + "_pixels"] for r in depth)
            metrics[key + "_pixels"] = count
            metrics[key + "_percent"] = 100 * count / total
        errors = [
            r["median_relative_error"] for r in depth if r["median_relative_error"] is not None
        ]
        metrics["mean_view_median_relative_error"] = float(np.mean(errors)) if errors else None
    return metrics


def partition_results(rows, times, *, test_only=False):
    """Reserve complete capture times for reporting, separate from variant selection."""
    partitions = {}
    selection = [] if test_only else sorted(times)[1::2]
    test = sorted(times) if test_only else sorted(times)[::2]
    for key, selected in [("selection", selection), ("test", test)]:
        keep = set(selected)
        views = [r for r in rows if capture(r["name"]) in keep]
        depth = [r for r in views if "depth_pixels" in r]
        rgb = [r for r in views if "psnr" in r["baseline"]]
        partitions[key] = dict(
            times=selected,
            depth_views=len(depth),
            depth_captures=len({capture(r["name"]) for r in depth}),
            rgb_views=len(rgb),
            **{label: summarize(views, label) if rgb else {} for label in ("baseline", "enhanced")},
        )
    return partitions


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


def trajectory_alignment(previous, current, held):
    """Find the similarity from old to current coordinates using only training poses."""
    names = sorted(
        name
        for name in previous.keys() & current.keys()
        if (name.startswith("a_mid/") or "/" not in name) and capture(name) not in held
    )
    if len(names) < 3:
        raise ValueError("Need at least three shared training positions to compare runs")

    def centers(cameras):
        poses = np.array([cameras[name].viewmat for name in names], dtype=np.float64)
        return -np.einsum("nji,nj->ni", poses[:, :3, :3], poses[:, :3, 3])

    before, after = centers(previous), centers(current)
    origin, target = before.mean(0), after.mean(0)
    before, after = before - origin, after - target
    if min(np.linalg.norm(before), np.linalg.norm(after)) < 1e-6:
        raise ValueError("Cannot estimate relative scale from stationary cameras")
    left, _, right = np.linalg.svd(before.T @ after)
    if np.linalg.det(left @ right) < 0:
        left[:, -1] *= -1
    rotated = before @ left @ right
    scale = float((rotated * after).sum() / (before**2).sum())
    relative_error = float(np.linalg.norm(rotated * scale - after) / np.linalg.norm(after))
    if not np.isfinite(relative_error) or relative_error > 0.03 or scale <= 0:
        raise ValueError("Camera trajectories do not align closely enough to compare depth")
    measurements = {
        "training_positions": len(names),
        "depth_scale": scale,
        "relative_error": relative_error,
    }
    return measurements, origin, target, left @ right


def trajectory_scale(previous, current, held):
    return trajectory_alignment(previous, current, held)[0]


def compare(
    work,
    split,
    baseline,
    enhanced,
    output,
    size=960,
    images=True,
    *,
    baseline_work=None,
    baseline_split=None,
    height=None,
    same_sensor=False,
    observations=None,
    labels=None,
    opacity_audit=False,
    rgb_only=False,
    review_pixels=None,
    common_test=False,
):
    import mlx.core as mx
    from refine_room import camera_batch_arrays, image_to_u8, load_colmap_scene, render
    from train_360_points_multiview_3dgs_mlx import load_sh_checkpoint

    data = work / "colmap"
    audit_dir = work / "stereo-audit"
    sources = (data, work / "stereo", audit_dir, split.parent, baseline.parent, enhanced.parent)
    if output.resolve() in {source.resolve() for source in sources}:
        raise ValueError("Choose a comparison directory separate from the inputs")
    if common_test and (not rgb_only or labels):
        raise ValueError("Only sensor RGB comparisons can use shared reporting views")
    if rgb_only and (not same_sensor or opacity_audit):
        raise ValueError("An RGB-only comparison needs the same sensor and no depth audit")
    if review_pixels is not None and not rgb_only:
        raise ValueError("Source pixel review requires an RGB-only comparison")
    if same_sensor and (not baseline_work or images or output.exists()):
        raise ValueError("Sensor comparison needs another job, --no-images and a fresh output")
    audit = json.loads((audit_dir / "metrics.json").read_text())
    saved = json.loads(split.read_text())
    height = height or size
    scene = load_colmap_scene(data, 1, size, height, normalize_world_space=False)
    cameras = {cam.image_name: cam for cam in scene.cameras}
    rgb_names, depth_names = evaluation_views(cameras, saved, audit)
    scored = rgb_names
    if labels or rgb_only:
        rgb_names = set(saved["withheld"]) - set(saved["fully_masked_views"])
    if (baseline_work is None) != (baseline_split is None):
        raise ValueError("Comparing runs requires both baseline-work and baseline-split")
    original = cameras
    alignment = None
    sensor = None
    if baseline_work is not None:
        old = load_colmap_scene(
            baseline_work / "colmap", 1, size, height, normalize_world_space=False
        )
        original = {cam.image_name: cam for cam in old.cameras}
        previous = json.loads(baseline_split.read_text())
        if common_test:
            from common_test_views import common_test_views

            old_audit = json.loads((baseline_work / "stereo-audit/metrics.json").read_text())
            evaluation_views(original, previous, old_audit)
            rgb_names, shared = common_test_views(
                previous,
                saved,
                json.loads((baseline_work / "sampling.json").read_text()),
                json.loads((work / "sampling.json").read_text()),
            )
            depth_names = set()
        else:
            if evaluation_views(original, previous, audit) != (scored, depth_names):
                raise ValueError("Models must have the same held-out evaluation views")
            if (labels or rgb_only) and (
                set(previous["withheld"]) - set(previous["fully_masked_views"]) != rgb_names
            ):
                raise ValueError("Different sets of usable physical captures in the benchmark")
        if same_sensor:
            from sensor_comparison import RigComparison, SensorComparison

            for root in (work, baseline_work):
                if output.resolve().is_relative_to(root.resolve().parent):
                    raise ValueError("Store the comparison outside both jobs")
            first = min(rgb_names)
            comparison = RigComparison if "/" in first else SensorComparison
            sensor = comparison(
                (baseline_work, original[first].K),
                (work, cameras[first].K),
                (size, height),
                audit["size"],
                observations=observations,
            )
        for name in rgb_names | depth_names:
            current, prior = cameras[name], original[name]
            if sensor is not None:
                if not np.allclose(current.K, cameras[first].K) or not np.allclose(
                    prior.K, original[first].K
                ):
                    raise ValueError("Virtual camera intrinsics must be fixed within each job")
            elif not np.allclose(current.K, prior.K) or (
                Path(current.image_path).read_bytes() != Path(prior.image_path).read_bytes()
            ):
                raise ValueError(f"Source view or calibration differs for {name}")
        if rgb_only:
            # Registration repairs can change the path by more than a similarity.
            # Compare physical exposures, never depths in incompatible coordinates.
            depth_names = set()
            if review_pixels is not None:
                review_pixels.camera_paths(original,cameras)
        else:
            alignment = trajectory_scale(original, cameras, set(audit["holdout_times"]))
    if observations:
        refs = [cameras[name] for name in rgb_names | depth_names]
        for view in with_observations(refs, observations, (size, height)):
            cameras[view.image_name] = view
    if labels:
        from region_quality import regions_for, score_regions, summarize_regions

        load_regions = regions_for(labels, data, saved, rgb_names, (size, height), sensor)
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
        if sensor is None:
            rgba = image_rgba(camera, size, height, data / "masks")
        else:
            rgba, shared_depth = sensor.target(name)
        target = mx.array(rgba[None]).astype(mx.float32) / 255.0
        row = {"name": name}
        photos = [rgba[..., :3]]
        measured = None
        regions = None
        semantic = load_regions(name) if labels and name in rgb_names else None
        if name in depth_names:
            w, h = audit["size"]
            measured = load_depth(audit_dir, camera, (w, h), (size, height))
            if sensor is not None:
                measured = np.where(shared_depth, measured, 0)
                if not np.any(measured):
                    raise ValueError(f"No shared stereo references for {name}")
            valid = measured > 0
            row["depth_pixels"] = int(valid.sum())
            if name in rgb_names and sensor is None:
                regions = depth_regions(measured, rgba[:, :, 3] > 0)
            if images:
                thumb = cv2.resize(photos[0], (w, h), interpolation=cv2.INTER_AREA)
                evidence = np.where(valid[..., None], thumb, thumb // 5)
                overlays = [evidence]
        for label, (model, degree, proxy) in models.items():
            view, k = camera_batch_arrays([original[name] if label == "baseline" else camera], [0])
            pred, inverse = render(
                model, view, k, size, height, proxy, measured is not None, degree
            )
            scores = {}
            if name in rgb_names:
                if sensor is not None:
                    pred = mx.array(sensor.project(label, pred[0])[None])
                mask = target[..., 3:4]
                mse = mx.mean(mx.square(pred - target[..., :3]) * mask) / mx.mean(mask)
                # The two remaps have different pixels outside the shared sensor.
                # Give boundary windows identical excluded context in both runs.
                context = mx.where(mask > 0.5, pred, 0.5) if sensor is not None else pred
                ssim = masked_loss(context, target, 0.2, 11)["ssim"]
                mx.eval(mse, ssim)
                scores["psnr"] = float(-10 * np.log10(max(mse.item(), 1e-12)))
                scores["ssim"] = ssim.item()
                ref = rgba[:, :, :3].astype(np.float32) / 255
                estimate = np.asarray(pred[0])
                scores["aligned_edge_fraction"] = edge_agreement(ref, estimate, rgba[:, :, 3] > 0)
                if regions is not None:
                    scores["regions"] = regional_error(regions, ref, estimate)
                if semantic is not None:
                    scores["semantic"] = score_regions(ref, estimate, rgba[:, :, 3] > 0, semantic)
            if images or review_pixels is not None:
                photos.append(image_to_u8(np.asarray(pred[0])))
            if measured is not None:
                scale = alignment["depth_scale"] if alignment and label == "baseline" else 1.0
                depth = np.asarray(inverse[0])
                if sensor is not None:
                    depth = sensor.project(label, depth, depth=True)
                stats, near = depth_errors(depth / scale, measured)
                scores.update(stats)
                if opacity_audit:
                    from x4.foreground_audit import foreground_weight

                    uv = sensor.depth[label] if sensor is not None else None
                    cutoffs = measured
                    if sensor is not None and label == "baseline" and sensor.z_ratio is not None:
                        cutoffs = measured * sensor.z_ratio
                    scores.update(foreground_weight(
                        model,proxy,view,k,(size,height),cutoffs,scale,uv
                    ))
                if images:
                    overlay = evidence.copy()
                    overlay[near] = [255, 54, 20]
                    overlays.append(overlay)
            row[label] = scores
        if review_pixels is not None:
            review_pixels(row, photos, rgba[..., 3] > 0)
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
        "render_height": height,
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
        "rgb_rule": "Mean per scored view with the same camera masks for both models and training SSIM.",
        "region_rule": (
            "Pooled RGB squared error where stereo and RGB masks overlap, grouped at the "
            "20th and 60th valid depth percentiles within each view. Reporting only."
        ),
        "depth_rule": (
            "Pooled valid held-out stereo pixels only. Alpha-normalized inverse depth, "
            "per-splat Z floored at 0.25. Red if rendered Z < 0.8 x stereo Z. "
            "Far includes missing depth and rendered Z > 1.2 x stereo Z. "
            "Median relative errors use nonempty rays."
        ),
        **{label: summarize(rows, label) for label in models},
    }
    if common_test:
        summary["commonTest"] = shared
        summary.update(partition_results(rows, shared["times"], test_only=True))
    else:
        summary.update(partition_results(rows, audit["holdout_times"]))
    if alignment:
        summary["baseline_alignment"] = {**alignment, "split": str(baseline_split)}
    if sensor is not None:
        summary["rgb_rule"] = (
            "Same recorded exposures and intersection of both masks. Unobserved pixels "
            "use identical neutral context for SSIM. Depth compared along the new stereo rays."
        )
        summary.pop("region_rule")
    if rgb_only:
        for key in ("depth_rule","depth_coverage_all_withheld_percent","depth_size","depth_pixels"):
            summary.pop(key)
        summary["comparison"]="rgb-only"
        summary["rgb_rule"]=(
            "All usable held-out exposures on the common sensor grid and intersection of both masks. "
            "Each reconstruction uses its own estimated pose for that exposure. No depth comparison."
        )
    if common_test:
        summary["comparison"] = "common-test"
        summary["rgb_rule"] = (
            "All jointly usable views reserved for reporting in both verified jobs. "
            "Same sensor exposures and intersection of both masks, no depth comparison."
        )
    if opacity_audit:
        summary["early_alpha_rule"]=(
            "Pooled visible opacity at Z < 80% of measured stereo Z, as a percentage "
            "of valid pixels. Thresholds bracket each cutoff to within 2.5% at stereo "
            "resolution. Transparency is weighted by actual transmittance."
        )
    if observations:
        summary["observations"] = str(observations)
        summary["rgb_rule"] = (
            "Directly decoded exposures on the current rectified grid. "
            + (summary["rgb_rule"] if sensor is not None else "")
        ).strip()
    if labels:
        summary["semantic_rule"] = (
            "All usable held-out views. Pooled masked pixels by predicted ADE20K class. "
            "False edges are strong gradients on low-gradient reference pixels. Reporting only."
        )
        for section in [summary, summary["selection"], summary["test"]]:
            selected = set(section.get("times", audit["holdout_times"]))
            subset = [r for r in rows if capture(r["name"]) in selected]
            section["semantic"] = {key: summarize_regions(subset, key) for key in models}
    tmp = output / "metrics.json.tmp"
    tmp.write_text(json.dumps(dict(**summary, views=rows), indent=2, allow_nan=False) + "\n")
    tmp.replace(output / "metrics.json")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "split", "baseline", "enhanced", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--size", type=int, default=960)
    parser.add_argument("--height", type=int)
    parser.add_argument(
        "--baseline-work", type=Path, help="Earlier reconstruction of this same clip"
    )
    parser.add_argument("--baseline-split", type=Path, help="Original held-out split for that run")
    parser.add_argument(
        "--same-sensor",
        action="store_true",
        help="Compare recalibrated perspective runs in common sensor coordinates (metrics only)",
    )
    parser.add_argument(
        "--no-images",
        action="store_false",
        dest="images",
        help="Only write metrics.json for repeated comparisons",
    )
    parser.add_argument("--opacity-audit", action="store_true")
    parser.add_argument("--observations", type=Path, help="Use the re-decoded photometric grid")
    parser.add_argument("--labels", type=Path, help="Measure all held-out semantic regions for reporting")
    args = parser.parse_args()
    if args.size <= 0:
        parser.error("The render size must be positive")
    compare(**vars(args))
