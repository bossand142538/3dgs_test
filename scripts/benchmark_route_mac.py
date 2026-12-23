"""Run the native X4 MLX trainer on a prepared Colab block, then pair quality reports.

    .venv/bin/python scripts/benchmark_route_mac.py run BLOCK --out NEW_DIRECTORY [--geometry-version 2]
    .venv/bin/python scripts/benchmark_route_mac.py audit BLOCK --run DIRECTORY --out AUDIT_JSON
    .venv/bin/python scripts/benchmark_route_mac.py compare MAC_JSON CUDA_JSON --out PAIRS_JSON

BLOCK contains colmap/{images,masks,sparse} and optionally seeds.npz. Use --distant
with a file from colab/route_seed_export.py for the far-field recipe. No
camera solving occurs here. Only the optimization
interval is compared, since the two trainers package and preview their results differently.
"""

import argparse
import hashlib
import json
import math
import os
import sys
from contextlib import nullcontext
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
from statistics import fmean, median
from time import perf_counter
from unittest.mock import patch

import numpy as np
from colab.train_data import capture, load_rgba, load_scene
from x4 import train_x4


def save(path, info):
    with path.open("x") as stream:
        stream.write(json.dumps(info, allow_nan=False, indent=2) + "\n")


def held_times(views):
    # Use absolute sample IDs, including overlap, even when the rig dropped a frame.
    times = {capture(v)[0] for v in views}
    held = sorted(t for t in times if t % 13 == 7)
    if not held or len(held) == len(times):
        raise ValueError("Need both training and held-out capture IDs")
    return held


def matched_batches(sampler, steps, next_batches):
    """Use the CUDA trainer's epoch-indexed permutation while retaining MLX statistics."""
    if sampler.batch_size != 1 or sampler.frame_count <= 0:
        raise ValueError("Expected a single-view nonempty sampler")
    for epoch, start in enumerate(range(0, steps, sampler.frame_count)):
        sampler.position = 0
        sampler.epoch = epoch
        sampler.order = np.random.default_rng(1451 + epoch).permutation(
            sampler.frame_count
        )
        yield from next_batches(sampler, min(steps - start, sampler.frame_count))


def source_info(block, views, sparse, seeds):
    """Carry the physical exposures through the evaluation, including overlap frames."""
    path = block / "preparation.json"
    if not path.is_file():
        return {}
    prep = json.loads(path.read_text())
    ids = {capture(v)[0] for v in views}
    frames, stamps = prep["source_frames"], prep["registered_timestamps"]
    description = block / "block.json"
    projected = prep["sparse_points"]
    if description.is_file():
        record = json.loads(description.read_text())
        if (
            record["source_frames"] != frames
            or record["timestamps"] != stamps
            or record["sparse_points"] != prep["sparse_points"]
            or record["projected_views"] != prep["projected_views"]
        ):
            raise ValueError("The block and preparation manifest disagree")
        # A raw rig track may be outside the mask of every projected pinhole view.
        projected = record["projected_points"]
    if (
        set(map(int, frames)) != ids
        or set(map(int, stamps)) != ids
        or len(views) != prep["projected_views"]
        or projected != sparse
        or prep["stereo_seeds"] != seeds.is_file()
    ):
        raise ValueError("The block differs from its preparation manifest")
    held = held_times(views)
    return {
        "source": prep["source"],
        "source_sha256": prep["source_sha256"],
        "rig_sparse_points": prep["sparse_points"],
        "input_view_size": prep["input_view_size"],
        "sample_fps": prep["sample_fps"],
        "registered_time_range": [min(stamps.values()), max(stamps.values())],
        "held_source_frames": {str(t): frames[str(t)] for t in held},
        "held_seconds": {str(t): stamps[str(t)] for t in held},
    }


def audit_targets(data, views, size, digest, split, cached):
    """Reproduce the CUDA checkpoint's geometry + decoded RGBA signature in view order."""
    geometry = digest.hexdigest()
    held = set(held_times(views))
    withheld = {v.image_name for v in views if capture(v)[0] in held}
    scored = set(split["scored"])
    invalid = set(split["fully_masked_views"])
    train = {v.image_name for v in views} - withheld - invalid
    if (
        withheld != set(split["withheld"])
        or scored - (withheld - invalid)
        or len(scored) != len(split["scored"])
        or len(train) != split["train_views"]
        or set(cached) != train | scored
    ):
        raise ValueError("The cached views differ from the global capture split")
    masks = hashlib.sha256()
    pixels = hashlib.sha256()
    valid_pixels = 0
    for v in views:
        name = v.image_name
        rgba = cached.get(name)
        if rgba is None:
            # CUDA's signature includes the unused part of the holdout and empty masks.
            rgba = load_rgba(data, v, size)
        elif name in scored:
            if not np.array_equal(rgba, load_rgba(data, v, size)):
                raise ValueError(f"MLX and CUDA target loaders disagree on {name}")
            masks.update(np.ascontiguousarray(rgba[..., 3]))
            pixels.update(rgba)
            valid_pixels += int(np.count_nonzero(rgba[..., 3]))
        if (name in invalid) != (not rgba[..., 3].any()):
            raise ValueError(f"Invalid mask classification for {name}")
        digest.update(rgba)
    return {
        "geometry_sha256": geometry,
        "scene_sha256": digest.hexdigest(),
        "scored_masks_sha256": masks.hexdigest(),
        "scored_rgba_sha256": pixels.hexdigest(),
        "scored_valid_pixels": valid_pixels,
        "decoded_bytes": len(cached) * size * size * 4,
        "captures": len({capture(v)[0] for v in views}),
    }


def matched_scene(data, views, size, xyz, rgb):
    from colmap_360_dataset import load_colmap_scene

    scene = load_colmap_scene(
        data, 1, size, size, test_every=13, normalize_world_space=False
    )
    if not np.array_equal(scene.points, xyz[: scene.raw_point_count]):
        raise ValueError("The sparse initialization differs between loaders")
    cameras = []
    for cam, view in zip(scene.cameras, views, strict=True):
        if cam.image_name != view.image_name or view.dimensions(size) != (size, size):
            raise ValueError("Expected matching square X4 registrations")
        np.testing.assert_allclose(cam.K, view.intrinsics, atol=1e-4, rtol=1e-6)
        np.testing.assert_allclose(cam.viewmat, view.matrix, atol=1e-5, rtol=1e-6)
        # Avoid an additional float32 inverse-of-inverse on the MLX side.
        cameras.append(replace(cam, K=view.intrinsics, viewmat=view.matrix))
    return replace(
        scene,
        cameras=cameras,
        points=xyz,
        colors=rgb.astype(np.float32) / 255,
        raw_point_count=len(xyz),
    ), scene.raw_point_count


def run(block, out, size, steps, eval_count, geometry_version=None, distant=None):
    import mlx.core as mx
    import train_360_points_multiview_3dgs_mlx as trainer

    if not mx.metal.is_available():
        raise RuntimeError("Apple Metal GPU required for this benchmark")
    if distant and geometry_version != 2:
        raise ValueError("Use --geometry-version 2 with a distant initialization")
    out.mkdir(parents=True, exist_ok=False)
    data, seeds = block / "colmap", block / "seeds.npz"
    started = perf_counter()
    views, xyz, rgb, digest = load_scene(data, size, seeds if seeds.exists() else None)
    scene, sparse = matched_scene(data, views, size, xyz, rgb)
    background = None
    if distant:
        from benchmark_route_distant import Distant

        background = Distant.load(distant, views, size, xyz, rgb, sparse)
    save(out / "holdout.json", {"holdout_capture_indices": held_times(views)})
    inputs = {"sparse_points": sparse, "stereo_points": len(xyz) - sparse}
    inputs.update(source_info(block, views, sparse, seeds))
    inputs["sampling_order"] = (
        "CUDA frame permutation, seed 1451 + epoch"
        if geometry_version == 2
        else "Native MLX"
    )
    cache, ticks = {}, {}

    class Targets(train_x4.TargetImages):
        def __init__(self, cameras, width, height, directory, mask_dir):
            super().__init__(
                cameras, width, height, directory, mask_dir, cache_bytes=12 * 1024**3
            )
            if self.cache is None:
                raise RuntimeError("Insufficient disk space for the matched RGBA cache")
            cache.update(
                {cam.image_name: self.cache[i] for i, cam in enumerate(cameras)}
            )

        def batches(self, sampler, steps):
            if geometry_version == 2:
                yield from matched_batches(sampler, steps, super().batches)
            else:
                yield from super().batches(sampler, steps)

    def log(message):
        if message.startswith("running initial evaluation"):
            ticks["audit"] = perf_counter()
            split = json.loads((out / "split.json").read_text())
            if split["scored_views"] != eval_count:
                raise ValueError("Not enough eligible test views")
            inputs.update(audit_targets(data, views, size, digest, split, cache))
            if background:
                inputs["distant_check"] = background.validate(
                    views, cache, size, split, inputs["scene_sha256"]
                )
            cache.clear()
            save(out / "inputs.json", inputs)
            print(json.dumps(inputs), flush=True)
            ticks["validated"] = perf_counter()
        elif message.startswith("entering training loop"):
            mx.synchronize()
            ticks["fit"] = perf_counter()
        elif message.startswith("running final evaluation"):
            mx.synchronize()
            ticks["final"] = perf_counter()
        print(f"[{perf_counter() - started:.3f}s] {message}", flush=True)

    argv = [
        "train_x4.py",
        "--data",
        str(data),
        "--out",
        str(out),
        "--size",
        str(size),
        "--steps",
        str(steps),
        "--eval-count",
        str(eval_count),
        "--holdout-from",
        str(out / "holdout.json"),
    ]
    # Studio's local checkpoint path avoids exporting raw reference photos in PNGs.
    context = nullcontext(scene)
    if geometry_version:
        from benchmark_route_geometry import guarded

        context = guarded(
            trainer,
            scene,
            xyz,
            rgb,
            data,
            out,
            size,
            steps,
            inputs,
            geometry_version,
            background,
        )
    with (
        context as prepared_scene,
        patch.dict(os.environ, SPLAT_STUDIO_LIVE_DIR=str(out), SPLAT_STUDIO_PREVIEW=""),
        patch.object(sys, "argv", argv),
        patch.object(trainer, "load_colmap_scene", lambda *a, **kw: prepared_scene),
        patch.object(trainer, "log", log),
        patch.object(train_x4, "TargetImages", Targets),
    ):
        train_x4.main()
    end = perf_counter()
    report = json.loads((out / "quality.json").read_text())
    if background:
        summary = json.loads((out / "training_summary.json").read_text())
        if (
            summary["point_cloud_gaussians"]
            != (inputs["camera_geometry"]["seed_rows_after"] + len(background.xyz))
            or summary["random_gaussians"] != 0
        ):
            raise ValueError("The trainer did not start with every matched seed")
        inputs["distant_check"]["initial_points"] = summary["point_cloud_gaussians"]
        inputs["distant_check"]["mlx_learning_rate_scale"] = summary[
            "resolved_scene_scale"
        ]
    report.update(
        **inputs,
        device=mx.device_info()["device_name"],
        mlx=version("mlx"),
        pillow=version("Pillow"),
        training_seconds=ticks["final"] - ticks["fit"],
        timing_seconds={
            "load_and_cache": ticks["audit"] - started,
            "verify_inputs": ticks["validated"] - ticks["audit"],
            "initial_evaluation": ticks["fit"] - ticks["validated"],
            "final_evaluation_and_checkpoint": end - ticks["final"],
            "total": end - started,
        },
    )
    save(out / "benchmark.json", report)
    print(
        json.dumps(
            {
                k: report[k]
                for k in ("device", "metrics", "training_seconds", "timing_seconds")
            }
        )
    )


def ply_parameters(path, count):
    """Read binary route PLY into the MLX parameter layout without quantization."""
    from colab.large_train_merge import ply_schema, read_vertices

    entries = read_vertices(path)
    degree = ply_schema(entries)
    if len(entries) != count or not 0 <= degree <= 3:
        raise ValueError("PLY count or degree differs from the expected model")
    # ply_schema checks the exact field names, order and dtype.
    values = entries.view("<f4").reshape(count, -1)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite PLY parameters")
    bands = (degree + 1) ** 2 - 1
    sh = values[:, 9 : 9 + 3 * bands].reshape(count, 3, bands)
    params = (
        values[:, :3],
        values[:, -4:],
        values[:, -7:-4],
        values[:, 6:9],
        sh.swapaxes(1, 2),
        values[:, -8],
    )
    return degree, params


def audit(block, directory, ply=None, examples=(), *, viewer_frustum=False):
    """Independently reload the checkpoint and check for views obscured by nearby splats."""
    import mlx.core as mx
    import train_360_points_multiview_3dgs_mlx as trainer

    report = json.loads((directory / "benchmark.json").read_text())
    size = report["size"]
    data = block / "colmap"
    seeds = block / "seeds.npz"
    views, _, _, digest = load_scene(data, size, seeds if seeds.is_file() else None)
    if digest.hexdigest() != report["geometry_sha256"]:
        raise ValueError("The camera or seed files changed since training")
    expected_mask = report["scored_masks_sha256"]
    expected_rgba = report.get("scored_rgba_sha256")
    masks, pixels = hashlib.sha256(), hashlib.sha256()
    cameras = {view.image_name: view for view in views}
    if ply:
        cuda = json.loads((ply.parent / "quality.json").read_text())
        compare(report, cuda)
        degree, params = ply_parameters(ply, cuda["gaussian_count"])
        model = trainer.ScannerPointsSHModel.from_arrays(
            *(mx.array(np.ascontiguousarray(a)[None]) for a in params)
        )
        report = cuda
    else:
        checkpoint = directory / "trained_model_params.npz"
        with np.load(checkpoint) as z:
            degree = int(z["active_sh_degree"])
        model = trainer.load_sh_checkpoint(checkpoint, degree)
    if set(examples) - {r["name"] for r in report["evaluations"]}:
        raise ValueError("A requested rendering is outside this evaluation split")
    # Use the same test intrinsics, SH, background and rasterization. This isolates
    # the centre culling of large_view.js + Spark, not the full browser renderer.
    clipping = (
        {"near_plane": 0.005, "far_plane": 100000.0, "clip_xy": 1.4}
        if viewer_frustum
        else {"near_plane": 0.001 if ply or report.get("geometry_version") else 0.01}
    )
    model_name = "cuda-ply" if ply else "mlx"
    suffix = "frustum" if viewer_frustum else "replay"
    source = "cuda" if ply else "mlx"
    proxy = mx.zeros((1, 1, model.means.shape[1], 2), dtype=mx.float32)
    records = []
    for row in sorted(report["evaluations"], key=lambda r: r["name"]):
        cam = cameras[row["name"]]
        image = load_rgba(data, cam, size)
        masks.update(np.ascontiguousarray(image[..., 3]))
        pixels.update(image)
        rgba = mx.array(image[None]).astype(mx.float32) / 255
        view = mx.array(cam.matrix[None, None])
        k = mx.array(cam.intrinsics[None, None])
        result = train_x4.render_full(
            model,
            proxy,
            view,
            k,
            size,
            size,
            16,
            degree,
            **clipping,
        )
        pred = result["render_colors"]
        target, mask = rgba[..., :3], rgba[..., 3:4]

        def variance(rgb, mask=mask):
            mean = mx.sum(rgb * mask, axis=(1, 2), keepdims=True) / mx.sum(mask)
            return mx.mean(mx.square(rgb - mean) * mask) / mx.mean(mask)

        ref, render = variance(target), variance(mx.clip(pred, 0, 1))
        mse = mx.mean(mx.square(pred - target) * mask) / mx.mean(mask)
        ssim = train_x4.masked_loss(pred, rgba, 0.2, 11)["ssim"]
        mx.eval(ref, render, mse, ssim)
        psnr = -10 * math.log10(max(mse.item(), 1e-12))
        if (
            not ply
            and not viewer_frustum
            and (
                abs(psnr - row["final_psnr"]) > 0.01
                or abs(ssim.item() - row["final_ssim"]) > 0.0005
            )
        ):
            raise ValueError(f"Reloaded checkpoint disagrees on {cam.image_name}")
        if cam.image_name in examples:
            from PIL import Image

            target_dir = directory / f"{model_name}-{suffix}"
            target_dir.mkdir(exist_ok=True)
            image = np.rint(np.clip(np.asarray(pred[0]), 0, 1) * 255).astype(np.uint8)
            name = cam.image_name.replace("/", "-")
            with (target_dir / (Path(name).stem + ".png")).open("xb") as f:
                Image.fromarray(image).save(f, format="PNG")
        if ply or viewer_frustum:
            row = {
                **row,
                f"{source}_psnr": row["final_psnr"],
                f"{source}_ssim": row["final_ssim"],
                "final_psnr": psnr,
                "final_ssim": ssim.item(),
                f"{source}_contrast": row.get("render_rms_contrast"),
            }
        records.append(
            {
                **row,
                "render_rms_contrast": math.sqrt(render.item()),
                "reference_rms_contrast": math.sqrt(ref.item()),
                "constant_color_psnr": -10 * math.log10(max(ref.item(), 1e-12)),
            }
        )
    if masks.hexdigest() != expected_mask or (
        expected_rgba and pixels.hexdigest() != expected_rgba
    ):
        raise ValueError("The scored images or masks changed since training")
    with patch.object(sys, "path", [str(Path(__file__).parent / "colab"), *sys.path]):
        from colab.route_rescore import score_summary
    replay = {}
    if ply:
        with ply.open("rb") as f:
            replay["ply_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    if ply or viewer_frustum:
        replay["model"] = model_name
        replay["renderer"] = "Native MLX, background RGB 0.025, SH clamped to [0,1]"
        replay["clipping"] = clipping
        replay["viewer_frustum_only"] = viewer_frustum
        for metric in ("psnr", "ssim"):
            changes = [
                abs(row[f"final_{metric}"] - row[f"{source}_{metric}"])
                for row in records
            ]
            replay[f"mean_abs_delta_{metric}"] = fmean(changes)
            replay[f"max_abs_delta_{metric}"] = max(changes)
    return {
        **replay,
        "scene_sha256": report["scene_sha256"],
        "scored_masks_sha256": masks.hexdigest(),
        "scored_rgba_sha256": pixels.hexdigest(),
        **score_summary(records),
        "evaluations": records,
    }


def pooled_metrics(rows, size):
    """Accumulate squared error before taking a log to retain difficult views."""
    counts = [round(row["valid_pixel_fraction"] * size**2) for row in rows]
    if min(counts) <= 0:
        raise ValueError("Expected a nonempty scored mask for every view")
    total = sum(counts)
    mse = (
        math.fsum(
            n * 10 ** (-r["final_psnr"] / 10) for n, r in zip(counts, rows, strict=True)
        )
        / total
    )
    ssim = (
        math.fsum(n * r["final_ssim"] for n, r in zip(counts, rows, strict=True))
        / total
    )
    return {
        "valid_pixels": total,
        "pooled_psnr_db": -10 * math.log10(mse),
        "pixel_weighted_ssim": ssim,
    }


def compare(mac, cuda):
    """Pair by calibration image, fail closed on a different mask, split or fit budget."""
    for key in (
        "size",
        "height",
        "steps",
        "train_views",
        "total_registered_views",
        "total_withheld_views",
        "holdout_capture_indices",
        "fully_masked_views",
        "scored_views",
        "scene_sha256",
    ):
        if mac[key] != cuda[key]:
            raise ValueError(f"Unmatched {key}: {mac[key]} vs {cuda[key]}")
    if cuda["width"] != mac["size"] or mac["height"] != mac["size"]:
        raise ValueError("Expected a common square render size")
    if mac.get("geometry_version") != cuda.get("geometry_version"):
        raise ValueError("The camera geometry policies differ")
    if mac.get("geometry_version"):
        a, b = mac["camera_geometry"], cuda["camera_geometry"]
        if a.get("distant") != b.get("distant"):
            raise ValueError("Different distant initialization")
        if a.get("distant"):
            check = mac.get("distant_check", {})
            if (
                check.get("cuda_seeds") != b["distant"]["seeds"]
                or not check.get("position_color_agreement", 0) >= 0.99
                or not math.isclose(
                    check["scene_scale"], cuda["scene_scale"], rel_tol=1e-5
                )
                or not math.isclose(
                    a["near_growth_range"], b["near_growth_range"], rel_tol=1e-5
                )
            ):
                raise ValueError(
                    "Distant seeds or measured growth range were not verified"
                )
        for key in ("physical_camera_centers", "seed_rows_after"):
            if a[key] != b[key]:
                raise ValueError(f"Unmatched geometry {key}")
        for key in (
            "stage_size",
            "training_views",
            "views_with_depth",
            "selected_observations",
        ):
            if a["depth_supervision"][key] != b["depth_supervision"][key]:
                raise ValueError(f"Unmatched depth guide {key}")
        if not math.isclose(a["near_plane"], b["near_plane"], rel_tol=1e-5):
            raise ValueError("Different training clip planes")
        for key in ("training_near_plane", "evaluation_near_plane"):
            if key in a and key in b and not math.isclose(a[key], b[key], rel_tol=1e-5):
                raise ValueError(f"Different {key}")
    if not isinstance(mac["scene_sha256"], str) or len(mac["scene_sha256"]) != 64:
        raise ValueError("Missing full scene_sha256 signature")
    scores = []
    for run in (mac, cuda):
        if not math.isfinite(run["training_seconds"]) or run["training_seconds"] <= 0:
            raise ValueError("Invalid optimization timing")
        rows = {r["name"]: r for r in run["evaluations"]}
        if (
            len(rows) != run["scored_views"]
            or len(rows) != len(run["evaluations"])
            or not rows
        ):
            raise ValueError("Missing or duplicate scored views")
        for key in ("final_psnr", "final_ssim"):
            mean = fmean(row[key] for row in rows.values())
            if not math.isfinite(mean) or not math.isclose(
                mean, run["metrics"][key], abs_tol=1e-6
            ):
                raise ValueError(f"Inconsistent aggregate {key}")
        scores.append(rows)
    left, right = scores
    if left.keys() != right.keys():
        raise ValueError("Different evaluation names")
    pairs = []
    for name in sorted(left):
        a, b = left[name], right[name]
        if (
            a["capture"] != b["capture"]
            or a["capture"] not in mac["holdout_capture_indices"]
        ):
            raise ValueError(f"Unmatched capture for {name}")
        if (
            not 0 < a["valid_pixel_fraction"] <= 1
            or a["valid_pixel_fraction"] != b["valid_pixel_fraction"]
        ):
            raise ValueError(f"Unmatched valid area for {name}")
        pairs.append(
            {
                "name": name,
                "capture": a["capture"],
                "valid_pixel_fraction": a["valid_pixel_fraction"],
                "psnr_delta_db": b["final_psnr"] - a["final_psnr"],
                "ssim_delta": b["final_ssim"] - a["final_ssim"],
            }
        )
    pooled = {
        device: pooled_metrics(run["evaluations"], mac["size"])
        for device, run in (("mlx", mac), ("cuda", cuda))
    }
    if (
        "scored_valid_pixels" in mac
        and pooled["mlx"]["valid_pixels"] != mac["scored_valid_pixels"]
    ):
        raise ValueError("Pooled valid area differs from decoded mask count")
    times = sorted({p["capture"] for p in pairs})
    summary = {}
    for k in ("psnr_delta_db", "ssim_delta"):
        values = [p[k] for p in pairs]
        summary[k] = {
            "mean": fmean(values),
            "median": median(values),
            "positive_views": sum(v > 0 for v in values),
            "equal_capture_weight_mean": fmean(
                fmean(p[k] for p in pairs if p["capture"] == t) for t in times
            ),
        }
    return {
        "scene_sha256": mac["scene_sha256"],
        **({"distant_check": mac["distant_check"]} if mac.get("distant_check") else {}),
        "size": mac["size"],
        "steps": mac["steps"],
        "matched_views": len(pairs),
        "valid_pixel_metrics": pooled,
        "matched_capture_ids": times,
        "geometry_version": mac.get("geometry_version"),
        "train_views": mac["train_views"],
        "optimization_seconds": {
            "mlx": mac["training_seconds"],
            "cuda": cuda["training_seconds"],
        },
        "quality": {
            device: {k: run["metrics"][k] for k in ("final_psnr", "final_ssim")}
            for device, run in (("mlx", mac), ("cuda", cuda))
        },
        "optimization_speedup": mac["training_seconds"] / cuda["training_seconds"],
        "cuda_minus_mlx": summary,
        "pairs": pairs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    bench = sub.add_parser("run")
    bench.add_argument("block", type=Path)
    bench.add_argument("--size", type=int, default=960)
    bench.add_argument("--steps", type=int, default=8000)
    bench.add_argument("--eval-count", type=int, default=80)
    bench.add_argument(
        "--distant",
        type=Path,
        help="CUDA seed file made by colab/route_seed_export.py for geometry version 2",
    )
    guard = bench.add_mutually_exclusive_group()
    guard.add_argument(
        "--guarded",
        dest="geometry_version",
        action="store_const",
        const=1,
        help="Replay the first guarded benchmark with a calibrated training clip plane",
    )
    guard.add_argument(
        "--geometry-version",
        choices=(1, 2),
        type=int,
        help="Match geometry_version in CUDA quality.json. Omit for unguarded fitting",
    )
    check = sub.add_parser("audit")
    check.add_argument("block", type=Path)
    check.add_argument("--run", required=True, type=Path)
    check.add_argument(
        "--ply",
        type=Path,
        help="Replay CUDA PLY next to quality.json on matched Mac views",
    )
    check.add_argument(
        "--render",
        action="append",
        default=[],
        help="Save one rendered test camera by name",
    )
    check.add_argument(
        "--viewer-frustum",
        action="store_true",
        help="Diagnostic only. Reapply the route viewer's near, far and XY centre culling on Metal",
    )
    pair = sub.add_parser("compare")
    pair.add_argument("mac", type=Path)
    pair.add_argument("cuda", type=Path)
    for command in (bench, pair, check):
        command.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "run":
        run(
            args.block.resolve(),
            args.out.resolve(),
            args.size,
            args.steps,
            args.eval_count,
            args.geometry_version,
            args.distant,
        )
    elif args.command == "audit":
        result = audit(
            args.block.resolve(),
            args.run.resolve(),
            args.ply,
            args.render,
            viewer_frustum=args.viewer_frustum,
        )
        save(args.out, result)
        print(json.dumps({k: v for k, v in result.items() if k != "evaluations"}))
    else:
        result = compare(
            json.loads(args.mac.read_text()), json.loads(args.cuda.read_text())
        )
        save(args.out, result)
        print(json.dumps({k: v for k, v in result.items() if k != "pairs"}))


if __name__ == "__main__":
    main()
