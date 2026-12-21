"""Train and score a separate 008 CUDA candidate in the exact local camera coordinate system."""

import argparse
import hashlib
import json
import math
import os
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

from compare_local_008 import SOURCE, SOURCE_SHA, file_hash
from large_job import copy_checked, publish_tree, put_json, read_json

HERE = Path(__file__).resolve().parent
HOLDOUT = [7, 20, 33, 46, 59, 72, 85, 98]
ARCHIVE = "local-008-native-transfer.zip"
ARCHIVE_SHA = "357cd762563538324f4e5cefc07a1e16663b2e2d312c0d93cd3b26725792e5f1"
ARCHIVE_BYTES = 634374167
MANIFEST_SHA = "4e2083ab5c0d8769f0998096b33fa04344a51b0fee0fbc5fb0126672d30ca4b3"


def manifest_hash(manifest):
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(canonical).hexdigest()


def pack(args):
    local = args.work.resolve()
    source = local.parent / "source" / SOURCE
    detail = local / "detail"
    previous = read_json(detail / "quality.json")
    split = read_json(detail / "split.json")
    if file_hash(source) != SOURCE_SHA or split["holdout_capture_indices"] != HOLDOUT:
        raise ValueError("Unexpected source or local photometric holdout")
    if (
        len(split["withheld"]) != 80
        or split["train_views"] != 960
        or len(split["scored"]) != 24
    ):
        raise ValueError("Expected the 1,040-view original MLX dataset")
    files = {
        p.relative_to(local).as_posix(): p
        for subtree in ["colmap/images", "colmap/masks", "colmap/sparse"]
        for p in (local / subtree).rglob("*")
        if p.is_file() and p.suffix in (".jpg", ".png", ".bin")
    }
    files["stereo/seeds.npz"] = local / "stereo/seeds.npz"
    files["local-model.npz"] = detail / "trained_model_params.npz"
    files["local-quality.json"] = detail / "quality.json"
    files["local-split.json"] = detail / "split.json"
    if (
        sum(k.startswith("colmap/images/") for k in files) != 1040
        or sum(k.startswith("colmap/masks/") for k in files) != 1040
    ):
        raise ValueError("Expected 1,040 projected photos and masks")
    summary = read_json(detail / "training_summary.json")
    if summary["normalize_world_space"] or previous["gaussian_count"] != 721788:
        raise ValueError("Checkpoint must use the original local COLMAP coordinates")
    manifest = {
        "version": 1,
        "source": SOURCE,
        "source_sha256": SOURCE_SHA,
        "local_checkpoint_sha256": file_hash(files["local-model.npz"]),
        "splats": previous["gaussian_count"],
        "native_size": 1152,
        "eval_size": 960,
        "sample_fps": 3,
        "scene_scale": summary["scene_scale"],
        "holdout": HOLDOUT,
        "files": {},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".partial.zip")
    with zipfile.ZipFile(tmp, "w", allowZip64=True, compresslevel=4) as z:
        for name, path in sorted(files.items()):
            data = path.read_bytes()
            manifest["files"][name] = {
                "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
            }
            z.writestr(
                name,
                data,
                compress_type=zipfile.ZIP_STORED
                if path.suffix in (".jpg", ".npz")
                else zipfile.ZIP_DEFLATED,
            )
        z.writestr(
            "manifest.json",
            json.dumps(manifest, separators=(",", ":")),
            compress_type=zipfile.ZIP_DEFLATED,
        )
    with zipfile.ZipFile(tmp) as z:
        if z.testzip():
            raise ValueError("Transfer archive CRC mismatch")
    tmp.replace(args.out)
    print(
        f"{args.out} ({args.out.stat().st_size:,} bytes) SHA-256 {file_hash(args.out)}",
        flush=True,
    )


def transfer_archive(prior, scratch):
    original = prior / ARCHIVE
    if original.is_file():
        if (
            original.stat().st_size == ARCHIVE_BYTES
            and file_hash(original) == ARCHIVE_SHA
        ):
            return original
        # A freshly re-packed archive can carry different ZIP-entry timestamps.
        try:
            with zipfile.ZipFile(original) as archive:
                if (
                    manifest_hash(json.loads(archive.read("manifest.json")))
                    == MANIFEST_SHA
                ):
                    return original
        except (OSError, ValueError, KeyError, zipfile.BadZipFile):
            pass
    cache = scratch / ARCHIVE
    if cache.is_file() and file_hash(cache) == ARCHIVE_SHA:
        return cache
    if (prior / (ARCHIVE + ".chunk-aa")).exists():
        parts = [
            (
                prior / (ARCHIVE + ".chunk-a" + letter),
                83886080 if letter != "h" else 47171607,
            )
            for letter in "abcdefgh"
        ]
    else:
        parts = [
            (prior / (ARCHIVE + ".part-" + suffix), n)
            for suffix, n in (("a", 335544320), ("b", 298829847))
        ]
    digest = hashlib.sha256()
    tmp = cache.with_suffix(".partial.zip")
    with tmp.open("wb") as out:
        for part, expected in parts:
            if part.stat().st_size != expected:
                raise ValueError(f"Transfer part {part.name} has an unexpected size")
            with part.open("rb") as source:
                for chunk in iter(lambda: source.read(8 << 20), b""):
                    out.write(chunk)
                    digest.update(chunk)
    if tmp.stat().st_size != ARCHIVE_BYTES or digest.hexdigest() != ARCHIVE_SHA:
        raise ValueError(
            "Rejoined transfer archive SHA-256 differs from the local original"
        )
    tmp.replace(cache)
    return cache


def unpack(path, dest):
    with zipfile.ZipFile(path) as z:
        m = json.loads(z.read("manifest.json"))
        if (
            manifest_hash(m) != MANIFEST_SHA
            or m["source_sha256"] != SOURCE_SHA
            or m["holdout"] != HOLDOUT
            or len(m["files"]) < 2081
        ):
            raise ValueError("Unexpected local dataset archive")
        dest.mkdir(parents=True, exist_ok=True)
        for name, record in m["files"].items():
            target = dest / name
            if not target.resolve().is_relative_to(dest.resolve()):
                raise ValueError("Invalid archive path")
            if (
                target.is_file()
                and target.stat().st_size == record["bytes"]
                and file_hash(target) == record["sha256"]
            ):
                continue
            data = z.read(name)
            if (
                len(data) != record["bytes"]
                or hashlib.sha256(data).hexdigest() != record["sha256"]
            ):
                raise ValueError(f"Corrupt archive member {name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            temp = target.with_suffix(".partial")
            temp.write_bytes(data)
            temp.replace(target)
    return m


if __name__ == "__main__" and sys.argv[1:2] == ["pack"]:
    p = argparse.ArgumentParser()
    p.add_argument("pack")
    p.add_argument("--work", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    pack(p.parse_args())
    sys.exit(0)


def local_params(path):
    import numpy as np
    from large_train import params_from

    with np.load(path, allow_pickle=False) as data:
        tensors = {
            k: data[n][0]
            for k, n in {
                "means": "means",
                "quats": "quats_wxyz",
                "scales": "log_scales",
                "opacities": "opacity_logits",
                "shN": "features_rest",
            }.items()
        }
        tensors["sh0"] = data["features_dc"][0, :, None, :]
        if int(data["active_sh_degree"]) != 3 or any(
            not np.isfinite(a).all() for a in tensors.values()
        ):
            raise ValueError("Expected finite lossless SH3 model parameters")
    return params_from(tensors)


def refine(model, train_views, data, manifest, directory, steps, profile, signature):
    from dataclasses import replace

    import numpy as np
    import torch
    from gpu_train_conv import masked_ssim_reference
    from gpu_train_runtime import GPUFirstTargets, select_losses
    from large_train import save
    from train import Targets, render

    native = manifest["native_size"]
    dense = [replace(v, index=i) for i, v in enumerate(train_views)]
    rates = {
        "means": 2e-6 * manifest["scene_scale"],
        "quats": 0.00012,
        "scales": 0.00045,
        "opacities": 0.0018,
        "sh0": 0.00055,
        "shN": 0.00004,
    }
    opt = torch.optim.Adam(
        [{"params": [v], "lr": rates[k], "name": k} for k, v in model.items()],
        eps=1e-15,
        fused=True,
    )
    ck = directory / "latest.pt"
    at = 0
    if ck.exists():
        state = torch.load(ck, map_location="cpu", weights_only=True)
        if state["signature"] != signature:
            raise ValueError("Different local transfer checkpoint settings")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        at = state["step"]
        del state
    if at >= steps:
        return
    gpu_cache = native in profile.get("cache_sizes", [])
    images = (
        GPUFirstTargets(data, dense, native, hashlib.sha256(), len(model["means"]))
        if gpu_cache
        else Targets(data, dense, native, hashlib.sha256())
    )
    fallback, dispatch = select_losses(profile, False)
    loss_fn = (
        dispatch.get(native, fallback)
        if profile.get("objective") == "centered"
        else masked_ssim_reference
    )
    poses = torch.from_numpy(np.stack([v.matrix for v in dense])).cuda()
    ks = np.stack([v.intrinsics for v in dense])
    ks[:, :2] *= native / manifest["eval_size"]
    ks = torch.from_numpy(ks).cuda()
    order = None
    for i in range(at, steps):
        epoch, offset = divmod(i, len(dense))
        if order is None or offset == 0:
            order = np.random.default_rng(7401 + epoch).permutation(len(dense))
        view = dense[order[offset]]
        target, mask = images.get(view)
        if gpu_cache and offset + 1 < len(order):
            images.prefetch(dense[order[offset + 1]])
        pred, _ = render(model, poses[view.index], ks[view.index], native, native, 3)
        loss = 0.8 * ((pred - target).abs() * mask).mean() / images.fractions[
            view.image_name
        ] + 0.2 * (1 - loss_fn(pred, target, mask))
        loss.backward()
        for g in opt.param_groups:
            g["lr"] = rates[g["name"]] * 0.25 ** (i / max(1, steps - 1))
        opt.step()
        opt.zero_grad(set_to_none=True)
        if (i + 1) % 400 == 0 or i + 1 == steps:
            value = float(loss.detach())
            if not math.isfinite(value):
                raise ValueError("Nonfinite CUDA training loss")
            print(
                f"008 local warm-start: {i + 1}/{steps}, loss {value:.5f}", flush=True
            )
        if (i + 1) % 1440 == 0 or i + 1 == steps:
            save(
                ck,
                {
                    "signature": signature,
                    "step": i + 1,
                    "model": model.state_dict(),
                    "optimizer": opt.state_dict(),
                },
            )


def measure(
    model, folder, views, val, manifest, assets, source, mask_folder, data, old, stage
):
    import numpy as np
    import torch
    from compare_local_008 import score
    from train import evaluate, export_ply
    from train_detail import EvaluationTargets

    folder.mkdir(parents=True, exist_ok=True)
    eval_size = manifest["eval_size"]
    targets = EvaluationTargets(data, val, eval_size)
    poses = torch.from_numpy(np.stack([v.matrix for v in views])).cuda()
    ks = torch.from_numpy(np.stack([v.intrinsics for v in views])).cuda()
    rows = evaluate(
        model, val, targets, poses, ks, SimpleNamespace(out=folder, size=eval_size), 3
    )
    out = folder / "scene.ply"
    export_ply(model, 3, out)
    report = {
        "eval_size": eval_size,
        "size": eval_size,
        "source": SOURCE,
        "gaussian_count": len(model["means"]),
        "holdout_capture_indices": HOLDOUT,
        "scored_views": len(rows),
        "stage": stage,
        "metrics": {
            k: float(np.mean([r[k] for r in rows]))
            for k in ("final_psnr", "final_ssim")
        },
        "evaluations": rows,
        "selection": {"reserved_times": HOLDOUT[1::2]},
    }
    put_json(folder / "quality.json", report)
    paired = folder / "matched-local"
    score(
        SimpleNamespace(
            model=out,
            assets=assets,
            source=source,
            data=data,
            quality=folder / "quality.json",
            out=paired,
            common_masks=mask_folder,
            save_pairs=True,
        )
    )
    result = read_json(paired / "comparison.json")
    prior = {r["name"]: r for r in old["evaluations"]}
    if len(prior) != 24 or set(prior) != {r["name"] for r in result["evaluations"]}:
        raise ValueError("v2 and local camera sets differ")
    for r in result["evaluations"]:
        previous = prior[r["name"]]
        if previous["valid_intersection_fraction"] != r[
            "valid_intersection_fraction"
        ] or any(
            abs(previous["local"][k] - r["local"][k]) > 1e-6 for k in ("psnr", "ssim")
        ):
            raise ValueError(f"Three-way masks/targets disagree for {r['name']}")
    result["reference"] = (
        "Both MLX and CUDA use the same local poses, lens calibration and original local images. The common mask also includes the v2 CUDA data mask, verified view-by-view against the v2 MLX scores."
    )
    put_json(paired / "comparison.json", result)
    return result


def scores(report, times, key="colab"):
    import numpy as np

    return {
        metric: float(
            np.mean(
                [
                    np.mean(
                        [
                            r[key][metric]
                            for r in report["evaluations"]
                            if r["capture"] == t
                        ]
                    )
                    for t in times
                ]
            )
        )
        for metric in ("psnr", "ssim")
    }


def compare_inputs(local, cloud_data, local_dir, previous):
    import numpy as np
    from scipy.spatial.transform import Rotation
    from train_data import capture, load_scene

    cloud, _, _, _ = load_scene(cloud_data / "colmap", 960, None)
    matched = {v.image_name: v for v in cloud}
    pairs = [(v, matched[v.image_name]) for v in local if v.image_name in matched]

    def poses(pair):
        rots = np.stack([v.matrix[:3, :3].T for v in pair]).astype(np.float64)
        centers = np.stack([-r @ v.matrix[:3, 3] for r, v in zip(rots, pair)])
        return centers, rots

    local_centers, local_rotations = poses([v for v, _ in pairs])
    cloud_centers, cloud_rotations = poses([v for _, v in pairs])
    times = np.array([capture(v)[0] for v, _ in pairs])
    train_times = sorted(int(t) for t in set(times) - set(HOLDOUT))

    def by_time(points):
        return np.stack([points[times == t].mean(0) for t in train_times])

    x, y = by_time(local_centers), by_time(cloud_centers)
    xc, yc = x - x.mean(0), y - y.mean(0)
    u, singular, vh = np.linalg.svd(yc.T @ xc)
    sign = np.array([1, 1, np.linalg.det(u @ vh)])
    rot = (u * sign) @ vh
    scale = (singular * sign).sum() / np.square(xc).sum()
    offset = y.mean(0) - scale * (rot @ x.mean(0))
    distances = np.linalg.norm(
        scale * local_centers @ rot.T + offset - cloud_centers, axis=1
    )
    extent = np.linalg.norm(y.max(0) - y.min(0))
    orientations = np.rad2deg(
        Rotation.from_matrix(
            cloud_rotations.transpose(0, 2, 1) @ rot @ local_rotations
        ).magnitude()
    )
    fractions = np.array([r["mask_iou"] for r in previous["evaluations"]])
    photos = np.array([r["target_agreement_psnr"] for r in previous["evaluations"]])

    def pc(values):
        return {
            "median": float(np.median(values)),
            "p95": float(np.percentile(values, 95)),
            "max": float(values.max()),
        }

    result = {
        "matched_virtual_cameras": len(pairs),
        "fitted_physical_timestamps": train_times,
        "heldout_physical_timestamps": HOLDOUT,
        "fit": "7-DoF Sim(3) fitted on training timestamp mean camera centers. Rotation, translation and uniform scale map local into cloud.",
        "cloud_training_trajectory_bounding_diagonal": float(extent),
        "pose_deltas": {},
        "max_intrinsic_abs_difference_at_960": float(
            max(np.abs(v.intrinsics - w.intrinsics).max() for v, w in pairs)
        ),
        "prior_mask_iou": pc(fractions),
        "prior_reference_image_psnr_db": pc(photos),
        "stereo_seed_counts": {},
    }
    for label, valid in [
        ("training", ~np.isin(times, HOLDOUT)),
        ("withheld", np.isin(times, HOLDOUT)),
    ]:
        result["pose_deltas"][label] = {
            "views": int(valid.sum()),
            "translation_percent_of_trajectory_extent": pc(
                100 * distances[valid] / extent
            ),
            "orientation_degrees": pc(orientations[valid]),
        }
    for label, root in [("local", local_dir), ("colab", cloud_data)]:
        path = root / "stereo/seeds.npz"
        if not path.is_file():
            result["stereo_seed_counts"][label] = None
            continue
        with np.load(path) as seeds:
            result["stereo_seed_counts"][label] = len(seeds["xyz"])
    return result


def execute(args):
    import torch
    from gpu_train_runtime import verified_profile
    from large_control import PACK_SHA, restore
    from train import make_preview
    from train_data import capture, load_scene

    prior = args.drive.resolve().parent / "X4_181252_Colab_3DGS"
    output = prior / "quality-local-poses-cuda"
    scratch = args.work.resolve() / "local-008-candidate"
    scratch.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)

    def progress(stage, **details):
        put_json(output / "status.json", {"stage": stage, **details})
        print(f"008 local transfer: {stage}", flush=True)

    if not args.cold and not (output / "result.json").is_file():
        progress("verify and restore native 008 inputs")
    source = prior.parent / SOURCE
    archive = transfer_archive(prior, scratch)
    old = read_json(prior / "quality-v2/matched-local/comparison.json")
    if old["local_pack_sha256"] != PACK_SHA or file_hash(source) != SOURCE_SHA:
        raise ValueError("Original v2 reports and recording are required")
    dataset = scratch / "dataset"
    manifest = unpack(archive, dataset)
    assets = prior / "local-008-matched-views.zip"
    if file_hash(assets) != PACK_SHA:
        raise ValueError("Wrong paired MLX reference archive")
    with zipfile.ZipFile(assets) as z:
        pairmeta = json.loads(z.read("manifest.json"))
    if pairmeta["baseline_checkpoint_sha256"] != manifest["local_checkpoint_sha256"]:
        raise ValueError("The weights differ from the scored local MLX model")
    previous_data = args.work.resolve() / "control-008/dataset"
    previous_data.parent.mkdir(parents=True, exist_ok=True)
    restore(prior / "prepared-dataset.zip", previous_data)
    masks = previous_data / "colmap/masks"
    local_data = dataset / "colmap"
    if args.cold:
        import subprocess

        from compare_local_008 import score

        # Same from-scratch trainer and 16k/15k schedule as v2; independent output.
        cold_out = prior / "quality-local-poses-cold-cuda"
        cold_out.mkdir(parents=True, exist_ok=True)
        cold_data = scratch / "local-cold-input"
        cold_data.mkdir(exist_ok=True)
        colmap_link = cold_data / "colmap"
        if not colmap_link.is_dir():
            subprocess.run(
                [sys.executable, str(HERE.parent / "x4/add_seeds.py"), str(dataset)],
                check=True,
            )
            colmap_link.symlink_to(dataset / "colmap-stereo", target_is_directory=True)
        baseline_env = dict(os.environ)
        baseline_env.pop("SPLAT_GPU_TRAIN_PROFILE", None)
        subprocess.run(
            [
                sys.executable,
                "-u",
                str(HERE / "large_train.py"),
                "--work",
                str(cold_data),
                "--out",
                str(cold_out),
                "--checkpoint-dir",
                str(cold_out / "checkpoints"),
                "--coarse-steps",
                "16000",
                "--native-steps",
                "15000",
                "--max-splats",
                "1250000",
            ],
            check=True,
            env=baseline_env,
        )
        score(
            SimpleNamespace(
                assets=assets,
                data=local_data,
                source=source,
                common_masks=masks,
                model=cold_out / "scene.ply",
                quality=cold_out / "quality.json",
                out=cold_out / "matched-local",
                save_pairs=True,
            )
        )
        pair = read_json(cold_out / "matched-local/comparison.json")
        prior_scores = {r["name"]: r for r in old["evaluations"]}
        for r in pair["evaluations"]:
            if r["valid_intersection_fraction"] != prior_scores[r["name"]][
                "valid_intersection_fraction"
            ] or any(
                abs(r["local"][k] - prior_scores[r["name"]]["local"][k]) > 1e-6
                for k in ("ssim", "psnr")
            ):
                raise ValueError("Cold-model comparison uses different view/mask")
        put_json(
            cold_out / "comparison-to-v2.json",
            {
                "training": "Same Gaussian capacity and schedule, legacy CUDA objective; independent seed points, local masks and local reconstruction.",
                "view_count": len(pair["evaluations"]),
                "v2": scores(old, HOLDOUT[1::2]),
                "local_geometry": scores(pair, HOLDOUT[1::2]),
                "local_mlx": scores(pair, HOLDOUT[1::2], "local"),
                "reserved": HOLDOUT[1::2],
            },
        )
        return
    signature = {
        "version": 1,
        "steps": args.steps,
        "source": SOURCE_SHA,
        "local_checkpoint": manifest["local_checkpoint_sha256"],
        "objective": "centered",
        "density": "fixed",
    }
    done = output / "result.json"
    if done.is_file():
        result = read_json(done)
        if (
            result.get("signature") == signature
            and file_hash(output / "scene.ply") == result["selected_ply_sha256"]
            and (output / "viewer.html").stat().st_size > 0
            and (output / "preview.mp4").stat().st_size > 0
            and (output / "matched-local/contact.jpg").stat().st_size > 0
        ):
            print(json.dumps(result, indent=2), flush=True)
            return
        raise ValueError(
            "Existing candidate has a different configuration or file digest"
        )
    views, _, _, _ = load_scene(local_data, manifest["eval_size"], None)
    put_json(
        output / "input-differences.json",
        compare_inputs(views, previous_data, dataset, old),
    )
    by_name = {v.image_name: v for v in views}
    split = read_json(dataset / "local-split.json")
    held = {v.image_name for v in views if capture(v)[0] in HOLDOUT}
    if held != set(split["withheld"]):
        raise ValueError("Local geometry holdout mismatch")
    train = [v for v in views if v.image_name not in held]
    val = [by_name[name] for name in split["scored"]]
    if len(train) != 960 or len(val) != 24:
        raise ValueError("Unexpected local train/score split")
    model = local_params(dataset / "local-model.npz")
    checkpoints = output / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    base_dir = scratch / "frozen"
    fine_dir = scratch / "refined"
    progress("score frozen CUDA rendering")
    base = measure(
        model,
        base_dir,
        views,
        val,
        manifest,
        assets,
        source,
        masks,
        local_data,
        old,
        "frozen_local_MLX_weights_rendered_on_CUDA",
    )
    for name in (
        "quality.json",
        "matched-local/comparison.json",
        "matched-local/contact.jpg",
    ):
        copy_checked(base_dir / name, output / "frozen" / name)
    progress("native CUDA refinement", steps=args.steps)
    profile = verified_profile(
        args.profile or os.environ.get("SPLAT_GPU_TRAIN_PROFILE")
    )
    refine(
        model, train, local_data, manifest, checkpoints, args.steps, profile, signature
    )
    fine = measure(
        model,
        fine_dir,
        views,
        val,
        manifest,
        assets,
        source,
        masks,
        local_data,
        old,
        "refined_on_CUDA",
    )
    selection, test = HOLDOUT[::2], HOLDOUT[1::2]
    metrics = {
        name: {
            label: scores(r, t, key)
            for label, t in [
                ("validation", selection),
                ("reserved", test),
                ("all", HOLDOUT),
            ]
        }
        for name, r, key in [
            ("local_mlx", base, "local"),
            ("v2_cuda_from_scratch", old, "colab"),
            ("frozen_cuda", base, "colab"),
            ("refined_cuda", fine, "colab"),
        ]
    }
    a, b = metrics["frozen_cuda"]["validation"], metrics["refined_cuda"]["validation"]
    selected = (
        "refined_cuda"
        if b["psnr"] >= a["psnr"] and b["ssim"] >= a["ssim"] - 0.002
        else "frozen_cuda"
    )
    chosen = fine_dir if selected == "refined_cuda" else base_dir
    if selected == "frozen_cuda":
        del model
        model = local_params(dataset / "local-model.npz")
    preview = make_preview(
        model,
        views,
        SimpleNamespace(out=chosen, size=manifest["eval_size"], capture_fps=3),
        3,
    )
    import pycolmap
    from publish import publish

    reconstruction = pycolmap.Reconstruction(str(local_data / "sparse"))
    put_json(
        dataset / "preparation.json",
        {
            "registered_captures": len({capture(v)[0] for v in views}),
            "sampled_captures": 104,
            "sample_fps": 3,
            "sparse_points": reconstruction.num_points3D(),
            "reprojection_error_px": reconstruction.compute_mean_reprojection_error(),
        },
    )
    selected_quality = read_json(chosen / "quality.json")
    selected_quality.update(
        preview=preview,
        model="scene.ply",
        selected=selected,
        transfer_initialization=True,
        additional_cuda_steps=args.steps if selected == "refined_cuda" else 0,
    )
    put_json(chosen / "quality.json", selected_quality)
    put_json(chosen / "split.json", split)
    publish(
        source,
        dataset,
        chosen,
        manifest["native_size"],
        selected_quality["additional_cuda_steps"],
    )
    progress("publishing selected CUDA model", selected=selected)
    publish_tree(chosen, output)
    for name in (
        "quality.json",
        "matched-local/comparison.json",
        "matched-local/contact.jpg",
    ):
        copy_checked(fine_dir / name, output / "refined" / name)
    result = {
        "signature": signature,
        "source": SOURCE,
        "local_input_archive_sha256": file_hash(archive),
        "selected": selected,
        "selection_times": selection,
        "reserved_times": test,
        "metrics": metrics,
        "optimizer_updates": args.steps,
        "count": len(model["means"]),
        "gpu": torch.cuda.get_device_name(),
        "selected_ply_sha256": file_hash(output / "scene.ply"),
        "rule": "Prefer refinement when capture-weighted validation PSNR increases and SSIM falls by at most 0.002. The other four capture times only measure the selected result.",
        "training": "Frozen copy of the 721,788-splat MLX checkpoint followed by fixed-density native 1152 CUDA refinement on 960 local views. The model and cameras share the unnormalized local COLMAP frame. All 80 held-out photos stayed out of photometric training; local SfM used all camera times. The separate v2 CUDA model was trained from scratch.",
    }
    put_json(done, result)
    progress("complete", selected=selected, metrics=metrics[selected])
    (checkpoints / "latest.pt").unlink(missing_ok=True)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--drive",
        type=Path,
        required=True,
        help="043 output in the shared Drive parent",
    )
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--profile", type=Path)
    p.add_argument("--steps", type=int, default=2880)
    p.add_argument(
        "--cold",
        action="store_true",
        help="Optional from-scratch schedule on the same local geometry",
    )
    args = p.parse_args()
    if args.steps < 1:
        p.error("--steps must be positive")
    try:
        execute(args)
    except Exception as problem:
        destination = (
            args.drive.resolve().parent
            / "X4_181252_Colab_3DGS"
            / (
                "quality-local-poses-cold-cuda"
                if args.cold
                else "quality-local-poses-cuda"
            )
        )
        state = destination / "status.json"
        previous = read_json(state) if state.is_file() else {}
        put_json(
            state,
            {
                "stage": "error",
                "failed_stage": previous.get("stage"),
                "error": f"{type(problem).__name__}: {problem}",
            },
        )
        raise
