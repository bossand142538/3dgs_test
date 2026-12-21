"""Ablate MLX's RGB clamp and clear color on CUDA with identical views and model weights."""

import argparse
import json
import math
import zipfile
from pathlib import Path

import numpy as np
import torch
from compare_local_008 import paired_metrics, unpack_view
from gsplat import rasterization
from gsplat.cuda._wrapper import spherical_harmonics
from large_job import put_json
from PIL import Image


@torch.inference_mode()
def measure(splats, views, assets, masks):
    by_name = {v.image_name: v for v in views}
    coefficients = torch.cat([splats["sh0"], splats["shN"]], 1)
    variants = (
        "standard",
        "local_background_planes",
        "local_color_clamp",
        "local_color_background_planes",
    )
    rows = {k: [] for k in variants}
    with zipfile.ZipFile(assets) as z:
        entries = json.loads(z.read("manifest.json"))["pairs"]
        for item in entries:
            v = by_name[item["name"]]
            gt = unpack_view(z, item, "target")
            reference = unpack_view(z, item, "local")
            size = gt.shape[0]
            mask = unpack_view(z, item, "mask") > 0
            with Image.open(masks / (v.image_name + ".png")) as im:
                mask &= (
                    np.asarray(
                        im.convert("L").resize((size, size), Image.Resampling.NEAREST)
                    )
                    >= 128
                )
            pose = torch.as_tensor(v.matrix, device="cuda")
            k = torch.as_tensor(v.intrinsics, device="cuda")
            ctr = -(pose[:3, :3].T @ pose[:3, 3])
            directions = torch.nn.functional.normalize(splats["means"] - ctr, dim=1)
            sh = spherical_harmonics(3, directions, coefficients) + 0.5
            for name in variants:
                cap = name in ("local_color_clamp", "local_color_background_planes")
                background = name in (
                    "local_background_planes",
                    "local_color_background_planes",
                )
                rgb, alpha, _ = rasterization(
                    means=splats["means"],
                    quats=splats["quats"],
                    scales=splats["scales"].exp(),
                    opacities=splats["opacities"].sigmoid(),
                    colors=sh.clamp(0, 1) if cap else coefficients,
                    sh_degree=None if cap else 3,
                    viewmats=pose[None],
                    Ks=k[None],
                    width=size,
                    height=size,
                    packed=True,
                    eps2d=0.3,
                    near_plane=0.01 if background else 0.001,
                    far_plane=100.0 if background else 1e8,
                )
                if background:
                    rgb = rgb + (1 - alpha) * 0.025
                image = np.floor(
                    np.clip(rgb[0].cpu().numpy(), 0, 1) * 255 + 0.5
                ).astype("uint8")
                delta = (image[mask].astype("f4") - reference[mask].astype("f4")) / 255
                metrics = paired_metrics(image, gt, mask)
                rows[name].append(
                    {
                        "name": v.image_name,
                        "capture": item["capture"],
                        "psnr_vs_ground_truth": metrics["psnr"],
                        "ssim_vs_ground_truth": metrics["ssim"],
                        "psnr_vs_mlx_render": float(
                            -10
                            * math.log10(
                                max(np.square(delta, dtype="f8").mean(), 1e-12)
                            )
                        ),
                        "mae_vs_mlx_8bit": float(np.abs(delta).mean() * 255),
                    }
                )
    scores = {}
    for name, group in rows.items():
        scores[name] = {}
        for label, captures in (("all", None), ("reserved", {20, 46, 72, 98})):
            selected = [
                r for r in group if captures is None or r["capture"] in captures
            ]
            scores[name][label] = {
                k: float(np.mean([r[k] for r in selected]))
                for k in (
                    "psnr_vs_ground_truth",
                    "ssim_vs_ground_truth",
                    "psnr_vs_mlx_render",
                    "mae_vs_mlx_8bit",
                )
            }
    return {
        "hardware": torch.cuda.get_device_name(),
        "splat_count": len(splats["means"]),
        "view_count": len(entries),
        "scores": scores,
        "rows": rows,
        "method": "Same original checkpoint, local calibrated cameras, same local reference image and previous common mask. standard is stock gsplat SH. RGB clamp bounds each Gaussian's SH color before composition. Local background and planes use 0.025 clear color and 0.01..100 depth limits. Other implementation details can still differ between MLX and gsplat.",
    }


if __name__ == "__main__":
    from local_008_candidate import local_params
    from train_data import load_scene

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--drive", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    a = p.parse_args()
    prior = a.drive.resolve().parent / "X4_181252_Colab_3DGS"
    data = a.work.resolve() / "local-008-candidate/dataset"
    previous_masks = a.work.resolve() / "control-008/dataset/colmap/masks"
    views, *_ = load_scene(data / "colmap", 960, None)
    report = measure(
        local_params(data / "local-model.npz"),
        views,
        prior / "local-008-matched-views.zip",
        previous_masks,
    )
    put_json(prior / "quality-local-poses-cuda/renderer-ablation.json", report)
    print(json.dumps(report["scores"], indent=2))
