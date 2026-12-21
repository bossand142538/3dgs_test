"""Pair the local MLX and Colab CUDA renderings of the original 008 held-out cameras."""

import argparse
import hashlib
import io
import json
import math
import zipfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

SOURCE = "VID_20250902_181252_00_008.insv"
SOURCE_SHA = "8e6d5a7247f85d1c0adc8ed3f3bab9fb5593241061ecfd664c2cfba1a2764259"


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def digest_pixels(array):
    return hashlib.sha256(np.ascontiguousarray(array)).hexdigest()


def pack(work, output):
    source = work.parent / "source" / SOURCE
    if file_hash(source) != SOURCE_SHA:
        raise ValueError(
            "The baseline must come from the verified original 008 recording"
        )
    baseline = work / "detail"
    report = json.loads((baseline / "quality.json").read_text())
    split = json.loads((baseline / "split.json").read_text())
    size = report["size"]
    rows = report["evaluations"]
    names = [r["name"] for r in rows]
    if (
        size != 960
        or len(names) != 24
        or len(set(names)) != 24
        or names != split["scored"]
        or not set(names) <= set(split["withheld"])
    ):
        raise ValueError("The expected 24 held-out local MLX views were not found")
    bundle = {
        "format_version": 1,
        "source": SOURCE,
        "source_sha256": SOURCE_SHA,
        "size": size,
        "holdout_capture_indices": split["holdout_capture_indices"],
        "native_local_metrics": report["metrics"],
        "native_local_report_sha256": file_hash(baseline / "quality.json"),
        "baseline_checkpoint_sha256": file_hash(baseline / "trained_model_params.npz"),
        "pairs": [],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(".partial.zip")
    with zipfile.ZipFile(partial, "w") as archive:
        for i, row in enumerate(rows):
            name = row["name"]
            prefix = f"views/{i:02d}"
            with Image.open(baseline / row["comparison"]) as im:
                panels = np.array(im.convert("RGB"))
            if panels.shape != (size, 3 * size + 12, 3):
                raise ValueError("Unexpected saved MLX panel layout")
            target = panels[:, :size]
            pred = panels[:, -size:]
            with Image.open(work / "colmap/images" / name) as im:
                original = np.array(
                    im.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
                )
            if not np.array_equal(original, target):
                raise ValueError(f"Saved reference differs from original image: {name}")
            with Image.open(work / "colmap/masks" / (name + ".png")) as im:
                mask = 255 * (
                    np.array(
                        im.convert("L").resize((size, size), Image.Resampling.NEAREST)
                    )
                    >= 128
                ).astype("uint8")
            if abs(float(np.mean(mask > 0)) - row["valid_pixel_fraction"]) > 1e-7:
                raise ValueError(f"Wrong local mask for {name}")
            entry = {
                "name": name,
                "capture": row["capture"],
                "direction": row["direction"],
                "native_local_psnr": row["final_psnr"],
                "native_local_ssim": row["final_ssim"],
            }
            for key, arr in [("target", target), ("local", pred), ("mask", mask)]:
                buffer = io.BytesIO()
                Image.fromarray(arr).save(
                    buffer,
                    format="WEBP" if key != "mask" else "PNG",
                    lossless=True,
                    method=3,
                )
                data = buffer.getvalue()
                filename = f"{prefix}-{key}." + ("webp" if key != "mask" else "png")
                with Image.open(io.BytesIO(data)) as copied:
                    if not np.array_equal(arr, np.array(copied)):
                        raise ValueError(f"Lossless codec check failed: {name}/{key}")
                archive.writestr(filename, data)
                entry[key] = {"file": filename, "pixel_sha256": digest_pixels(arr)}
            bundle["pairs"].append(entry)
        archive.writestr(
            "manifest.json",
            json.dumps(bundle, separators=(",", ":"), allow_nan=False).encode(),
        )
    partial.replace(output)
    print(
        json.dumps(
            {
                "file": str(output),
                "views": len(rows),
                "bytes": output.stat().st_size,
                "sha256": file_hash(output),
            }
        ),
        flush=True,
    )


def unpack_view(archive, item, key):
    with archive.open(item[key]["file"]) as f, Image.open(f) as im:
        arr = np.array(im.convert("L" if key == "mask" else "RGB"))
    if digest_pixels(arr) != item[key]["pixel_sha256"]:
        raise ValueError(
            "Reference pack pixel checksum mismatch: " + item["name"] + "/" + key
        )
    return arr


def paired_metrics(pred, ref, mask):
    """Both images use identical PSNR pixels and complete, valid SSIM windows."""
    mask = mask.astype(bool)
    x = pred.astype("float32") / 255.0
    y = ref.astype("float32") / 255.0
    if not mask.any():
        raise ValueError("Empty common mask")
    mse = float(np.square(x[mask] - y[mask], dtype="float64").mean())
    # Erosion keeps each SSIM window (including its context) inside the intersection.
    valid = (
        cv2.erode(
            mask.astype("uint8"),
            np.ones((11, 11), "uint8"),
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        > 0
    )
    if not valid.any():
        raise ValueError("No complete 11x11 comparison windows in common mask")
    box = lambda a: cv2.boxFilter(
        a, cv2.CV_64F, (11, 11), borderType=cv2.BORDER_CONSTANT
    )
    mx, my = box(x), box(y)
    vx = box(x * x) - mx * mx
    vy = box(y * y) - my * my
    cov = box(x * y) - mx * my
    field = ((2 * mx * my + 0.0001) * (2 * cov + 0.0009)) / (
        (mx * mx + my * my + 0.0001) * (vx + vy + 0.0009)
    )
    return {
        "psnr": float(-10 * math.log10(max(mse, 1e-12))),
        "ssim": float(np.mean(field[valid])),
        "ssim_centers": int(valid.sum()),
    }


def load_splats(path):
    import torch
    from plyfile import PlyData

    v = PlyData.read(str(path))["vertex"].data
    if len(v) < 1:
        raise ValueError("Empty PLY")

    def values(names):
        return torch.from_numpy(
            np.column_stack([v[n] for n in names]).astype("float32")
        ).cuda()

    def numbered(prefix, n):
        return values([prefix + str(i) for i in range(n)])

    nrest = sum(k.startswith("f_rest_") for k in v.dtype.names)
    degree = math.isqrt(nrest // 3 + 1) - 1
    if degree < 0 or degree > 3 or ((degree + 1) ** 2 - 1) * 3 != nrest:
        raise ValueError("Unsupported SH layout in PLY")
    return {
        "means": values(["x", "y", "z"]),
        "quats": numbered("rot_", 4),
        "scales": numbered("scale_", 3),
        "opacities": values(["opacity"])[:, 0],
        "sh0": numbered("f_dc_", 3)[:, None],
        "shN": numbered("f_rest_", nrest)
        .reshape(len(v), 3, -1)
        .transpose(1, 2)
        .contiguous()
        if nrest
        else torch.zeros(len(v), 0, 3, device="cuda"),
    }, degree


def summary(rows):
    if not rows:
        return None
    result = {
        "view_count": len(rows),
        "physical_captures": sorted({r["capture"] for r in rows}),
    }
    for key in ("local", "colab"):
        result[key] = {
            metric: float(np.mean([r[key][metric] for r in rows]))
            for metric in ("psnr", "ssim")
        }
    result["delta_colab_minus_local"] = {
        k: result["colab"][k] - result["local"][k] for k in ("psnr", "ssim")
    }
    return result


def selected_stills(entries):
    # Select example images from different orientations before looking at either prediction.
    by_direction = {}
    for row in entries:
        by_direction.setdefault(row["direction"], []).append(row)
    result = []
    for name in ["a_mid", "b_mid", "a_left", "b_up", "a_down", "b_right"]:
        options = by_direction.get(name, [])
        if options:
            result.append(options[len(options) // 2]["name"])
    return set(result or [entries[0]["name"]])


def score(args):
    import torch
    from train import render, write_json
    from train_data import load_rgba, load_scene

    if not torch.cuda.is_available():
        raise RuntimeError("Use the CUDA runtime that generated the PLY")
    if args.source and file_hash(args.source) != SOURCE_SHA:
        raise ValueError("Source video SHA-256 differs from local baseline")
    quality_path = args.quality or args.model.parent / "quality.json"
    info = json.loads(quality_path.read_text())
    if not info.get("evaluations"):
        raise ValueError("Missing cloud held-out evaluation report")
    args.out.mkdir(parents=True, exist_ok=True)
    splats, degree = load_splats(args.model)
    if len(splats["means"]) != info["gaussian_count"]:
        raise ValueError("Wrong cloud PLY for the supplied quality report")
    cloud_report = {r["name"]: r for r in info["evaluations"]}
    rows = []
    contact = {}
    with zipfile.ZipFile(args.assets) as archive, torch.inference_mode():
        manifest = json.loads(archive.read("manifest.json"))
        entries = manifest["pairs"]
        size = manifest["size"]
        if (
            manifest["source_sha256"] != SOURCE_SHA
            or {v["name"] for v in entries} != set(cloud_report)
            or size != info.get("eval_size", info["size"])
            or manifest["holdout_capture_indices"] != info["holdout_capture_indices"]
        ):
            raise ValueError(
                "The two models must be evaluated on the exact local 008 holdout split"
            )
        cameras, _, _, _ = load_scene(args.data, size, None)
        cameras = {v.image_name: v for v in cameras}
        chosen = selected_stills(entries)
        for i, item in enumerate(entries):
            name = item["name"]
            cam = cameras[name]
            target = unpack_view(archive, item, "target")
            local = unpack_view(archive, item, "local")
            local_mask = unpack_view(archive, item, "mask") > 0
            photo = load_rgba(args.data, cam, size)
            cloud_mask = photo[..., 3] > 0
            common_mask = cloud_mask
            if extra := getattr(args, "common_masks", None):
                with Image.open(extra / (name + ".png")) as image:
                    common_mask = np.asarray(image.convert("L").resize((size, size), Image.Resampling.NEAREST)) >= 128
            both = local_mask & cloud_mask & common_mask
            rgb, _ = render(
                splats,
                torch.from_numpy(cam.matrix).cuda(),
                torch.from_numpy(cam.intrinsics).cuda(),
                size,
                size,
                degree,
            )
            raw = rgb[0].cpu().numpy()
            cloud = np.floor(np.clip(raw, 0, 1) * 255 + 0.5).astype("uint8")
            native_mse = float(
                np.square(
                    raw[cloud_mask] - photo[..., :3][cloud_mask].astype("f4") / 255,
                    dtype="float64",
                ).mean()
            )
            native_psnr = -10 * math.log10(max(native_mse, 1e-12))
            if abs(native_psnr - cloud_report[name]["final_psnr"]) > 0.06:
                raise ValueError(
                    f"Saved PLY rerender does not match supplied cloud quality report for {name}"
                )
            ref_psnr = paired_metrics(photo[..., :3], target, both)["psnr"]
            row = {
                "name": name,
                "capture": item["capture"],
                "direction": item["direction"],
                "valid_local_fraction": float(local_mask.mean()),
                "valid_colab_fraction": float(cloud_mask.mean()),
                "valid_intersection_fraction": float(both.mean()),
                "mask_iou": float(both.sum() / (local_mask | common_mask | cloud_mask).sum()),
                "target_agreement_psnr": ref_psnr,
                "native_colab_rerender_psnr": native_psnr,
                "local": paired_metrics(local, target, both),
                "colab": paired_metrics(cloud, target, both),
            }
            rows.append(row)
            if args.save_pairs or name in chosen:
                panels = [
                    np.where(
                        both[..., None],
                        im,
                        (im.astype(np.uint16) * 2 // 5).astype("uint8"),
                    )
                    for im in (target, local, cloud)
                ]
                joined = Image.fromarray(np.concatenate(panels, axis=1))
                if args.save_pairs:
                    folder = args.out / "pairs"
                    folder.mkdir(exist_ok=True)
                    joined.save(folder / f"{i:02d}.jpg", quality=93)
                if name in chosen:
                    contact[name] = joined.resize((1008, 336), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (1008, (336 + 26) * len(contact) + 30), "#191c20")
    draw = ImageDraw.Draw(canvas)
    for i, label in enumerate(
        ["Original reference", "Local MLX / Metal", "Colab CUDA"]
    ):
        draw.text((336 * i + 8, 8), label, fill="white")
    for i, (name, pic) in enumerate(contact.items()):
        y = 30 + i * 362
        canvas.paste(pic, (0, y))
        draw.text((8, y + 339), name + "   |   excluded pixels dimmed", fill="white")
    canvas.save(args.out / "contact.jpg", quality=92)
    sel = info.get("selection", {})
    reserved = set(sel.get("reserved_times", []))
    report = {
        "source": SOURCE,
        "source_sha256": SOURCE_SHA,
        "input_source_checksum_verified_at_scoring": bool(args.source),
        "local_pack_sha256": file_hash(args.assets),
        "cloud_model_sha256": file_hash(args.model),
        "size": size,
        "all": summary(rows),
        "reserved": summary([r for r in rows if r["capture"] in reserved]),
        "mean_mask_iou": float(np.mean([r["mask_iou"] for r in rows])),
        "mean_common_fraction": float(
            np.mean([r["valid_intersection_fraction"] for r in rows])
        ),
        "minimum_target_agreement_psnr": min(r["target_agreement_psnr"] for r in rows),
        "reference": "Photometric scores use exactly the same stored uint8 local ground truth in both columns. Each model has its own calibrated reconstruction and pose for the matching named capture/direction.",
        "additional_common_masks": str(args.common_masks) if getattr(args, "common_masks", None) else None,
        "method": "8-bit sRGB predictions clipped and rounded alike, losslessly stored MLX renders and fresh CUDA PLY renders. PSNR uses identical intersecting masks. SSIM averages RGB 11x11 box windows fully inside the intersection, with population moments and C1=0.0001, C2=0.0009. Both models use the same window centers. Native pipeline SSIM is a different mask convention. Scores are equally weighted per view.",
        "evaluations": rows,
    }
    write_json(args.out / "comparison.json", report)
    print(
        json.dumps(
            {
                k: report[k]
                for k in (
                    "all",
                    "reserved",
                    "mean_mask_iou",
                    "minimum_target_agreement_psnr",
                )
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("pack")
    a.add_argument("--work", required=True, type=Path)
    a.add_argument("--output", required=True, type=Path)
    b = sub.add_parser("score")
    for option in ("assets", "data", "model", "out"):
        b.add_argument("--" + option, required=True, type=Path)
    b.add_argument("--source", type=Path)
    b.add_argument("--quality", type=Path)
    b.add_argument("--common-masks", type=Path, help="Intersect additional aligned 008 masks for three-way comparisons")
    b.add_argument("--save-pairs", action="store_true")
    args = p.parse_args()
    if args.command == "pack":
        pack(args.work, args.output)
    else:
        score(args)
