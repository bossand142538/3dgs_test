"""Measure photometric loss at temporal seams after transforming and partitioning Gaussian blocks."""

import argparse
import json
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from large_train_merge import (
    ply_schema,
    points_from_names,
    read_vertices,
    slices,
    transform,
)
from PIL import Image
from train import masked_ssim, pixels, render
from train_data import load_rgba


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(value, allow_nan=False, indent=2) + "\n")
    temp.replace(path)


def world_camera(local, sim):
    scale, rotation, translation = sim
    c2w = np.linalg.inv(local)
    result = np.eye(4)
    result[:3, :3] = rotation @ c2w[:3, :3]
    result[:3, 3] = scale * rotation @ c2w[:3, 3] + translation
    return np.linalg.inv(result).astype("f4")


def outside_view(bounds, pose, k, size):
    lo, hi = bounds
    corners = np.array(list(product(*zip(lo, hi))))
    camera = corners @ pose[:3, :3].T + pose[:3, 3]
    x, y, z = camera.T
    pad = 4
    distances = [
        z - 0.001,
        1e8 - z,
        k[0, 0] * x + (k[0, 2] + pad) * z,
        -k[0, 0] * x + (size + pad - k[0, 2]) * z,
        k[1, 1] * y + (k[1, 2] + pad) * z,
        -k[1, 1] * y + (size + pad - k[1, 2]) * z,
    ]
    return any(np.max(d) < 0 for d in distances)


def describe_parts(section, merged, cap):
    parts = []
    for row in section["blocks"]:
        path = merged / row["path"]
        vertices = read_vertices(path)
        if len(vertices) != row["splats"]:
            raise ValueError(f"Inconsistent merged PLY count: {path}")
        lo, hi = np.array(row["bounds"], dtype=float)
        if section["splats"] > cap:
            # Manifest bounds contain centers; expand by five times the largest principal stddev.
            largest = max(float(vertices[f"scale_{axis}"].max()) for axis in range(3))
            padding = 5 * np.exp(largest)
            lo -= padding
            hi += padding
        parts.append(
            {
                "id": row["source_block"],
                "path": path,
                "count": len(vertices),
                "bounds": (lo, hi),
            }
        )
    return parts


def select_parts(parts, pose, k, size, required, cap):
    if sum(p["count"] for p in parts) <= cap:
        return parts, "full_component"
    visible = [p for p in parts if not outside_view(p["bounds"], pose, k, size)]
    if sum(p["count"] for p in visible) <= cap:
        return visible, "frustum_bounds"
    center = np.linalg.inv(pose)[:3, 3]

    def rank(p):
        lo, hi = p["bounds"]
        return (
            p["id"] not in required,
            np.linalg.norm(np.maximum(np.maximum(lo - center, center - hi), 0)),
            str(p["id"]),
        )

    selected = []
    used = 0
    for p in sorted(visible, key=rank):
        if used + p["count"] <= cap:
            selected.append(p)
            used += p["count"]
    return selected, "memory_limited_visible_subset"


def upload(paths, device="cuda"):
    vertices = [read_vertices(path) for path in paths]
    degree = ply_schema(vertices[0])
    if not all(ply_schema(v) == degree for v in vertices):
        raise ValueError("Inconsistent SH degrees across owned blocks")
    n = sum(map(len, vertices))
    coeff = (degree + 1) ** 2 - 1
    shapes = {
        "means": (n, 3),
        "quats": (n, 4),
        "scales": (n, 3),
        "opacities": (n,),
        "sh0": (n, 1, 3),
        "shN": (n, coeff, 3),
    }
    params = {
        k: torch.empty(shape, device=device, dtype=torch.float32)
        for k, shape in shapes.items()
    }
    offset = 0
    for v in vertices:
        for sl in slices(len(v)):
            rows = v[sl]
            length = len(rows)
            dest = slice(offset, offset + length)
            for key, prefix, count in [
                ("quats", "rot_", 4),
                ("scales", "scale_", 3),
                ("sh0", "f_dc_", 3),
            ]:
                val = points_from_names(rows, [f"{prefix}{i}" for i in range(count)])
                if key == "sh0":
                    val = val[:, None, :]
                params[key][dest].copy_(torch.from_numpy(val))
            params["means"][dest].copy_(
                torch.from_numpy(points_from_names(rows, list("xyz")))
            )
            params["opacities"][dest].copy_(torch.from_numpy(rows["opacity"].copy()))
            if coeff:
                rest = points_from_names(
                    rows, [f"f_rest_{i}" for i in range(3 * coeff)]
                )
                rest = rest.reshape(length, 3, coeff).transpose(0, 2, 1)
                params["shN"][dest].copy_(torch.from_numpy(rest))
            offset += length
    return params, degree


def choose_capture(block, boundary, overlap, held):
    allowed = set(block["core_indices"]) & held
    options = sorted(n for n in allowed if abs(n - boundary) <= overlap)
    return min(options, key=lambda n: (abs(n - boundary), n)) if options else None


def cameras(work, models, block, boundary, overlap, headings):
    import pycolmap

    root = models / block["id"]
    data = work / block["path"]
    info = read(root / "quality.json")
    split = read(root / "split.json")
    held = {int(n) for n in split["holdout_capture_indices"] if n % 13 == 7}
    idx = choose_capture(block, boundary, overlap, held)
    if idx is None:
        return []
    allowed = set(split["withheld"]) - set(split.get("fully_masked_views", []))
    model = pycolmap.Reconstruction(data / "sparse")
    out = []
    for heading in headings:
        name = f"{heading}/frame_{idx:05d}.jpg"
        if name not in allowed:
            continue
        im = model.find_image_with_name(name)
        if im is None or not im.has_pose:
            continue
        size = int(info["size"])
        cam = model.cameras[im.camera_id]
        local = np.eye(4, dtype="f4")
        local[:3] = im.cam_from_world().matrix()
        k = cam.calibration_matrix().astype("f4")
        k[:2] *= size / cam.width
        out.append(
            {
                "name": name,
                "capture": idx,
                "block": block["id"],
                "size": size,
                "data": data,
                "local": local,
                "world": world_camera(local, transform(block)),
                "k": k,
            }
        )
    return out


def render_view(splats, degree, pose, k, size):
    pred, _ = render(
        splats,
        torch.tensor(pose, device="cuda"),
        torch.tensor(k, device="cuda"),
        size,
        size,
        degree,
    )
    return pred


def scores(pred, rgba):
    target = torch.from_numpy(rgba).to("cuda", torch.float32)[None] / 255
    reference = target[..., :3]
    mask = target[..., 3:4]
    if mask.sum().item() == 0:
        raise ValueError("No valid pixels for a selected seam camera")
    mse = ((pred - reference).square() * mask).mean() / mask.mean()
    return {
        "psnr": float(-10 * torch.log10(mse.clamp_min(1e-12))),
        "ssim": float(masked_ssim(pred, reference, mask)),
        "valid_fraction": float(mask.mean()),
    }


@torch.inference_mode()
def measure_pair(args, a, b, parts, cap, overlap):
    boundary = (a["core_range"][1] + b["core_range"][0]) / 2
    result = {
        "blocks": [a["id"], b["id"]],
        "component": a["component"],
        "boundary_bin": boundary,
        "views": [],
    }
    panels = args.out / "panels"
    panels.mkdir(exist_ok=True)
    tasks = []
    for block in (a, b):
        views = cameras(args.work, args.models, block, boundary, overlap, args.headings)
        if not views:
            continue
        splats, degree = upload([args.models / block["id"] / "scene.ply"])
        for v in views:
            rgba = load_rgba(
                v["data"], SimpleNamespace(image_name=v["name"]), v["size"]
            )
            pred = render_view(splats, degree, v["local"], v["k"], v["size"])
            measured = scores(pred, rgba)
            tasks.append((v, rgba, measured, pixels(pred)))
            del pred
        del splats
    cache = None
    splats = None
    degree = None
    for v, rgba, base, unmerged in tasks:
        chosen, scope = select_parts(
            parts, v["world"], v["k"], v["size"], set(result["blocks"]), cap
        )
        row = {
            "name": v["name"],
            "source_block": v["block"],
            "capture": v["capture"],
            "size": v["size"],
            "scope": scope,
            "included_blocks": [p["id"] for p in chosen],
            "included_splats": sum(p["count"] for p in chosen),
            "component_splats": sum(p["count"] for p in parts),
            "unmerged": base,
        }
        if not chosen and scope == "memory_limited_visible_subset":
            row["skip"] = "No visible part fits the selected memory limit"
            result["views"].append(row)
            continue
        key = tuple(p["id"] for p in chosen)
        if key != cache:
            del splats
            splats, degree = (
                upload([p["path"] for p in chosen]) if chosen else (None, None)
            )
            cache = key
        size = v["size"]
        pred = (
            render_view(splats, degree, v["world"], v["k"], size)
            if chosen
            else torch.zeros((1, size, size, 3), device="cuda", dtype=torch.float32)
        )
        merged = scores(pred, rgba)
        row.update(
            merged=merged, delta={k: merged[k] - base[k] for k in ("psnr", "ssim")}
        )
        filename = f"{a['id']}-{b['id']}_{v['block']}_{v['name'].replace('/', '_')}"
        Image.fromarray(
            np.concatenate([rgba[..., :3], unmerged, pixels(pred)], axis=1)
        ).save(panels / filename, quality=91)
        row["panel"] = str((panels / filename).relative_to(args.out))
        result["views"].append(row)
        del pred
    evaluated = [v for v in result["views"] if "delta" in v]
    if evaluated:
        result["mean_delta"] = {
            k: float(np.mean([v["delta"][k] for v in evaluated]))
            for k in ("psnr", "ssim")
        }
        result["flagged"] = (
            result["mean_delta"]["psnr"] < -args.psnr_drop
            or result["mean_delta"]["ssim"] < -args.ssim_drop
        )
    else:
        result["skip"] = (
            "No scored, valid held-out cameras or renderable owned parts near this boundary"
        )
    return result


def execute(args):
    prep = read(args.work / "large_preparation.json")
    merged = read(args.merged / "manifest.json")
    args.out.mkdir(parents=True, exist_ok=True)
    free, _ = torch.cuda.mem_get_info()
    cap = args.max_gaussians or max(1, int(free * 0.55 / 1024))
    if cap <= 0:
        raise ValueError("A positive Gaussian limit is required")
    by_comp = {
        c["id"]: describe_parts(c, args.merged, cap) for c in merged["components"]
    }
    by_window = {}
    for b in prep["blocks"]:
        by_window.setdefault(b["window_index"], []).append(b)
    verified = {frozenset((x["from"], x["to"])) for x in prep["links"]}
    report = {
        "state": "running",
        "window_count": prep["window_count"],
        "eval_cameras": "Nearest globally withheld capture to each side of an aligned boundary, sampling the specified directions",
        "headings": args.headings,
        "panels": ["masked-metric input RGB", "unmerged owner", "merged prediction"],
        "fallback": "Use all component Gaussians when they fit. Otherwise cull whole parts by bounds expanded by five maximum Gaussian stddevs and a four-pixel border. When visible parts still exceed the memory limit, measure a subset prioritizing the seam parts. Each view reports its scope.",
        "max_gaussians_per_merged_render": cap,
        "psnr_drop_flag_db": args.psnr_drop,
        "ssim_drop_flag": args.ssim_drop,
        "seams": [],
        "unmeasured_boundaries": [],
    }
    for i in range(prep["window_count"] - 1):
        measured = False
        for a, b in product(by_window.get(i, []), by_window.get(i + 1, [])):
            if (
                a["component"] != b["component"]
                or frozenset((a["id"], b["id"])) not in verified
            ):
                continue
            measured = True
            seam = measure_pair(
                args,
                a,
                b,
                by_comp[a["component"]],
                cap,
                max(13, prep["overlap_seconds"] * prep["sample_fps"]),
            )
            report["seams"].append(seam)
            print(
                f"Seam {a['id']} / {b['id']}: {seam.get('mean_delta', seam.get('skip'))}",
                flush=True,
            )
        if not measured:
            report["unmeasured_boundaries"].append(
                {
                    "windows": [i, i + 1],
                    "reason": "No verified overlap transform between adjacent windows",
                }
            )
        write(args.out / "merge_qa.json", report)
    rows = [v for s in report["seams"] for v in s["views"] if "delta" in v]
    report.update(
        state="complete",
        scored_views=len(rows),
        flagged_seams=[s["blocks"] for s in report["seams"] if s.get("flagged")],
        scope_counts={
            key: sum(v["scope"] == key for v in rows)
            for key in sorted({v["scope"] for v in rows})
        },
    )
    if rows:
        report["mean_delta"] = {
            k: float(np.mean([v["delta"][k] for v in rows])) for k in ("psnr", "ssim")
        }
        report["minimum_view_delta"] = {
            k: min(v["delta"][k] for v in rows) for k in ("psnr", "ssim")
        }
    write(args.out / "merge_qa.json", report)
    print(
        f"Seam QA: {len(rows)} held-out views, flagged seams: {report['flagged_seams']}",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["work", "models", "merged", "out"]:
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--headings", nargs="+", default=["a_mid", "b_mid"])
    parser.add_argument("--max-gaussians", type=int)
    parser.add_argument("--psnr-drop", type=float, default=1.0)
    parser.add_argument("--ssim-drop", type=float, default=0.03)
    execute(parser.parse_args())
