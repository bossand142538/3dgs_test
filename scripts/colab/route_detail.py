"""Publish an earlier, paired high-resolution X4 model beside a current route.

This optional exporter needs the existing verified delivery, its unmodified
training logs and a paired route_rescore evaluation. No PLY is retrained.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from large_job import copy_checked, digest, put_json, read_json
from route_rescore import relative_path, score_summary

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from processing_summary import colab_processing


def pose(shot):
    """Rebuild a COLMAP camera with optical forward Z and down Y."""
    center = np.array(shot["position"])
    forward = np.asarray(shot["target"], dtype=np.float64) - center
    right = np.cross(forward, np.asarray(shot["up"]))
    if min(np.linalg.norm(forward), np.linalg.norm(right)) < 1.0e-8:
        raise ValueError("Degenerate display camera")
    forward /= np.linalg.norm(forward)
    right /= np.linalg.norm(right)
    rot = np.stack((right, np.cross(forward, right), forward))
    if not np.isfinite(rot).all() or abs(np.linalg.det(rot) - 1) > 1e-5:
        raise ValueError("Invalid camera orientation")
    return np.vstack([np.c_[rot, -rot @ center], [0, 0, 0, 1]]).astype("f4")


def thumbnails(shots, ply):
    import torch
    from large_merge_qa import upload
    from PIL import Image
    from train import pixels, render

    assets = {}
    side = 480
    with torch.no_grad():
        params, degree = upload([ply])
        for shot in shots:
            if not (
                0 < shot["fov"] < 170
                and shot["imageAspect"] == 1
                and shot["principalPoint"] == [0.5, 0.5]
                and shot["focalRatio"] == 1
            ):
                raise ValueError("Expected centered square X4 thumbnails")
            f = side / (2 * math.tan(math.radians(shot["fov"]) / 2))
            k = torch.tensor(
                [[f, 0, side / 2], [0, f, side / 2], [0, 0, 1]],
                device="cuda",
                dtype=torch.float32,
            )
            view = torch.from_numpy(pose(shot)).cuda()
            rgb, _ = render(params, view, k, side, side, degree)
            buf = io.BytesIO()
            Image.fromarray(pixels(rgb)).save(buf, format="WEBP", quality=85)
            assets[shot["image"]] = "data:image/webp;base64," + base64.b64encode(
                buf.getvalue()
            ).decode("ascii")
    return assets


def recorded_processing(prep, old, paired):
    # The stored geometry was prepared once. The archived model records separate
    # coarse/native fits but has no trustworthy end-to-end wall clock.
    stages = dict(prep.get("original_stage_seconds") or {})
    if "decode" in stages and "sharp_selection" in stages:
        stages.pop("decode_and_sharp_selection", None)
    stages.update(
        train_coarse=old["coarse_training_seconds"],
        train_native=old["native_training_seconds"],
    )
    if not math.isclose(
        stages["train_coarse"] + stages["train_native"],
        old["training_seconds"],
        abs_tol=0.05,
    ):
        raise ValueError("Conflicting historical training clocks")
    if paired["archive"]["scored_views"] > len(old["withheld"]):
        raise ValueError("Scored views exceed reserved images")
    result = colab_processing(
        dict(prep, gpu_profile={}, reused_calibration=True),
        dict(old, scored_views=paired["archive"]["scored_views"]),
        {"stage_seconds": stages, "overlap": True},
    )
    result["archive"] = True
    result["evaluationSize"] = paired["size"]
    result["recordedTrainingSeconds"] = old["training_seconds"]
    for phase in result["stages"]:
        if phase["id"] in ("train_coarse", "train_native"):
            phase["device"] = "CUDA"
    return result


def publish_one(block, section, source, paired, target, scratch):
    from plyfile import PlyData
    from publish import viewer_model, write_viewers

    started = time.monotonic()
    folder = block / "result"
    current = read_json(block / "verified.json")
    if read_json(target.parent / "verified.json") != current:
        raise ValueError("Mismatched route section")
    if not current.get("reframe"):
        raise ValueError(
            "Finish the calibrated playback before building the second gallery"
        )
    prep = read_json(block / "preparation.json")
    base = source.parent
    if base.parent.name != "models":
        base = (
            next(
                p
                for p in base.parents
                if (p / "models" / block.name / "quality.json").is_file()
            )
            / "models"
            / block.name
        )
    old = read_json(base / "quality.json")
    oldscore = paired["archive"]
    original = section["ply"]
    if not (
        paired["id"] == block.name
        and section["core"] == current["core_range"]
        and paired["archive_sha256"] == original["sha256"]
        and paired["current_sha256"] == current["files"]["scene.ply"]["sha256"]
        and paired["scene_sha256"] == current["scene_sha256"]
        and paired["same_reserved_images"] is True
        and oldscore["scored_views"] == current["processing"]["counts"]["scoredViews"]
        and {r["name"] for r in oldscore["evaluations"]} <= set(old["withheld"])
        and score_summary(oldscore["evaluations"])["metrics"] == oldscore["metrics"]
        and old["total_registered_views"] == prep["projected_views"]
    ):
        raise ValueError("Unpaired previous model")
    ply = scratch / "scene.ply"
    shutil.copyfile(source, ply)
    if ply.stat().st_size != original["bytes"] or digest(ply) != original["sha256"]:
        raise ValueError("Previous model changed")
    path = folder / "viewer-stream.html"
    if digest(path) != current["files"][path.name]["sha256"]:
        raise ValueError("Unverified playback metadata")
    scene = json.loads(
        path.read_text().split('id="embedded-scene">', 1)[1].split("</script>", 1)[0]
    )["scene"]
    assets = thumbnails(scene["shots"], ply)
    vertices = PlyData.read(ply)["vertex"].data
    if len(vertices) != section["gaussians"]:
        raise ValueError("Previous model Gaussian count changed")
    spz, scale = viewer_model(ply, vertices)
    if spz.suffix != ".spz":
        raise ValueError("A compact SPZ is required for the alternate viewer")
    model = scene["models"][0]
    model.pop("spzWorldScale", None)
    if scale != 1:
        model["spzWorldScale"] = scale
    model.update(
        width=old["size"],
        height=old["size"],
        model="scene.spz",
        rotation=[1, 0, 0, 0],
        splats=len(vertices),
        steps=old["steps"],
        evalPsnr=oldscore["metrics"]["final_psnr"],
        evalSize=paired["size"],
        engine="gsplat / " + old["device"],
    )
    scene["title"] += " · รุ่นละเอียดเดิม"
    scene["processing"] = recorded_processing(prep, old, paired)
    scene["evalFrames"] = oldscore["scored_views"]
    write_viewers(scratch, scene, assets, spz, stream=True)
    files = {}
    for name in ("scene.spz", "viewer.html", "viewer-stream.html"):
        item = scratch / name
        copy_checked(item, target / name)
        files[name] = {"size": item.stat().st_size, "sha256": digest(item)}
    report = {
        "id": block.name,
        "gaussians": len(vertices),
        "source_sha256": current["source_sha256"],
        "archive_sha256": original["sha256"],
        "current_sha256": paired["current_sha256"],
        "metrics": oldscore["metrics"],
        "processing": scene["processing"],
        "steps": old["steps"],
        "size": old["size"],
        "files": files,
        "pack_seconds": round(time.monotonic() - started, 3),
    }
    put_json(target / "verified.json", report)
    print(
        block.name,
        "archived version",
        report["metrics"],
        files["viewer.html"]["size"],
        "bytes",
        report["pack_seconds"],
        "s",
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "root", "output", "manifest", "scores"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--only", nargs="+", type=int)
    p.add_argument("--temp", type=Path)
    args = p.parse_args()
    plan = read_json(args.manifest)
    source = read_json(args.work / "source.json")
    if (
        source != read_json(args.output / "source.json")
        or source["source_sha256"] != plan["source"]
    ):
        raise ValueError("Wrong source or output directory")
    for item in plan["sections"]:
        i = int(item["section"]) - 1
        if args.only is not None and i not in args.only:
            continue
        name = f"{i:03d}"
        block = args.work / "blocks" / name
        marker = block / "verified.json"
        score = args.scores / (name + ".json")
        target = args.output / "sections" / name / "detail"
        if not (
            marker.exists() and read_json(marker).get("reframe") and score.exists()
        ):
            print("Pending", name, flush=True)
            continue
        paired = read_json(score)
        if (target / "verified.json").exists():
            r = read_json(target / "verified.json")
            if (
                r["archive_sha256"] == item["ply"]["sha256"]
                and r["current_sha256"] == paired["current_sha256"]
                and all(
                    (target / k).stat().st_size == m["size"]
                    for k, m in r["files"].items()
                )
            ):
                continue
            raise ValueError("Refusing to replace a different alternate model")
        with tempfile.TemporaryDirectory(dir=args.temp or args.work) as tmp:
            publish_one(
                block,
                item,
                relative_path(args.root, item["ply"]["path"]),
                paired,
                target,
                Path(tmp),
            )


if __name__ == "__main__":
    main()
