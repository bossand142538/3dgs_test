"""Rescore a prior PLY delivery against the same X4 test images as the current run."""

from __future__ import annotations

import argparse
import math
import shutil
import statistics
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

from large_job import digest, put_json, read_json


def relative_path(root, key):
    path = (root / key).resolve()
    if not path.is_relative_to(root.resolve()) or Path(key).is_absolute():
        raise ValueError("PLY outside the archive root")
    return path


def check_holdout(archive, current):
    times = set(archive["holdout_capture_indices"])
    if not times or not set(current["holdout_capture_indices"]) <= times:
        raise ValueError("Earlier model trained on one or more test times")
    if not set(current["scored"]) <= set(archive["withheld"]):
        raise ValueError("Holdout views differ from the archived training split")


def score_summary(rows):
    if not rows or len({v["name"] for v in rows}) != len(rows):
        raise ValueError("Expected unique nonempty evaluations")
    scores = {
        k: statistics.fmean(r[k] for r in rows) for k in ("final_psnr", "final_ssim")
    }
    if not all(math.isfinite(s) for s in scores.values()):
        raise ValueError("Non-finite image quality")
    high = [r for r in rows if r["reference_rms_contrast"] > 0.045]
    return {
        "metrics": scores,
        "scored_views": len(rows),
        "textured_views": len(high),
        "flat_views": sum(
            r["render_rms_contrast"] < 0.2 * r["reference_rms_contrast"] for r in high
        ),
        "below_mean_color": sum(
            r["final_psnr"] < r["constant_color_psnr"] for r in rows
        ),
    }


def evaluate_pair(folder, earlier, archive_split, output, *, verify_current):
    import numpy as np
    import torch
    from large_merge_qa import upload
    from train import evaluate
    from train_data import load_scene
    from train_detail import EvaluationTargets, original_split

    out = folder / "result"
    quality, split = [read_json(out / f"{key}.json") for key in ("quality", "split")]
    check_holdout(archive_split, split)
    size = quality["size"]
    data = folder / "colmap"
    views = load_scene(data, size, None)[0]
    _, test = original_split(views, split, quality)
    targets = EvaluationTargets(data, test, size)
    matrices = torch.from_numpy(np.stack([v.matrix for v in views])).cuda()
    intrinsics = torch.from_numpy(np.stack([v.intrinsics for v in views])).cuda()

    def measure(ply, label):
        params, degree = upload([ply])
        run = SimpleNamespace(
            out=output / label, studio=True, check_contrast=True, size=size
        )
        run.out.mkdir(parents=True, exist_ok=True)
        rows = evaluate(params, test, targets, matrices, intrinsics, run, degree)
        return [{k: v for k, v in row.items() if k != "comparison"} for row in rows]

    current = [
        {k: v for k, v in row.items() if k != "comparison"}
        for row in quality["evaluations"]
    ]
    record = {
        "id": folder.name,
        "size": size,
        "scene_sha256": split["scene_sha256"],
        "current": dict(score_summary(current), evaluations=current),
        "same_reserved_images": True,
        "replayed_current": verify_current,
    }
    if verify_current:
        replay = measure(out / "scene.ply", "current")
        replay_delta = {
            k: max(abs(a[k] - b[k]) for a, b in zip(replay, current, strict=True))
            for k in ("final_psnr", "final_ssim")
        }
        if replay_delta["final_psnr"] > 0.05 or replay_delta["final_ssim"] > 0.001:
            raise ValueError(
                f"PLY replay differs from pre-export render: {replay_delta}"
            )
        record["max_export_error"] = replay_delta
    old = measure(earlier, "archive")
    if [(r["name"], r["valid_pixel_fraction"]) for r in old] != [
        (r["name"], r["valid_pixel_fraction"]) for r in current
    ]:
        raise ValueError("Unpaired image or mask")
    record["archive"] = dict(score_summary(old), evaluations=old)
    return record


def run(args):
    plan, config = read_json(args.manifest), read_json(args.work / "source.json")
    if (
        plan["source"] != config["source_sha256"]
        or len(plan["sections"]) != config["count"]
    ):
        raise ValueError("Delivery and new route do not refer to the same recording")
    for section in plan["sections"]:
        number = int(section["section"]) - 1
        if args.only is not None and number not in args.only:
            continue
        name = f"{number:03d}"
        folder = args.work / "blocks" / name
        target = args.output / (name + ".json")
        if not (folder / "trained.json").is_file():
            print("Not trained yet", name, flush=True)
            continue
        model = section["ply"]
        if target.exists():
            before = read_json(target)
            if (
                before.get("current_sha256") == digest(folder / "result/scene.ply")
                and before.get("archive_sha256") == model["sha256"]
            ):
                continue
        started = time.time()
        if read_json(folder / "preparation.json")["core_range"] != section["core"]:
            raise ValueError("Different section boundaries")
        source = relative_path(args.root, model["path"])
        base = source.parent
        if base.parent.name != "models":
            base = next(
                x for x in base.parents if (x / "models" / name / "split.json").exists()
            )
            base = base / "models" / name
        previous = read_json(base / "split.json")
        with tempfile.TemporaryDirectory(dir=args.temp or args.work) as tmp:
            temp = Path(tmp)
            ply = temp / "archive.ply"
            shutil.copyfile(source, ply)
            if ply.stat().st_size != model["bytes"] or digest(ply) != model["sha256"]:
                raise ValueError("Archived model hash mismatch")
            report = evaluate_pair(
                folder, ply, previous, temp, verify_current=args.verify or number == 0
            )
            report.update(
                seconds=time.time() - started,
                archive_sha256=model["sha256"],
                current_sha256=digest(folder / "result/scene.ply"),
            )
            put_json(target, report)
            print(
                name,
                "prior",
                report["archive"]["metrics"],
                "new",
                report["current"]["metrics"],
                "flat",
                report["archive"]["flat_views"],
                report["current"]["flat_views"],
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "root", "output", "manifest"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--only", nargs="+", type=int)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--temp", type=Path)
    run(p.parse_args())
