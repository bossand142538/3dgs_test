"""Paired comparison of calibrated X4 solvers. Run with the Studio Python environment."""

import argparse
import json
import os
import shutil
import subprocess
from hashlib import file_digest
from pathlib import Path
from time import perf_counter

import numpy as np
import pycolmap as pc
from loop_closure import observed_pairs
from perspective import METAL
from scene_pipeline import Commands
from x4.pose_solver import METHODS, solve
from x4.rig_pairs import optimize, write_pairs
from x4.rig_validation import quality, score


def save(file, data):
    file.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def prepare(source, work, binary):
    from x4.process import prepare_features

    source = source.resolve()
    probe = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "V",
                "-show_entries",
                "stream=width,height,nb_frames,avg_frame_rate,start_time:format=duration",
                "-of",
                "json",
                source,
            ]
        )
    )
    run = Commands(work)
    start = perf_counter()
    sampled, fps = prepare_features(source, work, "detail", probe, run)
    sfm = work / "sfm"
    optimize(sfm)
    db = sfm / "features.db"
    run(
        "rig.log",
        binary,
        "rig_configurator",
        "--database_path",
        db,
        "--rig_config_path",
        sfm / "calibrated-rig.json",
    )
    match(run, binary, db, sfm / "pairs.txt", "match.log")
    save(
        work / "preparation.json",
        {
            "name": source.name,
            "probe": probe,
            "seconds": perf_counter() - start,
            "stages": run.seconds,
            "count": sampled,
            "fps": fps,
        },
    )


def match(run, binary, db, pairs, log):
    run(
        log,
        binary,
        "matches_importer",
        "--database_path",
        db,
        "--match_list_path",
        pairs,
        "--match_type",
        "pairs",
        "--FeatureMatching.use_gpu",
        "1",
        "--FeatureMatching.num_threads",
        "7",
        "--TwoViewGeometry.filter_stationary_matches",
        "1",
        "--TwoViewGeometry.random_seed",
        "21",
    )


def digest(db):
    with db.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def measure(work, binary, repeats):
    sfm = work / "sfm"
    db = sfm / "features.db"
    settings = json.loads((work / "sampling.json").read_text())
    signatures = digest(db)
    info = subprocess.check_output([binary, "mapper", "-h"], stderr=subprocess.STDOUT, text=True)
    sparse = "--Mapper.ba_max_num_images_direct_sparse_cpu_solver" in info
    results = []
    for i in range(repeats):
        for method in METHODS[i % 3 :] + METHODS[: i % 3]:
            dest = work / f"run-{i + 1}" / method
            dest.parent.mkdir(exist_ok=True)
            scratch = dest.with_suffix(".db")
            shutil.copyfile(db, scratch)
            if digest(scratch) != signatures:
                raise ValueError("The feature database changed")
            start = perf_counter()
            path, stages = solve(
                binary, scratch, sfm / "images", dest, method, settings["selected"], sparse=sparse
            )
            seconds = perf_counter() - start
            scratch.unlink()
            model = pc.Reconstruction(path)
            row = dict(
                method=method,
                repeat=i + 1,
                seconds=seconds,
                stages=stages,
                path=str(path.relative_to(work)),
                databaseSHA256=signatures,
                **quality(model, settings["times"]),
            )
            print(row, flush=True)
            results.append(row)
            save(work / "runs.json", results)
            del model
    return results


def held_out(names, used):
    """Hold back short- and longer-baseline edges on both lenses, never new exposures."""
    pairs = {
        (f"{side}/{a}", f"{side}/{b}")
        for side in "ab"
        for gap in (4, 6, 7, 12, 20, 33)
        for a, b in zip(names, names[gap:])
    }
    return sorted((a, b) for a, b in pairs if (a, b) not in used and (b, a) not in used)


def validate(work, binary, results):
    sfm = work / "sfm"
    names = sorted(p.name for p in (sfm / "images/a").glob("*.jpg"))
    used = {tuple(line.split()) for line in (sfm / "pairs.txt").read_text().splitlines()}
    pairs = held_out(names, used)
    check = work / "test-pairs.txt"
    write_pairs(check, pairs)
    db = work / "validation.db"
    if db.exists():
        raise FileExistsError(db)
    shutil.copyfile(sfm / "features.db", db)
    labels = sorted({name for pair in pairs for name in pair})
    if any(observed_pairs(db, labels, pairs)):
        raise ValueError("Holdout pairs already matched before validation")
    match(Commands(work), binary, db, check, "holdout.log")
    test = list(observed_pairs(db, labels, pairs))
    if not test:
        raise ValueError("No held-out matches were verified")
    common = set(labels)
    for row in results:
        model = pc.Reconstruction(work / row["path"])
        common &= {im.name for im in model.images.values() if im.has_pose}
    subset = [pair for pair in test if pair[0] in common and pair[1] in common]
    for row in results:
        model = pc.Reconstruction(work / row["path"])
        row["holdout"] = score(model, test)
        row["common"] = score(model, subset)
    summary = {}
    prep = json.loads((work / "preparation.json").read_text())
    for method in METHODS:
        rows = [row for row in results if row["method"] == method]
        stats = {
            key: float(np.median([row[key] for row in rows]))
            for key in ("seconds", "captures", "points", "error", "longestGap")
        }
        stats["agreement"] = float(np.median([row["holdout"]["agreement"] for row in rows]))
        stats["throughMapping"] = prep["seconds"] + stats["seconds"]
        summary[method] = stats
    report = {
        "preparation": prep,
        "candidatePairs": len(pairs),
        "verifiedPairs": len(test),
        "evaluatedMatches": sum(len(pair[2]) for pair in test),
        "commonPairs": len(subset),
        "median": summary,
        "runs": results,
    }
    save(work / "comparison.json", report)
    print(json.dumps(summary, indent=2))


def compare_images(work, runs, repeat=1):
    """Same physical times, lens maps and masks. No lens refit after the three solves."""
    from x4.rig_validation import paired_frames

    root = work / f"photos-{repeat}"
    chosen = [row for row in runs if row["repeat"] == repeat]
    groups = [set(paired_frames(pc.Reconstruction(work / row["path"]))) for row in chosen]
    common = sorted(set.intersection(*groups))
    if len(common) < 3:
        raise ValueError("Too few shared captures for matched training")
    split = None
    results = {}
    for row in chosen:
        name = row["method"]
        trial = root / name
        (trial / "sfm/sparse").mkdir(parents=True)
        (trial / "logs").mkdir()
        (trial / "colmap").mkdir()
        (trial / "sfm/sparse/0").symlink_to(work / row["path"], target_is_directory=True)
        for sub in ("raw", "moving", "sampling.json", "sfm/calibrated-rig.json"):
            (trial / sub).symlink_to(work / sub)
        for channel in ("images", "masks"):
            (trial / "colmap" / channel).symlink_to(
                work / "colmap" / channel, target_is_directory=True
            )
        save(trial / "captures.json", common)
        run = Commands(trial)
        run.script("project_views", "model", trial)
        run.script(
            "stereo_seeds",
            "--work",
            trial,
            "--size",
            "384",
            "--stride",
            "3",
            "--max-points",
            "55000",
            "--save-depth",
        )
        run.script("add_seeds", trial)
        run.script(
            "train_x4",
            "--data",
            trial / "colmap-stereo",
            "--out",
            trial / "training",
            "--size",
            "704",
            "--steps",
            "1200",
            "--eval-count",
            "80",
        )
        training = trial / "training"
        check = json.loads((training / "split.json").read_text())
        key = [check[k] for k in ("withheld", "scored", "fully_masked_views")]
        if split is not None and split != key:
            raise ValueError("The three methods must be scored on identical views")
        split = key
        quality_report = json.loads((training / "quality.json").read_text())
        results[name] = {
            "seconds": run.seconds,
            "metrics": quality_report["metrics"],
            "views": check["scored_views"],
            "withheld": check["holdout_capture_indices"],
            "trained": check["train_views"],
        }
        print(name, results[name], flush=True)
        save(root / "images.json", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--train", action="store_true", help="Train a 1200-step preview per method and repeat"
    )
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Repeat count must be positive")
    work = args.out.resolve()
    work.mkdir(parents=True)
    from sfm_report import report

    binary = Path(os.environ.get("SCENE_COLMAP_METAL", METAL)).resolve()
    prepare(args.video, work, binary)
    runs = measure(work, binary, args.repeats)
    validate(work, binary, runs)
    report(work)
    if args.train:
        Commands(work).script("project_views", "both", work)
        for repeat in range(1, args.repeats + 1):
            compare_images(work, runs, repeat)
            report(work)


if __name__ == "__main__":
    main()
