"""Supplement breaks in a physical camera rig with actual intermediate captures."""

from pathlib import Path
from contextlib import closing
from tempfile import TemporaryDirectory
import os
import sqlite3
import json
import subprocess
import sys

import numpy as np
import pycolmap as pc
from source_clock import timing_record
from verify_scene import digest, write_json
from x4.rig_validation import (
    paired_frames,
    quality,
    acceptable,
    deviation,
    keep_measured,
    minimum_support,
    validated,
)

CODE = Path(__file__).resolve().parent


def helper_frames(record, observed, cap=240):
    """Keep the requested time grid for training. Only augment a missing segment."""
    if record.get("clock") != "decoded" or not observed:
        return []
    originals = record["sourceFrames"]
    times = record["times"]
    if (
        len(originals) != len(times)
        or not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
        or np.any(np.diff(originals) <= 0)
    ):
        raise ValueError("Missing or out-of-order lens exposures")
    if len(observed) < 3:
        return []
    n = len(originals)
    gaps = {i for i in range(1, n + 1) if i not in observed}
    intervals = [i for i in range(n - 1) if any(j in gaps for j in range(i, i + 4))]
    if not intervals:
        return []
    # Around 10 Hz locally with a bounded number of additional exposures.
    extras = []
    for i in intervals:
        a, b = originals[i : i + 2]
        pieces = min(b - a, max(2, round((times[i + 1] - times[i]) * 10)))
        extras.extend(round(a + j * (b - a) / pieces) for j in range(1, pieces))
    budget = min(cap, max(12, int(n * 1.25)))
    if len(extras) > budget:
        extras = [extras[i] for i in np.linspace(0, len(extras) - 1, budget).round().astype(int)]
    if set(extras).intersection(originals) or len(set(extras)) != len(extras):
        raise ValueError("Repeated pose support exposure")
    return extras if len(extras) >= 3 else []


def proof(folder, numbers, side, hardware):
    from x4.process import verify_frames

    count = verify_frames(folder)
    stamp = timing_record([(folder / (lens + ".pts"), count) for lens in "ab"], list(range(count)))
    if stamp.get("sourceFrames") != numbers:
        raise ValueError("Unexpected intermediate frame numbers")
    stamp.update(
        selected=count,
        sensorSide=side,
        paired=True,
        hardware=hardware,
        framesSHA256={
            lens: [digest(folder / lens / f"{i:04d}.jpg") for i in range(1, count + 1)]
            for lens in "ab"
        },
    )
    return stamp


def decode(video, folder, numbers, side, run, *, hardware=None):
    from detail_views import selection_filter
    from x4.process import decode_pairs

    expr = selection_filter([(i, number, 0) for i, number in enumerate(numbers)])
    actual = decode_pairs(
        video, folder, expr, ["-frames:v", str(len(numbers))], run, hardware=hardware
    )
    return proof(folder, numbers, side, actual)


def replay(work, video, destination):
    """Recompute the recorded JPEG and clock of each additional physical observation."""
    report = work / "sfm/pose-support.json"
    if not report.exists():
        return 0
    info = json.loads(report.read_text())
    extras = info.get("extra")
    if not extras:
        if info.get("applied"):
            raise ValueError("Missing pose support proof")
        return 0
    sample = json.loads((work / "sampling.json").read_text())
    numbers = helper_frames(sample, set(info["originalIndices"]))

    def run(log, *cmd):
        subprocess.run(cmd, check=True)

    if not numbers or extras != decode(
        video, destination, numbers, sample["sensorSide"], run, hardware=extras["hardware"]
    ):
        raise ValueError("Different 360 pose support exposures")
    return 2 * len(numbers)


def photo(index):
    return f"frame_{index:05d}.jpg"


def extra_pairs(numbers, original_count):
    """Connect extra frames to genuine temporal neighbors in either direction."""
    order = sorted(range(1, len(numbers) + 1), key=lambda i: numbers[i - 1])
    if len(set(numbers)) != len(numbers):
        raise ValueError("Repeated pose support exposure")
    pairs = set()
    for index, i in enumerate(order):
        for gap in (1, 2, 3, 5, 8, 13, 21):
            if index + gap >= len(order):
                break
            j = order[index + gap]
            if i <= original_count and j <= original_count:
                continue
            for lens, other in (("a", "b"), ("b", "a")):
                pairs.add((lens + "/" + photo(i), lens + "/" + photo(j)))
                if gap in (2, 5):
                    pairs.add((lens + "/" + photo(i), other + "/" + photo(j)))
    return pairs


def graph(work, tmp, auxiliary, timeline, total, run, binary):
    """Work on a database snapshot. Reuse all verified original matches and masks."""
    from x4.rig_pairs import write_pairs

    sfm = tmp / "sfm"
    for lens in "ab":
        for sub, end in (("images", ""), ("masks", ".png")):
            folder = sfm / sub / lens
            folder.mkdir(parents=True)
            for idx in range(1, len(timeline) + 1):
                root, local = (work, idx) if idx <= total else (auxiliary, idx - total)
                src = root / "sfm" / sub / lens / (photo(local) + end)
                if not src.is_file():
                    raise ValueError("Missing masked fisheye observation")
                (folder / (photo(idx) + end)).symlink_to(src.resolve())
    db = sfm / "features.db"
    base = work / "sfm/features.db"
    with (
        closing(sqlite3.connect(base.as_uri() + "?mode=ro", uri=True)) as source,
        closing(sqlite3.connect(db)) as target,
    ):
        source.backup(target)
        cameras = dict(
            source.execute(
                "SELECT name,camera_id FROM images WHERE name IN (?,?)",
                tuple(lens + "/" + photo(1) for lens in "ab"),
            )
        )
    for lens in "ab":
        pending = tmp / (lens + ".txt")
        pending.write_text(
            "".join(lens + "/" + photo(i) + "\n" for i in range(total + 1, len(timeline) + 1))
        )
        run(
            "features-" + lens + ".log",
            binary,
            "feature_extractor",
            "--database_path",
            db,
            "--image_path",
            sfm / "images",
            "--image_list_path",
            pending,
            "--ImageReader.mask_path",
            sfm / "masks",
            "--ImageReader.existing_camera_id",
            str(cameras[lens + "/" + photo(1)]),
            "--FeatureExtraction.use_gpu",
            "1",
            "--FeatureExtraction.max_image_size",
            "1600",
            "--SiftExtraction.max_num_features",
            "6000",
        )
    pairs = extra_pairs(timeline, total)
    write_pairs(sfm / "pairs.txt", pairs)
    run(
        "rig.log",
        binary,
        "rig_configurator",
        "--database_path",
        db,
        "--rig_config_path",
        work / "sfm/calibrated-rig.json",
    )
    match(db, sfm / "pairs.txt", run, binary, "match.log")
    return len(pairs)


def match(db, pairs_file, run, binary, log):
    run(
        log,
        binary,
        "matches_importer",
        "--database_path",
        db,
        "--match_list_path",
        pairs_file,
        "--match_type",
        "pairs",
        "--FeatureMatching.use_gpu",
        "1",
        "--FeatureMatching.num_threads",
        "7",
        "--TwoViewGeometry.filter_stationary_matches",
        "1",
    )


def independent(tmp, raw, trial, run, binary):
    """Do not introduce held-out edges in the database until the final fit is finished."""
    from x4.rig_pairs import write_pairs
    from x4.rig_validation import probe, score
    from loop_closure import observed_pairs

    same, new = probe(raw, trial)
    db = tmp / "sfm/features.db"
    links = set(same + new)
    names = sorted({name for pair in links for name in pair})
    checked = tmp / "checks.txt"
    write_pairs(checked, links)
    match(db, checked, run, binary, "holdout.log")
    common = list(observed_pairs(db, names, same))
    additions = list(observed_pairs(db, names, new))
    return dict(
        original=score(raw, common),
        candidate=score(trial, common),
        added=score(trial, additions),
        proposed=len(links),
    )


def solve(tmp, total, run, binary, minimum, seed):
    from x4.refine_lenses import adjust

    destination = tmp / f"solve-{seed}"
    destination.mkdir()
    out = destination / "global"
    out.mkdir()
    args = ["--database_path", tmp / "sfm/features.db", "--image_path", tmp / "sfm/images"]
    run(
        f"global-{seed}.log",
        binary,
        "global_mapper",
        *args,
        "--GlobalMapper.num_threads",
        "5",
        "--GlobalMapper.random_seed",
        str(seed),
        "--GlobalMapper.gp_use_gpu",
        "0",
        "--GlobalMapper.gp_max_num_iterations",
        "50",
        "--GlobalMapper.refine_sensor_from_rig",
        "1",
        "--GlobalMapper.ba_refine_focal_length",
        "0",
        "--GlobalMapper.ba_refine_extra_params",
        "0",
        "--GlobalMapper.track_required_tracks_per_view",
        "1600",
        "--GlobalMapper.ba_ceres_use_gpu",
        "0",
        "--GlobalMapper.ba_ceres_max_num_iterations",
        "32",
        "--GlobalMapper.keep_max_num_tracks",
        "160000",
        "--GlobalMapper.ba_num_iterations",
        "2",
        "--output_path",
        out,
    )
    choices = [p.parent for p in out.glob("*/images.bin")]
    if not choices:
        raise ValueError("Could not connect the supplemental observations")
    best = max(
        choices,
        key=lambda folder: sum(i <= total for i in paired_frames(pc.Reconstruction(folder))),
    )
    tri = destination / "tri"
    tri.mkdir()
    run(
        f"tri-{seed}.log",
        binary,
        "point_triangulator",
        *args,
        "--input_path",
        best,
        "--output_path",
        tri,
        "--Mapper.num_threads",
        "6",
        "--Mapper.ba_refine_sensor_from_rig",
        "0",
        "--Mapper.ba_refine_focal_length",
        "0",
        "--Mapper.ba_refine_extra_params",
        "0",
        "--Mapper.ba_global_max_num_iterations",
        "20",
        "--Mapper.ba_global_max_refinements",
        "2",
        "--Mapper.random_seed",
        str(seed),
    )
    improved = pc.Reconstruction(tri)
    adjust(improved, False)
    keep_measured(improved, total, minimum)
    # A deregistered frame still has an image object in memory. Reload just the supported poses.
    folder = destination / "supported"
    folder.mkdir()
    improved.write(folder)
    return pc.Reconstruction(folder), folder


def propose(tmp, raw, sample, run, binary, info):
    """Only retry geometric failures. The independent matches stay out of every solve."""
    info["minimumSupport"] = minimum_support(info["before"])
    info["attempts"] = []
    for seed in (21, 317, 7919):
        attempt = dict(seed=seed)
        info["attempts"].append(attempt)
        try:
            trial, folder = solve(
                tmp, sample["selected"], run, binary, info["minimumSupport"], seed
            )
            attempt.update(after=quality(trial, sample["times"]), deviation=deviation(raw, trial))
        except (ValueError, RuntimeError) as exc:
            attempt["failed"] = type(exc).__name__
            continue
        if not acceptable(info["before"], attempt["after"], attempt["deviation"]):
            continue
        info.update(attempt)
        # Stop even on rejection. The next solution must never see the test edges.
        info["validation"] = independent(tmp, raw, trial, run, binary)
        if validated(info["validation"]):
            return trial, folder
        break
    return None


def recover(video, work, raw, commands):
    """Keep the first model unless the new path extends it without losing support or stability."""
    from scene_pipeline import mask_people

    sample = json.loads((work / "sampling.json").read_text())
    observed = set(paired_frames(raw))
    numbers = helper_frames(sample, observed)
    if not numbers:
        return raw
    binary = Path(
        os.environ.get(
            "SCENE_COLMAP_METAL",
            CODE.parents[1] / ".tools/colmap-metal-deps/build/src/colmap/exe/colmap",
        )
    )

    def run(log, *args):
        commands("bridge-" + log, *args)

    info = dict(
        applied=False, originalIndices=sorted(observed), before=quality(raw, sample["times"])
    )
    with TemporaryDirectory(dir=work, prefix="pose-support-") as folder:
        tmp = Path(folder)
        auxiliary = tmp / "extra"
        try:
            extra = decode(video, auxiliary / "raw", numbers, sample["sensorSide"], run)
            info["extra"] = extra
            write_json(auxiliary / "sampling.json", extra)
            run("prepare.log", sys.executable, "-u", CODE / "prepare_sfm.py", auxiliary)
            mask_people(auxiliary, run, rig=True)
            timeline = sample["sourceFrames"] + numbers
            info["additionalPairs"] = graph(
                work, tmp, auxiliary, timeline, sample["selected"], run, binary
            )
            result = propose(tmp, raw, sample, run, binary, info)
            if result is not None:
                trial, folder = result
                folder.rename(work / "sfm/sparse/supported")
                raw = trial
                info["applied"] = True
        except (ValueError, RuntimeError, subprocess.CalledProcessError, sqlite3.Error) as exc:
            info["failed"] = type(exc).__name__
            print("Keeping initial rig poses:", exc, flush=True)
    write_json(work / "sfm/pose-support.json", info)
    return raw


def verify(work):
    """Bind a successful retry to its original camera model and actual source exposure IDs."""
    report = work / "sfm/pose-support.json"
    if not report.is_file():
        return
    info = json.loads(report.read_text())
    sample = json.loads((work / "sampling.json").read_text())
    folder = work / "sfm/factory-sparse"
    if not folder.exists():
        folder = work / "sfm/sparse"
    supported = folder / "supported"
    if supported.exists() != info["applied"]:
        raise ValueError("Missing or unexpected corrected rig path")
    if not info["applied"]:
        return
    raw = max(
        (pc.Reconstruction(p.parent) for p in folder.glob("*/images.bin") if p.parent != supported),
        key=lambda m: m.num_reg_frames(),
    )
    trial = pc.Reconstruction(supported)
    indices = sorted(paired_frames(raw))
    if not (
        info["originalIndices"] == indices
        and info["extra"]["sourceFrames"] == helper_frames(sample, set(indices))
        and sorted(paired_frames(trial)) == json.loads((work / "captures.json").read_text())
    ):
        raise ValueError("A temporary or unrelated exposure entered the final rig")
    before = quality(raw, sample["times"])
    after = quality(trial, sample["times"])
    diff = deviation(raw, trial)
    for key, measure in (("before", before), ("after", after), ("deviation", diff)):
        if any(not np.isclose(v, info[key][k], rtol=1e-6, atol=1e-8) for k, v in measure.items()):
            raise ValueError("The saved rig path differs from the reported poses")
    if not acceptable(before, after, diff) or not validated(info["validation"]):
        raise ValueError("The saved pose support did not pass geometric checks")
