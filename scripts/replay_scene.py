"""Independently replay original exposures and exported renders in temporary storage.

Run after verify_scene. The original job is opened read-only. This checks
extraction, native colour observations and presentation independently of the
training process. It does not assume a second optimisation is bit-identical.
"""

import argparse
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from detail_views import exposures, filter_options, prepare, selection_filter, validate_clock
from source_clock import record_times
from verify_scene import digest, inventory, verify


def compare(left, right, description):
    if digest(left) != digest(right):
        raise ValueError(f"Replayed {description} does not match {right.name}")


def compare_initialization(initial, repeated):
    """Check all actual parameters. GPU reduction statistics can differ by an ulp."""
    from removal_proof import FIELDS, NAME

    a, b = (json.loads((p / "summary.json").read_text()) for p in (initial, repeated))
    for key in ("input", "added", "total", "size", "removed"):
        if a.get(key) != b.get(key):
            raise ValueError("The replayed detail seed counts differ")
    sky = "sky-evidence.npz"
    if (initial / sky).exists() or (repeated / sky).exists():
        compare(repeated / sky, initial / sky, "measured sky directions")
    if a["added"] == 0:
        if (initial / NAME).exists() or (repeated / NAME).exists():
            raise ValueError("Unexpected initial checkpoint without any new seeds")
        return 0
    with (
        np.load(initial / NAME, allow_pickle=False) as old,
        np.load(repeated / NAME, allow_pickle=False) as new,
    ):
        for key in (*FIELDS, "color_mode", "active_sh_degree", "max_sh_degree"):
            x, y = old[key], new[key]
            if (
                x.shape != y.shape
                or x.dtype != y.dtype
                or not np.array_equal(x.reshape(-1).view("u1"), y.reshape(-1).view("u1"))
            ):
                raise ValueError(f"The replayed detail seed data differ for {key}")
    return a["total"]


def detail_initialization(work, temporary):
    initial = work / "detail-seeds"
    if not initial.is_dir():
        return None
    split = json.loads((work / "detail/split.json").read_text())
    repeated = temporary / "seed-replay"
    cmd = [
        sys.executable,
        Path(__file__).parent / "x4/detail_seeds.py",
        "--work",
        work,
        "--output",
        repeated,
        "--size",
        str(split["size"]),
        "--height",
        str(split.get("height", split["size"])),
    ]
    if (work / "moving").is_dir() and split.get("detailBudget"):
        cmd.append("--far-field")
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    return compare_initialization(initial, repeated)


def physical_exposures(work, source, temporary):
    """Repeat the physical decode by source frame number, not a second sharpness search."""
    sample = json.loads((work / "sampling.json").read_text())
    if sample.get("clock") != "decoded":
        raise ValueError("Cannot replay physical exposures without exact source timestamps")
    rig = bool(sample.get("paired"))
    indices = range(1, len(sample["indices"]) + 1) if rig else sample["indices"]
    rows = exposures(sample, set(indices))
    if len(rows) != sample["selected"]:
        raise ValueError("Incomplete physical exposure list")
    selection = selection_filter(rows)
    hardware = sample.get("hardware", sys.platform == "darwin")
    command = ["ffmpeg", "-nostdin", "-v", "error"]
    if hardware:
        command += ["-hwaccel", "videotoolbox"]
    command += [
        "-protocol_whitelist",
        "file",
        "-format_whitelist",
        "mov,matroska,webm",
        "-i",
        source,
    ]
    if not rig:
        mode = json.loads((work / "timings.json").read_text())["mode"]
        edge = 1920 if mode in ("detail", "ultra") or "motionSampling" in sample else 1600
        selection += f",scale='min({edge},iw)':'min({edge},ih)':force_original_aspect_ratio=decrease:force_divisible_by=2:flags=lanczos"
    streams = ("a", "b") if rig else ("perspective",)
    for i, label in enumerate(streams):
        folder = temporary / label
        folder.mkdir()
        command += [
            "-map",
            f"0:V:{i}",
            *filter_options(selection, folder / "clock"),
            "-fps_mode",
            "vfr",
            "-frames:v",
            str(len(rows)),
            "-q:v",
            "2",
            "-threads",
            "3" if rig else "5",
            *record_times(folder / "clock"),
            folder / "%06d.jpg",
        ]
    subprocess.run(command, check=True)
    for label in streams:
        folder = temporary / label
        validate_clock(folder / "clock", rows)
        for i, (idx, _, _) in enumerate(rows, 1):
            ref = (
                work / "raw" / label / f"{idx:04d}.jpg"
                if rig
                else work / "frames" / f"frame_{idx:05d}.jpg"
            )
            compare(folder / f"{i:06d}.jpg", ref, "recorded exposure")
    return len(streams) * len(rows)


def color_targets(work, source, temporary):
    folder = work / "observations"
    if not folder.is_dir():
        return 0
    spec = json.loads((folder / "summary.json").read_text())
    dest = temporary / "decoded"
    with redirect_stdout(sys.stderr):
        prepare(source, work, dest, spec["width"], spec["height"])
    compare(dest / "manifest.json", folder / "manifest.json", "full-resolution observations")
    return spec["views"]


def exported_views(job, temporary, source=None):
    import pycolmap
    from x4.render_flight import render_thumbnails

    work, scene = job / "reconstruction", job / "scene"
    meta = json.loads((scene / "scene.json").read_text())
    option = json.loads((work / "selection.json").read_text())["checkpoint"]
    if (
        option not in {"repaired", "cleanup", "balanced"}
        or option != meta["automatic"]["selectedStage"]
    ):
        raise ValueError("Unknown export checkpoint")
    checkpoint = work / option / "trained_model_params.npz"
    data = work / "colmap"
    registered = pycolmap.Reconstruction(data / "sparse")
    by_name = {im.name: im for im in registered.images.values()}
    shots = meta["shots"]
    views = [by_name[s["name"]] for s in shots]
    display = meta["automatic"].get("display")
    if (work / "source-review.html").is_file():
        from source_review import review

        stage = "detail" if (work / "detail").is_dir() else "training"
        split = json.loads((work / stage / "split.json").read_text())
        photo_check = temporary / "source-review.html"
        review(work, checkpoint, split, display, photo_check)
        compare(photo_check, work / photo_check.name, "photo comparison")
    for shot, thumb in zip(
        shots,
        render_thumbnails(checkpoint, registered, views, side=720, display=display),
        strict=True,
    ):
        buf = io.BytesIO()
        thumb.save(buf, format="WEBP", quality=84)
        if hashlib.sha256(buf.getvalue()).hexdigest() != digest(scene / shot["image"]):
            raise ValueError(f"Gallery image did not come from the selected model: {shot['image']}")
    rig = meta["automatic"]["camera"] == "x4"
    seconds = np.clip(meta["video"]["duration"] * (0.85 if rig else 0.4), 5, 32)
    edge = (
        1920
        if (work / "observations").is_dir()
        else min(1600, max(960, int(1.25 * meta["models"][0]["evalSize"])))
    )
    out = temporary / "film"
    recorded = json.loads((scene / "preview-camera.json").read_text())
    sensor = (recorded.get("guidance") or {}).get("horizon")
    if sensor and source is None:
        raise ValueError("Replay needs the original X4 motion samples")
    subprocess.run(
        [
            sys.executable,
            Path(__file__).parent / "x4/render_flight.py",
            "--data",
            data,
            "--checkpoint",
            checkpoint,
            "--out-dir",
            out,
            "--automatic",
            *(["--flight-source", source] if sensor else []),
            "--view",
            "a_mid" if rig else ".",
            "--seconds",
            str(float(seconds)),
            "--long-edge",
            str(edge),
            *(["--display", work / "display.json"] if display else []),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    for name in ("preview-camera.json", "preview.mp4", "preview.jpg", "preview-contact.jpg"):
        compare(out / name, scene / name, "automatic camera flight")
    frames = json.loads((out / "preview-camera.json").read_text())["frames"]
    return dict(checkpointSHA256=digest(checkpoint), thumbnails=len(shots), frames=frames)


def replay(job, original=None):
    verified = verify(job, original)
    work = job / "reconstruction"
    source = original or job / "source" / verified["source"]
    initial = inventory(job / "scene")
    with TemporaryDirectory(prefix="studio-replay-") as folder:
        tmp = Path(folder)
        decoded = physical_exposures(work, source, tmp)
        from x4.rig_support import replay as replay_poses
        support = replay_poses(work, source, tmp / "pose-support")
        targets = color_targets(work, source, tmp)
        seeds = detail_initialization(work, tmp)
        outputs = exported_views(job, tmp, source)
        proof = work / "observation-proof.html"
        if proof.is_file():
            from observed_tracks import verify_tracks

            verify_tracks(work, inspection=tmp / proof.name)
            compare(tmp / proof.name, proof, "source inspection report")
    if inventory(job / "scene") != initial or verify(job, original) != verified:
        raise ValueError("The job changed during replay")
    return dict(
        sourceSHA256=verified["sourceSHA256"],
        physicalFrames=decoded,
        additionalPoseFrames=support,
        highResolutionViews=targets,
        verifiedInitialSplats=seeds,
        verifiedOutputs=outputs,
        identicalBytes=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--original", type=Path)
    options = cli.parse_args()
    print(json.dumps(replay(options.folder.resolve(), options.original), indent=2))
