"""Reconstruct calibrated X4 cameras and project the two lenses for CUDA 3DGS."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pycolmap as pc

SCRIPTS = Path(__file__).resolve().parents[1]
X4 = SCRIPTS / "x4"
sys.path.insert(0, str(SCRIPTS))
from video_sampling import rate_sampling_plan
from x4.calibration import lens_parameters


def run(script, *args):
    subprocess.run([sys.executable, "-u", str(script), *map(str, args)], check=True)


def json_write(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def probe(source):
    data = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v", "-show_streams",
        "-show_format", "-of", "json", str(source),
    ]))
    streams = data["streams"]
    if len(streams) != 2 or any(
        s["width"] != s["height"] or s["width"] != streams[0]["width"]
        for s in streams
    ):
        raise ValueError("Expected two equal, square X4 lens streams in the original INSV")
    for key in ("avg_frame_rate", "nb_frames", "start_time"):
        if streams[0].get(key) != streams[1].get(key):
            raise ValueError(f"The two INSV lens streams disagree on {key}")
    lens_parameters(source)
    return data


def extract(source, work, selection):
    for lens in "ab":
        (work / "raw" / lens).mkdir(parents=True, exist_ok=True)
    help_text = subprocess.check_output(
        ["ffmpeg", "-hide_banner", "-h", "full"], stderr=subprocess.STDOUT
    )
    modern_sync = b"-fps_mode" in help_text
    args = ["-threads", "4", "-i", str(source), "-filter_threads", "2"]
    if not modern_sync:
        args += ["-vsync", "vfr"]
    for i, lens in enumerate("ab"):
        args += [
            "-map", f"0:v:{i}", "-vf", selection + ",scale=3840:3840",
            *(["-fps_mode", "vfr"] if modern_sync else []),
            "-q:v", "2", "-threads", "2", str(work / "raw" / lens / "%04d.jpg"),
        ]
    ffmpeg = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y"]
    if sys.platform.startswith("linux"):
        # H100 and some other runtime images may lack a compatible NVDEC/FFmpeg build.
        decoded = subprocess.run([*ffmpeg, "-hwaccel", "cuda", *args]).returncode == 0
        if decoded:
            return "NVDEC"
        print("NVDEC unavailable; retrying both lens streams with software decoding.", flush=True)
    subprocess.run(ffmpeg + args, check=True)
    return "software"


def run_stage(name, operation, *args, **kwargs):
    return operation(*args, **kwargs)


def match(work, threads, device, stage=run_stage):
    sfm = work / "sfm"
    database = sfm / "features.db"
    # A partially written rig/database cannot be reused after a failed match attempt.
    # Keep the unsuccessful database available for inspection until a retry succeeds.
    fresh = sfm / "features.next.db"
    if fresh.exists():
        fresh.unlink()
    gpu = device == pc.Device.cuda
    extraction = pc.FeatureExtractionOptions(
        use_gpu=gpu, max_image_size=1600, num_threads=threads
    )
    extraction.sift.max_num_features = 6000
    stage("feature_extraction", pc.extract_features,
        fresh, sfm / "images", camera_mode=pc.CameraMode.PER_FOLDER,
        reader_options=pc.ImageReaderOptions(
            camera_model="OPENCV_FISHEYE", mask_path=str(sfm / "masks")
        ),
        extraction_options=extraction, device=device,
    )
    db = pc.Database.open(fresh)
    try:
        stage("rig_configuration", pc.apply_rig_config, pc.read_rig_config(sfm / "calibrated-rig.json"), db)
    finally:
        db.close()
    stage("feature_matching", pc.match_image_pairs,
        fresh, matching_options=pc.FeatureMatchingOptions(use_gpu=gpu, num_threads=threads),
        pairing_options=pc.ImportedPairingOptions(match_list_path=str(sfm / "pairs.txt")),
        verification_options=pc.TwoViewGeometryOptions(filter_stationary_matches=True),
        device=device,
    )
    fresh.replace(database)


def map_cameras(work, threads):
    sfm = work / "sfm"
    sparse = sfm / "sparse"
    sparse.mkdir(exist_ok=True)
    options = pc.IncrementalPipelineOptions(
        num_threads=threads, ba_refine_sensor_from_rig=True, ba_refine_focal_length=False,
        ba_refine_extra_params=False, ba_global_frames_ratio=1.25, ba_global_points_ratio=1.3,
        ba_global_max_num_iterations=35, ba_global_max_refinements=2, random_seed=21,
    )
    models = pc.incremental_mapping(sfm / "features.db", sfm / "images", sparse, options)
    if not models:
        raise RuntimeError("COLMAP could not recover a connected camera trajectory")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--fps", type=float, default=3.0)
    parser.add_argument("--stereo-stride", type=int, default=3, help="0 disables stereo initialization")
    parser.add_argument("--sfm-device", choices=["auto", "cuda", "cpu"], default="auto")
    args = parser.parse_args()
    if not 0 < args.fps <= 30 or args.stereo_stride < 0:
        parser.error("fps must be in (0, 30], stereo stride >= 0")
    source, work = args.source.resolve(), args.work.resolve()
    data = probe(source)
    work.mkdir(exist_ok=True, parents=True)
    flags = work / ".colab-preparation"
    flags.mkdir(exist_ok=True)
    with source.open("rb") as f:
        f.seek(max(0, source.stat().st_size - 2**20))
        fingerprint = hashlib.sha256(f.read()).hexdigest()
    identity = dict(name=source.name, size=source.stat().st_size, tail_sha256=fingerprint,
                    fps=args.fps, stereo_stride=args.stereo_stride)
    config = flags / "input.json"
    if config.exists() and json.loads(config.read_text()) != identity:
        raise ValueError("This work directory belongs to a different input/configuration; use a new directory")
    json_write(config, identity)

    def stage(name, operation):
        marker = flags / f"{name}.json"
        if marker.exists():
            return json.loads(marker.read_text())["result"]
        print(f"Preparing: {name}", flush=True)
        start = time.monotonic()
        result = operation()
        json_write(marker, {"result": result, "seconds": round(time.monotonic() - start, 2)})
        return result

    threads = min(12, len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1)
    device = pc.Device.cuda if (args.sfm_device == "cuda" or (args.sfm_device == "auto" and pc.has_cuda)) else pc.Device.cpu
    selection, rate = rate_sampling_plan(data["streams"][0], args.fps)
    decoder = stage("decode", lambda: extract(source, work, selection))
    left, right = (sorted(p.name for p in (work / "raw" / lens).glob("*.jpg")) for lens in "ab")
    if left != right or len(left) < 3:
        raise ValueError("Too few synchronized fisheye frames for reconstruction")
    stage("fisheye", lambda: run(X4 / "prepare_sfm.py", work))
    stage("factory-rig", lambda: run(X4 / "set_rig.py", work, source))
    stage("people", lambda: run(SCRIPTS / "colab/prepare_masks.py", work))
    stage("features-and-matches", lambda: match(work, threads, device))
    stage("mapping", lambda: map_cameras(work, threads))
    models = [pc.Reconstruction(p.parent) for p in (work / "sfm/sparse").glob("*/images.bin")]
    if not models:
        raise RuntimeError("Missing sparse reconstruction")
    model = max(models, key=lambda m: m.num_reg_frames())
    captures = sorted(int(Path(im.name).stem.split("_")[-1]) for im in model.images.values()
                      if im.name.startswith("a/") and im.has_pose)
    if len(captures) < 3 or model.num_points3D() < 32:
        raise RuntimeError("Insufficient registered captures or scene points for 3DGS")
    json_write(work / "captures.json", captures)
    print(f"Registered {len(captures)}/{len(left)} captures, {model.num_points3D()} points", flush=True)
    for phase in ("images", "masks", "model"):
        stage("project-" + phase, lambda p=phase: run(X4 / "project_views.py", p, work))
    if args.stereo_stride:
        stage("stereo", lambda: run(X4 / "stereo_seeds.py", "--work", work, "--size", 384,
                                    "--stride", args.stereo_stride, "--workers", min(4, threads)))
    projected = pc.Reconstruction(work / "colmap/sparse")
    if projected.num_reg_images() != 10 * len(captures) or projected.num_points3D() < 32:
        raise RuntimeError("Incomplete pinhole model after projecting the registered rig")
    summary = dict(
        source=source.name, input_bytes=source.stat().st_size, seconds=float(data["format"]["duration"]),
        sample_fps=rate, sampled_captures=len(left), registered_captures=len(captures),
        projected_views=projected.num_reg_images(), sparse_points=model.num_points3D(),
        reprojection_error_px=model.compute_mean_reprojection_error(),
        video_decoder=decoder, sfm_device=device.name, pycolmap=pc.__version__,
        stereo_seeds=(work / "stereo/seeds.npz").is_file(),
        stage_seconds={p.stem: json.loads(p.read_text())["seconds"] for p in flags.glob("*.json") if p != config},
    )
    json_write(work / "preparation.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
