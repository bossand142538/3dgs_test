"""Choose sharp, well-spaced training images while preserving source frame indices."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from source_clock import record_times, timing_record
from video_sampling import holdout_positions


def measure(path):
    frame = cv2.imread(str(path), cv2.IMREAD_REDUCED_GRAYSCALE_2)
    if frame is None:
        raise ValueError(f"Unreadable frame {path}")
    # Compare local detail to local contrast. Suppress isolated hot pixels.
    region = frame[frame.shape[0] // 12 : frame.shape[0] * 11 // 12]
    low = cv2.GaussianBlur(region, (5, 5), 1.3)
    detail = cv2.mean(cv2.absdiff(region, low))[0]
    edges = cv2.mean(cv2.absdiff(low, cv2.GaussianBlur(low, (9, 9), 3)))[0]
    clipped = np.mean((region < 4) | (region > 251))
    return (
        float(detail / (edges + 0.4) * (1 - 0.4 * clipped)),
        cv2.resize(frame, (224, 126), interpolation=cv2.INTER_AREA),
    )


def displacement(previous, current):
    """Robust image motion at thumbnail scale, ignoring moving foreground outliers."""
    corners = cv2.goodFeaturesToTrack(previous, 90, 0.012, 8)
    if corners is None or len(corners) < 10:
        return 0.0
    points, status, error = cv2.calcOpticalFlowPyrLK(
        previous, current, corners, None, winSize=(15, 15), maxLevel=2
    )
    ok = (status[:, 0] > 0) & (error[:, 0] < 22)
    if ok.sum() < 8:
        return 20.0
    delta = np.linalg.norm((points - corners)[ok, 0], axis=1)
    return float(np.percentile(delta, 60))


def keyframes(scores, motion, budget, *, use_quality=True):
    """Select one representative per time/motion bin, including both ends."""
    count = len(scores)
    if budget < 2 or len(motion) != count:
        raise ValueError("Need a positive frame budget and one motion estimate per frame")
    if count <= budget:
        return np.arange(count)
    travel = np.clip(motion, 0, 18)
    # Keep a clock component to preserve slow portions of an orbit.
    position = np.cumsum(0.52 + 0.48 * travel / max(1, np.mean(travel)))
    position = (position - position[0]) / (position[-1] - position[0])
    centers = np.linspace(0, 1, budget)
    cuts = np.searchsorted(position, (centers[:-1] + centers[1:]) / 2)
    # Rapid pans can span multiple motion bins. Leave one distinct frame
    # in each bin without sacrificing either end of the video.
    for i in range(len(cuts)):
        cuts[i] = np.clip(cuts[i], cuts[i - 1] + 1 if i else 1, count - budget + i + 1)
    reserved = holdout_positions(budget)
    chosen = []
    for i, (start, end) in enumerate(zip(np.r_[0, cuts], np.r_[cuts, count], strict=True)):
        if end <= start:
            continue
        quality = np.asarray(scores[start:end])
        distance = np.abs(position[start:end] - centers[i]) * budget
        if i == 0:
            index = 0
        elif i == len(centers) - 1:
            index = end - start - 1
        elif use_quality and i not in reserved:
            index = np.argmax(quality / max(1e-6, np.median(quality)) - 0.015 * distance)
        else:
            index = np.argmin(distance)
        chosen.append(int(start + index))
    return np.asarray(chosen)


def extract(source, work, selection, limit, max_frames, edge):
    started = time.monotonic()
    out = work / "frames"
    out.mkdir(parents=True, exist_ok=True)
    if any(out.glob("*.jpg")):
        raise ValueError("Frame extraction requires an empty directory")
    cv2.setNumThreads(1)
    with tempfile.TemporaryDirectory(dir=work, prefix="decode-") as tmp:
        dest = Path(tmp)
        args = [
            "-protocol_whitelist",
            "file",
            "-format_whitelist",
            "mov,matroska,webm",
            "-i",
            source,
            "-map",
            "0:V:0",
            "-vf",
            f"{selection},scale='min({edge},iw)':'min({edge},ih)':force_original_aspect_ratio=decrease:force_divisible_by=2:flags=lanczos",
            "-fps_mode",
            "vfr",
        ]
        if limit:
            args.extend(["-frames:v", str(limit)])
        clock = dest / "frames.pts"
        args += ["-q:v", "2", "-threads", "5", *record_times(clock), dest / "frame_%05d.jpg"]
        base = ["ffmpeg", "-nostdin", "-v", "error"]
        hardware = sys.platform == "darwin"
        if hardware:
            try:
                subprocess.run([*base, "-hwaccel", "videotoolbox", *args], check=True)
            except subprocess.CalledProcessError:
                for p in dest.glob("frame_*.jpg"):
                    p.unlink()
                hardware = False
        if not hardware:
            subprocess.run([*base, *args], check=True)
        decoded = time.monotonic()
        paths = sorted(dest.glob("frame_*.jpg"))
        if len(paths) < 3:
            raise ValueError("At least three sampled frames are needed")
        scores, motion = [], []
        previous = None
        # Bound queued thumbnails, even for recordings of several hours.
        with ThreadPoolExecutor(5) as pool:
            for offset in range(0, len(paths), 100):
                for sharp, thumb in pool.map(measure, paths[offset : offset + 100]):
                    scores.append(sharp)
                    motion.append(displacement(previous, thumb) if previous is not None else 0.0)
                    previous = thumb
        selected = keyframes(scores, motion, max_frames)
        uniform = keyframes(scores, motion, max_frames, use_quality=False)
        for i in selected:
            paths[i].replace(out / paths[i].name)
        report = dict(
            sampled=len(paths),
            selected=len(selected),
            hardware=hardware,
            decodeSeconds=round(decoded - started, 3),
            analysisSeconds=round(time.monotonic() - decoded, 3),
            meanSharpness=float(np.mean(scores)),
            binCenterSharpness=float(np.mean(np.asarray(scores)[uniform])),
            selectedSharpness=float(np.mean(np.asarray(scores)[selected])),
            medianMotion=float(np.median(motion)),
            first=int(selected[0] + 1),
            last=int(selected[-1] + 1),
        )
        print(json.dumps(report), flush=True)
        report["indices"] = (selected + 1).tolist()
        report.update(timing_record([(clock, len(paths))], selected))
        report["scores"] = scores
        report["motion"] = motion
        (work / "sampling.json").write_text(json.dumps(report, indent=2) + "\n")
        return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("work", type=Path)
    cli.add_argument("--max-frames", type=int, default=448)
    cli.add_argument("--edge", type=int, default=1920)
    cli.add_argument("--selection", default=os.environ.get("SCENE_FRAME_FILTER"))
    cli.add_argument("--limit", type=int, default=int(os.environ.get("SCENE_FRAME_LIMIT", 0)))
    opts = cli.parse_args()
    if not opts.selection:
        cli.error("Provide the sampling filter")
    extract(opts.source, opts.work, opts.selection, opts.limit, opts.max_frames, opts.edge)
