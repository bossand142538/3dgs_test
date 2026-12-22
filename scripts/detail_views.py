"""Re-decode the exact registered exposures for photometric training.

Registration, tracking masks and stereo stay on their original grids. There
is just one interpolation from the decoded sensor to each finer pinhole grid.
Never use a guessed frame rate to transfer poses onto different exposures.
"""

import argparse
import copy
import json
import subprocess
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from itertools import groupby, pairwise
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import pycolmap
from mask_video import undistort_map
from observation_manifest import record as record_observations
from source_clock import read_times, record_times
from x4.lens_projection import make_maps


def exposures(record, registered):
    frames = record["sourceFrames"]
    ids = range(1, len(frames) + 1) if record.get("paired") else record["indices"]
    times = record["times"]
    rows = [
        (idx, frame, record["startTime"] + stamp)
        for idx, frame, stamp in zip(ids, frames, times, strict=True)
        if idx in registered
    ]
    if (
        not rows
        or len(rows) != len(registered)
        or rows[0][1] < 1
        or any(a[1] >= b[1] or a[2] >= b[2] for a, b in pairwise(rows))
    ):
        raise ValueError("Registered captures do not match the decoded source timeline")
    return rows


def selection_filter(rows):
    # if() evaluates only the chosen branch in FFmpeg. Split the sorted runs
    # by their *source frame number*, keeping both depth and lookup logarithmic.
    terms = []
    starts = []
    for _, group in groupby(enumerate(rows), lambda pair: pair[1][1] - pair[0]):
        frames = [row[1] - 1 for _, row in group]
        starts.append(frames[0])
        if len(frames) == 1:
            terms.append(f"eq(n,{frames[0]})")
        else:
            terms.append(f"between(n,{frames[0]},{frames[-1]})")

    def branch(lo, hi):
        if hi - lo == 1:
            return terms[lo]
        mid = (lo + hi) // 2
        left, right = branch(lo, mid), branch(mid, hi)
        if hi - lo <= 4:
            return f"({left}+{right})"
        return f"if(lt(n,{starts[mid]}),{left},{right})"

    if not terms:
        raise ValueError("No captures to select")
    return f"select='{branch(0, len(terms))}'"


@lru_cache(maxsize=1)
def _file_option():
    # FFmpeg before 7 used a dedicated script option. It has since been
    # removed in favour of loading option values with the -/ prefix.
    help_text = subprocess.check_output(
        ["ffmpeg", "-hide_banner", "-h", "full"], text=True, stderr=subprocess.STDOUT
    )
    return "-filter_script:v" if "-filter_script" in help_text else "-/filter:v"


def filter_options(expression, clock):
    """Keep large frame lists below the OS limit for one exec argument."""
    if len(expression) < 92 * 1024:
        return ["-vf", expression]
    script = clock.with_name(clock.name + ".filter")
    script.write_text(expression, encoding="ascii")
    return [_file_option(), script]


def validate_clock(clock, rows):
    observed = read_times(clock, len(rows))
    if observed is None:
        raise ValueError("Missing timestamps for the full-resolution exposures")
    frames, pts = observed
    for (index, expected, t), frame, p in zip(rows, frames, pts, strict=True):
        if frame != expected or abs(t - float(p)) > 1e-6:
            raise ValueError(f"Full-resolution frame or time mismatch at capture {index}")


def read_ppm(pipe):
    if pipe.readline() != b"P6\n":
        raise EOFError("Expected another RGB frame from FFmpeg")
    w, h = map(int, pipe.readline().split())
    if min(w, h) < 1 or pipe.readline() != b"255\n":
        raise ValueError("Expected nonempty 8-bit RGB")
    pixels = np.empty((h, w, 3), np.uint8)
    if pipe.readinto(pixels) != pixels.nbytes:
        raise EOFError("Incomplete RGB frame from FFmpeg")
    return pixels


def decode(source, stream, rows, clock, hardware, maps, write):
    args = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        *(["-hwaccel", "videotoolbox"] if hardware else []),
        "-protocol_whitelist",
        "file",
        "-format_whitelist",
        "mov,matroska,webm",
        "-i",
        source,
        "-map",
        f"0:V:{stream}",
        *filter_options(selection_filter(rows), clock),
        "-fps_mode",
        "passthrough",
        "-frames:v",
        str(len(rows)),
        "-c:v",
        "ppm",
        "-pix_fmt",
        "rgb24",
        "-threads",
        "3",
        *record_times(clock),
        "-f",
        "image2pipe",
        "pipe:1",
    ]
    with subprocess.Popen(args, stdout=subprocess.PIPE) as ffmpeg, ThreadPoolExecutor(4) as pool:
        queue = deque()
        size = None
        try:
            for idx, _, _ in rows:
                if len(queue) == 5:
                    queue.popleft().result()
                rgb = read_ppm(ffmpeg.stdout)
                h, w = rgb.shape[:2]
                if size is None:
                    size = (w, h)
                    project = maps(size)
                if size != (w, h):
                    raise ValueError("The decoded sensor size changed mid-recording")
                queue.append(pool.submit(write, idx, rgb, project))
            for pending in queue:
                pending.result()
            if ffmpeg.stdout.read(1):
                raise ValueError("Extra exposures in full-resolution decode")
            if code := ffmpeg.wait():
                raise subprocess.CalledProcessError(code, args)
        finally:
            if ffmpeg.poll() is None:
                ffmpeg.terminate()
            ffmpeg.stdout.close()
    validate_clock(clock, rows)
    return size


def perspective_map(raw, corrected, source_size, target_size):
    sensor, target = copy.deepcopy(raw), copy.deepcopy(corrected)
    if abs(source_size[0] * sensor.height / source_size[1] - sensor.width) > 3:
        raise ValueError("Source orientation does not match the registered sensor")
    sensor.rescale(*source_size)
    target.rescale(*target_size)
    return cv2.convertMaps(undistort_map(sensor, target), None, cv2.CV_16SC2)


def write_image(path, rgb, mapping):
    view = cv2.remap(rgb, *mapping, cv2.INTER_LANCZOS4)
    success = cv2.imwrite(
        str(path),
        cv2.cvtColor(view, cv2.COLOR_RGB2BGR),
        [
            cv2.IMWRITE_JPEG_QUALITY,
            98,
            cv2.IMWRITE_JPEG_SAMPLING_FACTOR,
            cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444,
        ],
    )
    if not success:
        raise OSError(f"Cannot store {path}")


def prepare(source, work, output, width, height):
    start = time.monotonic()
    cv2.setNumThreads(1)
    record = json.loads((work / "sampling.json").read_text())
    rig = bool(record.get("paired"))
    model = pycolmap.Reconstruction(work / "colmap/sparse")
    images = {im.name: im.camera_id for im in model.images.values()}
    times = {int(Path(name).stem.split("_")[-1]) for name in images}
    rows = exposures(record, times)
    dest = output / "images"
    dest.mkdir(parents=True, exist_ok=False)
    for folder in {Path(name).parent for name in images}:
        (dest / folder).mkdir(exist_ok=True)
    if rig:
        if width != height:
            raise ValueError("Each virtual X4 view must be square")
        lenses = json.loads((work / "sfm/calibrated-rig.json").read_text())[0]["cameras"]
    else:
        raw = pycolmap.Reconstruction(work / (work / "sparse-model.txt").read_text().strip())
        physical = {im.name: im.camera_id for im in raw.images.values()}

    streams = []
    with TemporaryDirectory(dir=output) as temp:
        for i, lens in enumerate("ab" if rig else [""]):

            def maps(size, i=i):
                if rig:
                    sensor = record.get("sensorSide") or size[0]
                    if size != (sensor, sensor) or (streams and size != streams[0]["sensor"]):
                        raise ValueError("Lens dimensions differ from the original physical pair")
                    grids = make_maps(lenses[i]["camera_params"], width, sensor_side=sensor)
                    return {key: m for key, (m, _, _) in grids.items()}
                pairs = {(physical[name], cam) for name, cam in images.items()}
                return {
                    (c, m): perspective_map(raw.cameras[c], model.cameras[m], size, (width, height))
                    for c, m in pairs
                }

            def write(idx, rgb, project, lens=lens):
                name = f"frame_{idx:05}.jpg"
                if rig:
                    for key, mapping in project.items():
                        path = f"{lens}_{key}/{name}"
                        if path in images:
                            write_image(dest / path, rgb, mapping)
                else:
                    write_image(dest / name, rgb, project[physical[name], images[name]])

            clock = Path(temp) / f"stream{i}.pts"
            hardware = sys.platform == "darwin"
            try:
                size = decode(source, i, rows, clock, hardware, maps, write)
            except (subprocess.CalledProcessError, EOFError):
                if not hardware:
                    raise
                hardware = False
                clock.unlink(missing_ok=True)
                size = decode(source, i, rows, clock, False, maps, write)
            streams.append(dict(sensor=size, hardware=hardware, verifiedExposures=len(rows)))
    manifest = record_observations(output, source, work, rows, images)
    result = dict(
        streams=streams,
        width=width,
        height=height,
        views=len(images),
        manifestSHA256=manifest,
        resampling="decoded RGB to rectified pixels, Lanczos4, JPEG 98 4:4:4",
        seconds=round(time.monotonic() - start, 3),
    )
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--size", type=int, required=True)
    p.add_argument("--height", type=int, required=True)
    a = p.parse_args()
    prepare(a.source, a.work, a.output, a.size, a.height)
