"""Use presentation timestamps of the actual decoded frames, including VFR."""

import subprocess
from fractions import Fraction
from functools import lru_cache


@lru_cache(maxsize=1)
def timestamp_flags():
    help_text = subprocess.check_output(
        ["ffmpeg", "-hide_banner", "-h", "full"], text=True, stderr=subprocess.STDOUT
    )
    return "-stats_enc_pre_fmt" in help_text


def record_times(file):
    if not timestamp_flags():
        return []
    return ["-stats_enc_pre", file, "-stats_enc_pre_fmt", "{ni} {ptsi} {tbi}"]


def read_times(path, expected):
    if not path.exists():
        return None
    frames, pts = [], []
    for row in path.read_text().splitlines():
        index, tick, scale = row.split()
        frames.append(int(index) + 1)
        pts.append(int(tick) * Fraction(scale))
    if len(frames) != expected or any(b <= a for a, b in zip(pts, pts[1:])):
        raise ValueError("Expected one strictly increasing timestamp per extracted image")
    return frames, pts


def timing_record(sources, indices, nominal_fps=None):
    """Check all paired images, including candidates discarded by keyframing."""
    clocks = [read_times(path, total) for path, total in sources]
    first = clocks[0]
    if any(clock != first for clock in clocks[1:]):
        raise ValueError("เวลาในแต่ละเฟรมของสองเลนส์ไม่ตรงกัน")
    if first is None:
        result = dict(clock="nominal")
        if nominal_fps is not None:
            result.update(times=[float(i / nominal_fps) for i in indices])
        return result
    frames, pts = first
    return dict(
        clock="decoded",
        startTime=float(pts[0]),
        sourceFrames=[frames[i] for i in indices],
        times=[float(pts[i] - pts[0]) for i in indices],
    )


def capture_times(record):
    """Map the numeric part of the registered image name to the original time."""
    times = record.get("times", [])
    if not times:
        return {}
    ids = range(1, len(times) + 1) if record.get("paired") else record["indices"]
    return dict(zip(ids, times, strict=True))
