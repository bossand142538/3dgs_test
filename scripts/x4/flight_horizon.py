"""Estimate a steady up direction for a calibrated X4 route from accelerometer samples.

Read only the X4 trailer index and a short interval from the motion record. This
affects the preview camera only, never the SfM poses, training views or scores.
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
from x4.calibration import fields

# X4 trailer record layout: telemetry-parser/src/insta360/{mod,record}.rs
# https://github.com/AdrianEddy/telemetry-parser/tree/master/src/insta360
SENSOR = np.dtype([("clock", "<u8"), ("accel", "<u2", 3), ("rotation", "<u2", 3)])


def samples(source, start, stop):
    """Read a bounded region of the X4's raw 20-byte motion stream."""
    with Path(source).open("rb") as stream:
        size = stream.seek(0, 2)
        if size < 78 or not 0 <= start < stop:
            raise ValueError("Invalid X4 motion interval")
        stream.seek(-78, 2)
        tag, kind, length = struct.unpack("<BBI", stream.read(6))
        extra, version = struct.unpack_from("<II", stream.read(72), 32)
        if (
            version != 3 or kind or tag or not 10 <= length <= 4096 or length % 10
            or not length + 78 <= extra <= size
        ):
            raise ValueError("Unsupported X4 motion table")
        stream.seek(-78 - length, 2)
        table = {
            key: (n, offset)
            for key, _format, n, offset in struct.iter_unpack("<BBII", stream.read(length))
            if key and 0 < n <= extra - 78 - length - offset
        }
        n, offset = table[1]
        if n > 2**20:
            raise ValueError("Unexpected X4 header length")
        stream.seek(size - extra + offset)
        info = fields(stream.read(n))
        if info.get(2) != b"Insta360 X4" or info.get(80) != 1 or type(info.get(24)) != int:
            raise ValueError("Unsupported X4 lens orientation or clock")
        base = info[24]
        length, offset = table[3]
        count, remainder = divmod(length, SENSOR.itemsize)
        if remainder or count < 100:
            raise ValueError("Invalid X4 motion record length")
        origin = size - extra + offset

        def lower_bound(seconds):
            key = base + round(seconds * 1e6)
            left, right = 0, count
            while left < right:
                mid = (left + right) // 2
                stream.seek(origin + mid * SENSOR.itemsize)
                value = struct.unpack("<Q", stream.read(8))[0]
                if value < key:
                    left = mid + 1
                else:
                    right = mid
            return left

        first, last = lower_bound(start - 0.25), lower_bound(stop + 0.25)
        if not 100 <= last - first <= 2_500_000:
            raise ValueError("No usable X4 samples for this section")
        stream.seek(origin + first * SENSOR.itemsize)
        data = np.fromfile(stream, dtype=SENSOR, count=last - first)
    times = (data["clock"].astype(float) - base) / 1e6
    delta = np.diff(times)
    if len(data) != last - first or np.min(delta) < 0 or not 0.0005 <= np.median(delta) <= 0.002:
        raise ValueError("Unexpected X4 sensor sampling clock")
    return times, data["accel"].astype(float) - 32768


def estimate(times, accel, clock, c2w):
    """Combine many poses robustly to avoid tilting the horizon on abrupt motion."""
    # The centre of selected exposures is a few ms later than their frame start.
    # A trimmed interval damps vibration without averaging over whole camera turns.
    ends = np.searchsorted(times, clock + 0.20)
    starts = np.searchsorted(times, clock - 0.15)
    total = np.vstack([np.zeros((1, 3)), np.cumsum(accel, axis=0)])
    observed = (total[ends] - total[starts]) / np.maximum(1, ends - starts)[:, None]
    # Express gravity in the calibrated first (a_mid) lens, then rotate to world.
    gravity = np.einsum("nij,nj->ni", c2w, -observed[:, [2, 0, 1]])
    length = np.linalg.norm(gravity, axis=1)
    valid = ((ends - starts) >= 40) & (length > 1)
    if np.count_nonzero(valid) < max(8, len(clock) * 0.70):
        raise ValueError("Insufficient matching accelerometer times")
    normalized = gravity[valid] / length[valid, None]
    down = np.median(normalized, axis=0)
    if np.linalg.norm(down) < 0.8:
        raise ValueError("No consistent down vector")
    down /= np.linalg.norm(down)
    error = np.degrees(np.arccos(np.clip(normalized @ down, -1, 1)))
    if np.median(error) > 9 or np.percentile(error, 90) > 22:
        raise ValueError("Orientation disagrees across the calibrated route")
    return down, {
        "source": "X4 accelerometer",
        "captures": len(normalized),
        "median_deg": round(float(np.median(error)), 3),
        "p90_deg": round(float(np.percentile(error, 90)), 3),
    }


def horizon(source, clock, c2w):
    """Unsupported or inconsistent metadata leaves the optical path available."""
    try:
        times, accel = samples(source, float(clock[0]), float(clock[-1]))
        return estimate(times, accel, np.asarray(clock), c2w)
    except (OSError, KeyError, ValueError, IndexError, TypeError, struct.error, OverflowError):
        return None, None
