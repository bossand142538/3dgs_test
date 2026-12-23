"""Identify real exposures reserved for reporting in both reconstructions."""

import math
from source_clock import capture_times
from x4.stereo_seeds import capture


def _report(split, clock):
    if clock.get("clock") != "decoded":
        raise ValueError("A shared test needs original presentation timestamps")
    times = capture_times(clock)
    frames = clock.get("sourceFrames", [])
    if (
        not times
        or not math.isfinite(clock.get("startTime", float("nan")))
        or len(times) != len(frames)
        or len(times) != len(clock["times"])
        or not all(isinstance(f, int) and f > 0 for f in frames)
        or not all(math.isfinite(t) for t in times.values())
        or any(b <= a for a, b in zip(frames, frames[1:]))
        or any(b <= a for a, b in zip(clock["times"], clock["times"][1:]))
    ):
        raise ValueError("Invalid frame sequence")
    held = sorted(split["holdout_capture_indices"])
    if len(held) != len(set(held)) or not set(held) <= times.keys():
        raise ValueError("Ambiguous or missing holdout timestamps")
    # Partition separately before intersecting. Dropping a single image can
    # swap all following test and model-selection captures.
    tested = set(held[::2])
    usable = set(split["withheld"]) - set(split["fully_masked_views"])
    views = {name for name in usable if capture(name) in tested}
    exposures = dict(zip(times, zip(frames, times.values(), strict=True), strict=True))
    return views, exposures, sorted(tested)


def common_test_views(previous, current, previous_clock, clock):
    """Same source file, both full splits and raw images are verified by the caller."""
    a, first, before = _report(previous, previous_clock)
    b, second, after = _report(current, clock)
    if previous_clock.get("startTime") != clock.get("startTime") or first != second:
        raise ValueError("Different decoded exposure sequences")
    names = a & b
    if not names:
        raise ValueError("No shared reporting views")
    indices = sorted({capture(name) for name in names})
    return names, {
        "previousTest": before,
        "currentTest": after,
        "times": indices,
        "sourceFrames": [second[i][0] for i in indices],
        "seconds": [second[i][1] for i in indices],
        "previousUsable": len(a),
        "currentUsable": len(b),
        "comparedViews": len(names),
    }
