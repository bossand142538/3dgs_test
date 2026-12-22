"""Adapt automatic video sampling to motion before masking and camera fitting."""

import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from video_sampling import rate_sampling_plan, sampling_plan

EXTRACT = Path(__file__).with_name("auto_frames.py")
# Motion is measured in the common 224 x 126 image used by auto_frames.
THUMB_WIDTH = 224
RATES = {"preview": 4, "surface": 5, "detail": 8}
LIMITS = {"preview": 176, "surface": 300, "detail": 448}


def spacing(sample):
    """Estimate accumulated travel between the selected exposures, including skipped frames."""
    motion = np.asarray(sample.get("motion", []), dtype=float)
    ids = np.asarray(sample.get("indices", []))
    if (
        sample.get("clock") != "decoded"
        or motion.ndim != 1
        or len(motion) != sample.get("sampled")
        or not np.isfinite(motion).all()
        or ids.ndim != 1
        or len(ids) != sample.get("selected")
        or len(ids) < 48
        or ids.dtype.kind not in "iu"
        or ids[0] < 1
        or ids[-1] > len(motion)
        or not np.all(ids[1:] > ids[:-1])
    ):
        return None
    # Match the robust displacement cap in keyframes(). A track loss should
    # not dominate the entire film. One isolated cut should not force a retry.
    path = np.cumsum(np.clip(motion, 0, 18))
    gaps = np.diff(path[ids - 1])
    return float(np.percentile(gaps, 90)) / THUMB_WIDTH


def prefer_denser(first, alternate, fps):
    """A second decode must add measured views and preserve the span of the original clip."""
    old, new = spacing(first), spacing(alternate)
    if old is None or new is None or new >= old or alternate["selected"] <= first["selected"]:
        return False
    for sample in (first, alternate):
        times = np.asarray(sample.get("times", []), dtype=float)
        if (
            times.shape != (sample["selected"],)
            or not np.isfinite(times).all()
            or not np.all(np.diff(times) > 0)
        ):
            return False
    return (
        alternate["times"][0] <= first["times"][0] + 1 / fps
        and alternate["times"][-1] >= first["times"][-1] - 1 / fps
    )


def capture(source, work, mode, probe, run, frame_count=None, frame_rate=None):
    stream = probe["streams"][0]

    def decode(folder, selection, maximum, kind, log):
        run(
            log,
            sys.executable,
            "-u",
            EXTRACT,
            source,
            folder,
            "--selection",
            selection,
            "--limit",
            str(maximum),
            "--edge",
            "1920" if kind == "detail" else "1600",
            "--max-frames",
            str(maximum or LIMITS[kind]),
        )
        return json.loads((folder / "sampling.json").read_text())

    if frame_count is not None:
        selection, maximum, fps = sampling_plan(
            stream, float(probe["format"]["duration"]), frame_count
        )
        return decode(work, selection, maximum, mode, "extract.log"), fps
    selection, fps = rate_sampling_plan(stream, frame_rate or RATES[mode])
    first = decode(work, selection, 0, mode, "extract.log")
    if frame_rate is not None or mode == "detail":
        return first, fps
    gap = spacing(first)
    if gap is None or gap < 0.08:
        return first, fps
    selection, rate = rate_sampling_plan(stream, RATES["detail"])
    if rate <= fps and first["sampled"] == first["selected"]:
        return first, fps

    # Before the expensive SfM pass, read actual frames at the detailed
    # capture cadence. All original files stay intact if this attempt fails.
    with TemporaryDirectory(dir=work, prefix="motion-") as tmp:
        folder = Path(tmp)
        try:
            candidate = decode(folder, selection, 0, "detail", "extract-motion.log")
        except (subprocess.CalledProcessError, OSError, ValueError) as exc:
            print(
                f"Using initial samples after motion check failed: {type(exc).__name__}", flush=True
            )
            return first, fps
        if not prefer_denser(first, candidate, fps):
            return first, fps
        candidate["motionSampling"] = {
            "initialRate": fps,
            "rate": rate,
            "initialSelected": first["selected"],
            "initialSpacing": gap,
            "spacing": spacing(candidate),
            "edge": 1920,
        }
        report = folder / "sampling.json"
        report.write_text(json.dumps(candidate, indent=2, allow_nan=False) + "\n")
        (work / "frames").rename(folder / "initial")
        (folder / "frames").rename(work / "frames")
        report.replace(work / "sampling.json")
        print(f"Motion check: {first['selected']} -> {candidate['selected']} exposures", flush=True)
        return candidate, rate
