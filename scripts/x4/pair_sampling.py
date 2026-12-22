"""Select sharp simultaneous exposures without desynchronizing the X4 lenses."""

import json
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from source_clock import timing_record
from video_sampling import holdout_positions, rate_sampling_plan


def lens_score(path):
    image = cv2.imread(str(path), cv2.IMREAD_REDUCED_GRAYSCALE_4)
    if image is None:
        raise FileNotFoundError(path)
    h, w = image.shape
    # Ignore the black fisheye boundary, lens seam and the operator near nadir.
    region = image[h // 4 : 3 * h // 4, w // 5 : 4 * w // 5]
    low = cv2.GaussianBlur(region, (5, 5), 1.25)
    return cv2.mean(cv2.absdiff(region, low))[0] / (
        0.5 + cv2.mean(cv2.absdiff(low, cv2.GaussianBlur(low, (9, 9), 3)))[0]
    )


def choose_pairs(scores, count, step=None):
    """Honor a fixed capture budget with no frame chosen twice."""
    if count < 2 or count > len(scores):
        raise ValueError("Invalid paired frame budget")
    q = np.asarray(scores, float)
    if q.shape != (len(scores), 2) or not np.isfinite(q).all():
        raise ValueError("Missing paired lens scores")
    # Favor the less sharp lens without allowing one noisy view to dominate.
    norm = q / np.maximum(np.median(q, axis=0), 1e-6)
    strength = 0.5 * norm.mean(axis=1) + 0.5 * norm.min(axis=1)
    spacing = step or len(q) / count
    cuts = np.rint(np.arange(1, count) * spacing).astype(int)
    groups = np.split(np.arange(len(q)), cuts)
    if any(not len(g) for g in groups):
        raise ValueError("Insufficient exposures for the requested sampling interval")
    reserved = holdout_positions(count)
    selected = []
    for slot, indices in enumerate(groups):
        if slot in reserved:
            # Keep evaluation on a fixed clock, independent of sharpness.
            selected.append(int(indices[0]))
            continue
        distance = np.abs(indices - indices.mean()) / len(indices)
        selected.append(int(indices[np.argmax(strength[indices] - 0.012 * distance)]))
    selected[0], selected[-1] = 0, len(q) - 1
    return selected


def candidate_rate(stream, fps, mode, explicit_count):
    if mode != "detail" or explicit_count:
        return fps
    return rate_sampling_plan(stream, 2 * fps)[1]


def select_captures(
    work, candidates, available, fps, decoded_fps, *, sensor_side=None, hardware=None
):
    cv2.setNumThreads(1)
    count = min(available, max(3, round(available * fps / decoded_fps)))

    def photos(i):
        return [candidates / lens / f"{i + 1:04}.jpg" for lens in "ab"]

    if count < available:
        with ThreadPoolExecutor(5) as pool:
            scores = np.array(
                list(pool.map(lens_score, [p for i in range(available) for p in photos(i)]))
            ).reshape(-1, 2)
        indices = choose_pairs(scores, count, decoded_fps / fps if count >= 4 else None)
    else:
        indices = list(range(available))
        scores = None
    clock = timing_record(
        [(candidates / (lens + ".pts"), available) for lens in "ab"], indices, decoded_fps
    )
    for index, raw in enumerate(indices, 1):
        for lens, path in zip("ab", photos(raw), strict=True):
            path.replace(work / "raw" / lens / f"{index:04}.jpg")
    report = dict(
        sampled=available,
        selected=count,
        indices=[i + 1 for i in indices],
        **clock,
        paired=True,
        sensorSide=sensor_side,
        meanSharpness=float(scores.mean()) if scores is not None else None,
        selectedSharpness=float(scores[indices].mean()) if scores is not None else None,
    )
    if hardware is not None:
        report["hardware"] = hardware
    (work / "sampling.json").write_text(json.dumps(report, indent=2) + "\n")
    return count
