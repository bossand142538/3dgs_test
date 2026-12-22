"""Measure only edge contrast and colour supported by unmasked reference pixels."""

from collections import defaultdict

import cv2
import numpy as np


def gradient(rgb):
    gray = cv2.cvtColor(np.ascontiguousarray(rgb, dtype=np.float32), cv2.COLOR_RGB2GRAY)
    return np.stack(
        [cv2.Sobel(gray, cv2.CV_32F, dx, dy, ksize=3, scale=0.125) for dx, dy in ((1, 0), (0, 1))],
        axis=-1,
    )


def score_regions(ref, pred, valid, groups=None, labels=()):
    """Accumulate sums, so areas are weighted by actual support rather than box count."""
    target = gradient(ref)
    actual = gradient(pred)
    energy = np.sum(target**2, axis=-1)
    strong = energy > 0.035**2
    flat = energy < 0.008**2
    false_detail = flat & (np.sum(actual**2, axis=-1) > 0.035**2)
    dot = np.sum(target * actual, axis=-1)
    alignment = np.where(strong, np.clip(dot / np.maximum(energy, 1e-12), 0, 1), 0)
    accepted = cv2.erode(valid.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    area = np.where(accepted, groups + 1, 0).ravel() if groups is not None else accepted.ravel()
    count = len(labels) + 2
    fields = {
        "pixels": None,
        "sse": np.mean(np.square(ref - pred), axis=-1),
        "strong": strong,
        "aligned": alignment,
        "flat": flat,
        "false_detail": false_detail,
        "gradientError": np.sum(np.square(target - actual), axis=-1),
    }
    result = {}
    for key, weights in fields.items():
        values = np.bincount(area, None if weights is None else weights.ravel(), minlength=count)
        for i, label in enumerate(("wholeFrame", *labels)):
            total = values[i + 1] if i else values[1:].sum()
            result.setdefault(label, {})[key] = float(total)
    return {key: value for key, value in result.items() if value["pixels"]}


def summarize_regions(rows, name):
    sums = defaultdict(lambda: defaultdict(float))
    for row in rows:
        for region, metrics in row[name].get("semantic", {}).items():
            sums[region]["views"] += 1
            for key, value in metrics.items():
                sums[region][key] += value
    return {
        key: dict(
            views=int(s["views"]),
            pixels=int(s["pixels"]),
            psnr=float(-10 * np.log10(max(1e-12, s["sse"] / s["pixels"]))),
            edges=int(s["strong"]),
            aligned_edge_fraction=s["aligned"] / s["strong"] if s["strong"] >= 64 else None,
            gradient_rmse=float(np.sqrt(s["gradientError"] / s["pixels"])),
            false_edge_percent=100 * s["false_detail"] / s["flat"] if s["flat"] >= 64 else None,
        )
        for key, s in sums.items()
    }
