"""Bound the visible opacity in front of measured stereo surfaces on audit views.

An average rendered depth can hide translucent floaters in front of an opaque
background. Composite binary indicators using the renderer's actual visibility
weights. Bracket each per-pixel depth cutoff with adjacent global thresholds,
so coarse depth sampling can be distinguished from a real improvement.
"""

import cv2
import numpy as np


def thresholds(measured, relative_step=0.025):
    valid = measured > 0
    if not valid.any() or not np.isfinite(measured).all() or not 0.001 <= relative_step < 0.20:
        raise ValueError("Expected positive finite stereo support and multiple thresholds")
    cutoff = 0.8 * measured[valid].astype("f8")
    # A quantile bin around an isolated far match can otherwise span a whole
    # room. Bound *relative* depth error even in the tails of the distribution.
    step = np.log1p(relative_step)
    cells = np.floor(np.log(cutoff) / step).astype(int)
    bins = np.unique(np.r_[cells, cells + 1])
    samples = np.exp(bins * step)
    samples[0] = min(samples[0], cutoff.min())
    samples[-1] = max(samples[-1], cutoff.max())
    lower = np.searchsorted(samples, cutoff, "right") - 1
    upper = np.searchsorted(samples, cutoff, "left")
    return samples, lower, upper


def bounds(opacity, lo, hi):
    if not np.isfinite(opacity).all():
        raise ValueError("Nonfinite opacity in foreground visibility audit")
    columns = np.arange(len(lo))
    low, high = opacity[lo, columns], opacity[hi, columns]
    if (low > high + 1.0e-5).any():
        raise ValueError("Nonmonotonic foreground transmission")
    return dict(
        early_alpha_low=float(low.sum(dtype="f8")),
        early_alpha_high=float(high.sum(dtype="f8")),
        early_alpha_pixels=len(lo),
    )


def foreground_weight(model, proxy, view, k, render_size, measured, scale, mapping=None):
    import mlx.core as mx
    from refine_room import render

    samples, lower, upper = thresholds(measured)
    h, w = measured.shape
    shrink = np.array([w, h]) / render_size
    # Always rasterize at the calibrated stereo resolution for fair cross-run tests.
    small = k * mx.array([shrink[0], shrink[1], 1.0], mx.float32).reshape(1, 1, 3, 1)
    if mapping is not None:
        mapping = ((mapping + 0.5) * shrink - 0.5).astype("f4")
    pose = view[0, 0, 2]
    z = (mx.sum(model.means[0] * pose[:3], axis=-1) + pose[3]) * scale
    parts = []
    for i in range(0, len(samples), 3):
        edges = np.take(samples, np.minimum(i + np.arange(3), len(samples) - 1))
        indicator = (z[:, None] < mx.array(edges, mx.float32)).astype(mx.float32)
        output, _ = render(model, view, small, w, h, proxy, attributes=indicator[None, None])
        mass = np.asarray(output[0])
        if mapping is not None:
            mass = cv2.remap(mass, mapping, None, cv2.INTER_LINEAR)
        parts.append(mass[measured > 0].T)
    return bounds(np.concatenate(parts, axis=0), lower, upper)


def summarize_weight(rows):
    count = sum(r["early_alpha_pixels"] for r in rows)
    return {
        f"early_alpha_{key}_percent": 100 * sum(r[f"early_alpha_{key}"] for r in rows) / count
        for key in ("low", "high")
    }
