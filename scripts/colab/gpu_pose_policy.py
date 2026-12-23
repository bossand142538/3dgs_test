"""Select measured X4 pose paths; retain unmodified native mapping as a fallback."""

from __future__ import annotations

import functools
import json
import os
from pathlib import Path

BACKENDS = {
    "cuda": "ceres",
    "joint": "cuda",
    "mixed": "mixed",
    "strict": "strict",
    "strict_mixed": "strict_mixed",
    "ba": "strict_ba",
    "bounded": "strict_bounded",
    "consensus": "strict_consensus",
}


def measured(profile, name, version, frames):
    """Honor a local probe for the actual card, pipeline version and neighboring sizes."""
    if (
        profile.get("hardware") != name
        or profile.get("pycolmap") != version
        or profile.get("complete", True) is not True
    ):
        return None
    if not any(
        t["method"] == "native" and 0.65 * t["frames"] <= frames <= 1.5 * t["frames"]
        for t in profile.get("trials", [])
    ):
        return None
    variants = profile.get("variants", {"cuda": profile})
    eligible = {
        key: r["speedup"]
        for key, r in variants.items()
        if key in BACKENDS
        and r.get("passed") is True
        and r.get("comparison", {}).get("passed") is True
        and r["speedup"] > 1.05
    }
    return max(eligible, key=eligible.get) if eligible else None


def choose(hardware, version, frames):
    override = os.environ.get("SPLAT_POSE_BACKEND", "auto")
    if override not in {"native", "auto", *BACKENDS}:
        raise ValueError(
            "SPLAT_POSE_BACKEND must be auto, native or one of " + ", ".join(BACKENDS)
        )
    if version.split("+")[0] != "4.2.1" or frames > 256:
        return "native"
    if override != "auto":
        return override
    name = (hardware or "").split(",")[0].strip()
    if path := os.environ.get("SPLAT_POSE_PROFILE"):
        try:
            return (
                measured(json.loads(Path(path).read_text()), name, version, frames)
                or "native"
            )
        except (OSError, ValueError, TypeError, AttributeError, KeyError) as error:
            print(
                f"Ignoring unreadable or incomplete pose profile: {error}", flush=True
            )
            return "native"
    # The 104-frame X4 trial measured both the positioning and joint solves.
    if name == "NVIDIA A100-SXM4-40GB" and 80 <= frames <= 128:
        return "joint"
    # On a longer path, replacing the native initial positions changed the
    # trajectory despite a low reprojection error. Keep Ceres for that phase.
    if name == "NVIDIA A100-SXM4-40GB" and 150 <= frames <= 200:
        return "ba"
    return "native"


@functools.lru_cache(maxsize=1)
def kernel_check():
    from gpu_pose_probe import check_kernel

    return check_kernel()


def run(method, db, images, folder, config, profile):
    import torch
    from gpu_pose_mapping import mapping

    try:
        if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 3 * 2**30:
            raise RuntimeError("Insufficient CUDA memory for global mapping")
        profile.update(method=method, kernel_abs_error=kernel_check())
        return mapping(
            db, images, folder, config, profile=profile, bundle=BACKENDS[method]
        )
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
