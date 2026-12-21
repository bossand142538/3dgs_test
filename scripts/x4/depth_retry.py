"""Back off an overly strong depth update without undoing any person repair."""

import json

import numpy as np


def needs_repair(report):
    repair = report["occlusionRepair"]
    return bool(
        report["interpolatedSeeds"]
        or report["personColorsReplaced"]
        or any(
            repair.get(k)
            for k in (
                "volumes",
                "removed",
                "interpolatedFloor",
                "interpolatedSurfaces",
                "interpolatedBackground",
            )
        )
    )


def strength(report, selection):
    """Bound the retry from the selection subset, never from reported test results."""
    if not report.get("orderedBaseSHA256"):
        return None
    if selection["depth_captures"] < 3 or not selection["rgb_views"]:
        return None
    before, after = selection["baseline"], selection["enhanced"]
    if before["too_near_percent"] <= after["too_near_percent"]:
        return None
    gap = after["too_far_or_missing_percent"] - before["too_far_or_missing_percent"]
    # Leave a margin to the hard limit. The second comparison still has to
    # pass every quality check, including RGB, edges, and the far-depth limit.
    lost = before["psnr"] - after["psnr"]
    return max(0.15, min(0.55, 0.16 / max(0.01, gap), 0.055 / max(0.01, lost)))


def interpolate(a, b, fraction, rotation=False):
    if a.shape != b.shape:
        raise ValueError("Depth retry requires the original splat order and count")
    if rotation:
        # q and -q encode the same orientation. Follow the shorter arc.
        b = np.where(np.sum(a * b, axis=-1, keepdims=True) < 0, -b, b)
    out = a + (b - a) * fraction
    if rotation:
        out /= np.maximum(np.linalg.norm(out, axis=-1, keepdims=True), 1e-8)
    return out


def reduced_step(repaired, candidate, output, fraction):
    from refine_room import FILE_FIELDS, model_from
    from verify_scene import digest
    from x4.refine_x4 import save_stage

    filename = "trained_model_params.npz"
    report = json.loads((candidate / "training_summary.json").read_text())
    # The optimizer changes parameters in place after mandatory repair. A
    # matching point count alone does not establish the original splat order.
    if not 0 < fraction < 1 or report.get("orderedBaseSHA256") != digest(repaired / filename):
        raise ValueError("Depth retry requires its exact post-repair base checkpoint")
    with np.load(repaired / filename) as initial, np.load(candidate / filename) as final:
        arrays = [
            interpolate(initial[key], final[key], fraction, key == "quats_wxyz")
            for key in FILE_FIELDS
        ]
        active, maximum = int(final["active_sh_degree"]), int(final["max_sh_degree"])
    report["depthStepFraction"] = fraction
    save_stage(output, model_from(arrays), active, maximum, report)
