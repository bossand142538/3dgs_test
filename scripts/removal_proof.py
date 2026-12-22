"""Check that removing people is an ordered subset of the unfiltered checkpoint.

Depth refinement is a separate, subsequent training stage. This check compares
every saved float of the deletion stage, including all SH coefficients.
"""

import json

import numpy as np

NAME = "trained_model_params.npz"
FIELDS = ("means", "quats_wxyz", "log_scales", "features_dc", "features_rest", "opacity_logits")


def compare(before, after, removed):
    """Require a one-to-one map from every survivor to its original row."""
    n = before["means"].shape[1]
    ids = np.asarray(removed)
    if (
        ids.ndim != 1
        or not np.issubdtype(ids.dtype, np.integer)
        or len(ids) >= n
        or (ids < 0).any()
        or (ids >= n).any()
        or (ids[1:] <= ids[:-1]).any()
    ):
        raise ValueError("Expected sorted unique removal indices within the trained model")
    keep = np.ones(n, bool)
    keep[ids] = False
    left = n - len(ids)
    matched = 0
    for name in FIELDS:
        a, b = before[name], after[name]
        if (
            a.dtype != np.float32
            or b.dtype != np.float32
            or a.shape[:2] != (1, n)
            or b.shape != (1, left, *a.shape[2:])
        ):
            raise ValueError(f"Unexpected size after person filtering for {name}")
        pos = 0
        for start in range(0, n, 32768):
            s = slice(start, start + 32768)
            original = a[0, s][keep[s]]
            retained = b[0, pos : pos + len(original)]
            if not np.array_equal(original.view("u4"), retained.view("u4")):
                raise ValueError(f"Person filtering changed retained {name}")
            pos += len(original)
        matched += int(np.prod(a.shape[2:]))
    for key in ("active_sh_degree", "max_sh_degree", "color_mode"):
        if not np.array_equal(before[key], after[key]):
            raise ValueError(f"Person filtering changed {key}")
    return dict(
        inputSplats=n,
        removed=len(ids),
        retained=left,
        attributesPerSplat=matched,
        bitExact=True,
        mode="remove-only",
    )


def verify_removal(work):
    train = work / ("detail" if (work / "detail").is_dir() else "training")
    stage = work / "repaired"
    summary = json.loads((stage / "training_summary.json").read_text())
    repair = summary["occlusionRepair"]
    ids = np.load(stage / "removed-indices.npy", allow_pickle=False)
    if (
        not summary["onlyRepair"]
        or summary["steps"] != 0
        or summary["personColorsReplaced"]
        or summary["interpolatedSeeds"]
        or repair["mode"] != "remove-only"
        or repair["removed"] != len(ids)
        or any(
            repair[k]
            for k in ("interpolatedFloor", "interpolatedSurfaces", "interpolatedBackground")
        )
    ):
        raise ValueError("Unexpected operation in person filtering")
    with np.load(train / NAME) as before, np.load(stage / NAME) as after:
        result = compare(before, after, ids)
    if result["retained"] != summary["splats"]:
        raise ValueError("Reported survivor count differs from saved checkpoint")
    return result
