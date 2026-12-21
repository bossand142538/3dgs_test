"""Camera ownership, persistent inputs and deterministic X4 capture holdouts."""

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from train_data import capture, split_cameras


def block_input(work, block_id):
    if block_id is None:
        prep = work / "preparation.json"
        info = json.loads(prep.read_text()) if prep.exists() else {}
        seeds = work / "stereo/seeds.npz"
        return (
            work / "colmap",
            seeds if seeds.is_file() else None,
            None,
            float(info.get("sample_fps", 3)),
        )
    manifest = json.loads((work / "large_preparation.json").read_text())
    matches = [b for b in manifest["blocks"] if str(b["id"]) == str(block_id)]
    if len(matches) != 1:
        raise ValueError(f"Expected one registered block with ID {block_id}")
    block = matches[0]
    return (
        work / block["path"],
        work / block["seeds"] if block.get("seeds") else None,
        set(block["core_indices"]),
        float(manifest["sample_fps"]),
    )


def image_identity(data, views):
    """Fingerprint actual compressed RGB/masks; bootstrapping can recreate datasets."""
    digest = hashlib.sha256()
    invalid = set()
    for view in views:
        p = data / "masks" / (view.image_name + ".png")
        with Image.open(p) as im:
            if im.convert("L").getextrema()[1] < 128:
                invalid.add(view.image_name)
        digest.update(view.image_name.encode("utf-8"))
        digest.update(p.read_bytes())
        digest.update((data / "images" / view.image_name).read_bytes())
    return invalid, digest.hexdigest()


def split_block(views, core, invalid, limit):
    times = sorted({capture(v)[0] for v in views})
    held = {t for t in times if t % 13 == 7}
    train = [
        v for v in views if capture(v)[0] not in held and v.image_name not in invalid
    ]
    core_views = [v for v in views if core is None or capture(v)[0] in core]
    core_times = sorted({capture(v)[0] for v in core_views})
    if not train:
        raise ValueError(
            "This block has no unmasked training cameras outside the global holdout"
        )
    if not held.intersection(core_times):
        return train, [], sorted(held)
    # Very short cores can legitimately consist entirely of a held time; train on its halo.
    candidates = (
        core_views
        if len(core_times) >= 2
        else [
            v for v in views if capture(v)[0] in core_times or capture(v)[0] not in held
        ]
    )
    _, val, _ = split_cameras(
        candidates, 13, limit, invalid, fixed_times=held.intersection(core_times)
    )
    return train, val, sorted(held)


def capture_scores(rows, times=None):
    groups = {}
    for row in rows:
        if times is None or row["capture"] in times:
            groups.setdefault(row["capture"], []).append(row)
    if not groups:
        return None
    return {
        k: float(
            np.mean(
                [
                    np.mean([r[k] for r in capture_rows])
                    for capture_rows in groups.values()
                ]
            )
        )
        for k in ("final_psnr", "final_ssim")
    }


def choose_stage(coarse, native):
    if [(r["name"], r["capture"]) for r in coarse] != [
        (r["name"], r["capture"]) for r in native
    ]:
        raise ValueError("Stage comparisons require matching evaluated camera poses")
    # Reserve the same absolute timestamps across the whole walk, independent of block boundaries.
    times = sorted({r["capture"] for r in coarse})
    selection = [t for t in times if ((t - 7) // 13) % 2 == 0]
    test = [t for t in times if t not in selection]
    scores = {
        part: {
            name: capture_scores(rows, captures)
            for name, rows in [("coarse", coarse), ("native", native)]
        }
        for part, captures in [
            ("selection", selection),
            ("reserved", test),
            ("all", times),
        ]
    }
    a, b = scores["selection"]["coarse"], scores["selection"]["native"]
    # A thin block can have only reserved times; use the predeclared native stage without looking at them.
    use_native = a is None or (
        b["final_ssim"] >= a["final_ssim"] and b["final_psnr"] >= a["final_psnr"] - 0.2
    )
    return {
        "selected": "native" if use_native else "coarse",
        "selection_times": selection,
        "reserved_times": test,
        "capture_weighted_scores": scores,
        "rule": "Use native if validation SSIM is at least coarse and PSNR is within 0.2 dB or better. "
        "Use native by default when the block has no selection captures. Reserved captures do not determine selection.",
    }


def exposure_indices(views):
    # Adjacent directions of one physical lens and time share the same response.
    times = np.array([capture(v)[0] for v in views])
    lenses = [Path(v.image_name).parent.name.split("_")[0] for v in views]
    lens_names = sorted(set(lenses))
    knot = (times - times.min()) / 12.0
    lo = np.floor(knot).astype(int)
    count = int(lo.max()) + 2
    left = np.array([lens_names.index(k) for k in lenses]) * count + lo
    return left, (knot - lo).astype("f4"), count * len(lens_names)
