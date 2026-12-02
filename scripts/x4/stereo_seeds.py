"""Fuse independently matched, camera-validated SGBM depths for the X4 model."""

import argparse
import json
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pycolmap

ROOT = Path(__file__).resolve().parents[2]
WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from room_depth import agreement, geometry, stereo_depth


def capture(name):
    return int(re.search(r"(\d+)$", Path(name).stem).group(1))


def optical_depth(view):
    samples = view.sparse[:, 2]
    return samples[np.isfinite(samples) & (samples > 0)]


def ranked_peers(ref, views, scene_depth):
    local = optical_depth(ref)
    expected = np.median(local) if len(local) >= 16 else scene_depth
    candidates = []
    for other in views:
        delta_t = capture(other.name) - capture(ref.name)
        if not 0 < abs(delta_t) <= 22:
            continue
        cos = other.rotation[2] @ ref.rotation[2]
        if cos < 0.8:
            continue
        baseline = ref.rotation @ (other.center - ref.center)
        full = np.linalg.norm(baseline)
        lateral = np.linalg.norm(baseline[:2])
        if lateral < full * 0.48 or not 0.022 < lateral / expected < 0.34:
            continue
        score = (
            abs(np.log(lateral / expected / 0.10))
            + 2.6 * (1 - cos)
            + 0.2 * (1 - lateral / full)
        )
        candidates.append((score, delta_t, other))
    candidates.sort(key=lambda entry: entry[0])
    chosen = []
    for lo, hi in [(-100, 0), (0, 100), (-100, 100), (-100, 100)]:
        options = [
            (score, dt, view)
            for score, dt, view in candidates
            if lo < dt < hi and all(abs(dt - prev) >= 2 for prev, _ in chosen)
        ]
        if options:
            _, dt, view = options[0]
            chosen.append((dt, view))
    return [view for _, view in chosen[:3]]


def observations_error(view, depths):
    xy = np.rint(view.sparse[:, :2]).astype(int)
    w, h = depths.shape[::-1]
    good = ((xy >= 0) & (xy < [w, h])).all(1) & (view.sparse[:, 2] > 0)
    observed = depths[xy[good, 1], xy[good, 0]]
    expected = view.sparse[good, 2]
    known = observed > 0
    if not known.any():
        return 0, None
    return int(known.sum()), float(
        np.median(np.abs(observed[known] - expected[known]) / expected[known])
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--size", type=int, default=384)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--max-points", type=int, default=100000)
    args = parser.parse_args()
    start = time.monotonic()
    cv2.setNumThreads(1)
    data = args.work / "colmap"
    sparse = data / "sparse"
    if (sparse / "0" / "cameras.bin").exists():
        sparse = sparse / "0"
    reconstruction = pycolmap.Reconstruction(str(sparse))
    sz = (args.size, args.size)
    all_views = geometry(reconstruction, size=sz)
    times = sorted({capture(v.name) for v in all_views})
    held = set(times[min(6, (len(times) - 1) // 2) :: 13])
    train = [v for v in all_views if capture(v.name) not in held]
    times = [t for t in times if t not in held]
    references = set(times[:: args.stride])
    refs = [v for v in train if capture(v.name) in references]
    scene_depth = float(np.median(np.concatenate([optical_depth(v) for v in train])))
    if not scene_depth > 0:
        raise ValueError("Sparse depth scale missing")
    print(
        f"{len(refs)} refs; {len(train)} train cameras; relative scene depth={scene_depth:.5f}; holdout={sorted(held)}",
        flush=True,
    )
    out = args.work / "stereo"
    out.mkdir(parents=True, exist_ok=True)

    @lru_cache(maxsize=36)
    def photo(name):
        im = cv2.imread(str(data / "images" / name))
        if im is None:
            raise FileNotFoundError(data / "images" / name)
        return cv2.resize(im, sz, interpolation=cv2.INTER_AREA)

    @lru_cache(maxsize=36)
    def mask(name):
        path = data / "masks" / name
        choices = [Path(str(path) + ".png"), path.with_suffix(".png"), path]
        actual = next((p for p in choices if p.is_file()), None)
        if actual is None:
            raise FileNotFoundError(f"No person and valid-pixel mask for {name}")
        im = cv2.imread(str(actual), cv2.IMREAD_GRAYSCALE)
        result = cv2.resize(im, sz, interpolation=cv2.INTER_AREA)
        # Leave a four-pixel margin around people and optical boundaries.
        return cv2.erode(
            (result >= 252).astype("uint8"), np.ones((7, 7), np.uint8)
        ).astype(bool)

    def process(ref):
        peers = ranked_peers(ref, train, scene_depth)
        if len(peers) < 2:
            return None, "insufficient baseline"
        local = optical_depth(ref)
        q10, q50, q90 = (
            np.percentile(local, [10, 50, 90])
            if len(local) >= 12
            else scene_depth * np.array([0.32, 1, 3])
        )
        depth_limits = (
            max(0.012 * scene_depth, 0.22 * q10),
            min(12 * scene_depth, 2.5 * q90),
        )
        near = max(0.05 * scene_depth, 0.56 * q10)
        estimates = [
            stereo_depth(
                ref,
                peer,
                load_image=photo,
                size=sz,
                near_match=near,
                depth_limits=depth_limits,
            )
            for peer in peers
        ]
        depth = agreement(estimates, absolute_tolerance=0.002 * scene_depth)
        depth[~mask(ref.name)] = 0
        h, w = depth.shape
        # Only accept each depth where two independent auxiliary photos' masks,
        # left-right consistency and multi-baseline estimates all agree.
        yy, xx = np.nonzero(depth > 0)
        if len(xx) < 150:
            return None, "insufficient pair agreement"
        z = depth[yy, xx]
        ray = np.column_stack((xx, yy, np.ones(len(xx)))) @ np.linalg.inv(ref.K).T
        xyz = (ray * z[:, None] - ref.translation) @ ref.rotation
        ref_bgr = photo(ref.name)[yy, xx].astype(float)
        votes = np.zeros(len(xx), dtype=np.uint8)
        for other, estimate in zip(peers, estimates):
            good_pair = (estimate[yy, xx] > 0) & (
                abs(estimate[yy, xx] - z) <= np.maximum(0.002 * scene_depth, 0.045 * z)
            )
            camera = xyz @ other.rotation.T + other.translation
            uv = camera @ other.K.T
            uv = np.rint(uv[:, :2] / np.maximum(uv[:, 2:], 1.0e-8)).astype(int)
            inside = (
                (camera[:, 2] > 0)
                & (uv[:, 0] >= 0)
                & (uv[:, 1] >= 0)
                & (uv[:, 0] < w)
                & (uv[:, 1] < h)
            )
            u = np.clip(uv[:, 0], 0, w - 1)
            v = np.clip(uv[:, 1], 0, h - 1)
            color_diff = np.mean(
                np.abs(photo(other.name)[v, u].astype(float) - ref_bgr), axis=1
            )
            votes += good_pair & inside & mask(other.name)[v, u] & (color_diff < 32)
        valid = votes >= 2
        depth[yy[~valid], xx[~valid]] = 0
        count, error = observations_error(ref, depth)
        if count < 6 or error is None or error > 0.065:
            return None, "sparse check"
        xx = xx[valid]
        yy = yy[valid]
        xyz = xyz[valid]
        rgb = ref_bgr[valid, ::-1]
        if len(xx) < 150:
            return None, "insufficient photometric agreement"
        # Uniform image cells, with a deterministic sample in each cell.
        rng = np.random.default_rng(capture(ref.name) + sum(ref.name.encode()))
        order = rng.permutation(len(xx))
        cell = (yy // 5) * (1 + w // 5) + xx // 5
        _, first = np.unique(cell[order], return_index=True)
        pick = order[first]
        row = dict(
            name=ref.name,
            peers=[p.name for p in peers],
            count=len(pick),
            coverage=len(xyz) / (w * h),
            sparse_checks=count,
            median_sparse_relative_error=error,
        )
        return (xyz[pick].astype("f4"), rgb[pick].astype("uint8"), row), None

    rows = []
    positions = []
    colors = []
    dropped = Counter()
    with ThreadPoolExecutor(args.workers) as pool:
        for n, (result, reason) in enumerate(pool.map(process, refs), 1):
            if result:
                pos, rgb, row = result
                rows.append(row)
                positions.append(pos)
                colors.append(rgb)
            else:
                dropped[reason] += 1
            if n % 20 == 0 or n == len(refs):
                print(
                    f"{n}/{len(refs)} refs; {len(rows)} validated, {sum(map(len, positions))} candidates, {time.monotonic() - start:.1f}s",
                    flush=True,
                )
    if not rows:
        print(f"Using sparse initialization: {dict(dropped)}", flush=True)
        return
    xyz = np.concatenate(positions)
    rgb = np.concatenate(colors)
    rng = np.random.default_rng(42)
    order = rng.permutation(len(xyz))
    # Use stratified 3-D sampling to avoid spending thousands of seeds on one patch.
    spacing = 0.0027 * scene_depth
    keys = np.floor(xyz[order] / spacing).astype(np.int32)
    _, unique = np.unique(keys, axis=0, return_index=True)
    pick = order[unique]
    if len(pick) > args.max_points:
        pick = rng.choice(pick, args.max_points, replace=False)
    xyz = xyz[pick]
    rgb = rgb[pick]
    if not np.isfinite(xyz).all():
        raise ValueError("Nonfinite seed")
    tmp = out / "pending.npz"
    np.savez(tmp, xyz=xyz, rgb=rgb)
    tmp.replace(out / "seeds.npz")
    metrics = dict(
        seed_points=len(xyz),
        validated_reference_views=len(rows),
        attempted_reference_views=len(refs),
        source_train_cameras=len(train),
        holdout_times=sorted(held),
        ref_median_coverage=float(np.median([r["coverage"] for r in rows])),
        median_sparse_relative_error=float(
            np.median([r["median_sparse_relative_error"] for r in rows])
        ),
        wall_seconds=round(time.monotonic() - start, 2),
        rejections=dropped,
        maps=rows,
    )
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps({k: v for k, v in metrics.items() if k != "maps"}), flush=True)


if __name__ == "__main__":
    main()
