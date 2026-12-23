"""Fuse independently matched, camera-validated stereo depths for the X4 model."""

import argparse
import json
import os
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pycolmap

ROOT = Path(__file__).resolve().parents[2]
WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from room_depth import agreement, geometry, stereo_depth  # noqa: E402
from video_sampling import holdout_positions  # noqa: E402


def capture(name):
    return int(re.search(r"(\d+)$", Path(name).stem).group(1))


def load_depth(folder, camera, size, render_size):
    """Check a saved stereo map against a render camera and its pose."""
    w, h = size
    rw, rh = (render_size, render_size) if np.isscalar(render_size) else render_size
    k = camera.K * np.array([[w / rw], [h / rh], [1]])
    k[:2, 2] -= 0.5  # COLMAP to OpenCV pixel centres after scaling.
    name = camera.image_name
    with np.load(folder / Path(name).with_suffix(".npz")) as field:
        depth = field["depth"]
        if (
            depth.shape != (h, w)
            or not np.allclose(field["K"], k, atol=1e-5)
            or not np.allclose(field["rotation"], camera.viewmat[:3, :3], atol=1e-5)
            or not np.allclose(field["translation"], camera.viewmat[:3, 3], atol=1e-5)
        ):
            raise ValueError(f"Stereo depth and camera coordinates differ for {name}")
    if not np.isfinite(depth).all() or np.any(depth < 0) or not np.any(depth > 0):
        raise ValueError(f"Invalid or empty stereo depth for {name}")
    return depth


def optical_depth(view):
    samples = view.sparse[:, 2]
    return samples[np.isfinite(samples) & (samples > 0)]


class PeerIndex:
    """Pre-index training times, viewing axes and centres once for the entire rig."""

    def __init__(self, train, loop_peers=False):
        self.loop_peers = loop_peers
        self.views = train
        self.times = np.array([capture(view.name) for view in train])
        self.frame_step = (
            np.median(np.diff(np.unique(self.times))) if len(np.unique(self.times)) > 1 else 1
        )
        self.axes = np.array([view.rotation[2] for view in train])
        self.centers = np.array([view.center for view in train])

    def ranked_peers(self, ref, scene_depth, *, close=False):
        local = optical_depth(ref)
        expected = np.median(local) if len(local) >= 16 else scene_depth
        if close:
            # Neighboring camera centers retain overlap on very close foreground.
            expected *= 0.20
        # Keyframe selection may leave temporal gaps. Use sample rank to
        # bound the search, while keeping independent source times for votes.
        dt = self.times - capture(ref.name)
        cos = self.axes @ ref.rotation[2]
        rig = "/" in ref.name
        # A rig may revisit the same area on the return path with the
        # opposite physical lens. Require spatial overlap and parallax.
        expanded = rig and self.loop_peers
        dt_range = (np.inf if expanded else 22) if rig else max(22, 12 * self.frame_step)
        indices = np.flatnonzero((dt != 0) & (abs(dt) <= dt_range) & (cos >= 0.8))
        baseline = (self.centers[indices] - ref.center) @ ref.rotation.T
        full = np.linalg.norm(baseline, axis=1)
        lateral = np.linalg.norm(baseline[:, :2], axis=1)
        ratio = lateral / expected
        valid = (lateral >= full * 0.48) & (ratio > 0.022) & (ratio < 0.34)
        indices = indices[valid]
        scores = (
            abs(np.log(ratio[valid] / 0.10))
            + (4.5 if expanded else 2.6) * (1 - cos[indices])
            + 0.2 * (1 - lateral[valid] / full[valid])
        )
        order = indices[np.argsort(scores, kind="stable")]
        # Prefer bracketing the reference, then fill up to three or four independent
        # observations. Overlapping virtual views at one time do not qualify.
        chosen = []
        limit = 4 if expanded else 3
        buckets = [(-np.inf, 0), (0, np.inf)] + [(-np.inf, np.inf)] * (limit - 1)
        for lo, hi in buckets:
            for i in order:
                if lo < dt[i] < hi and all(abs(dt[i] - dt[j]) >= 2 for j in chosen):
                    chosen.append(i)
                    break
            if len(chosen) == limit:
                break
        return [self.views[i] for i in chosen]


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
    parser.add_argument("--height", type=int)
    parser.add_argument(
        "--loop-peers", action="store_true", help="Include revisited areas of the rig path"
    )
    parser.add_argument(
        "--near-pairs", action="store_true", help="Add short baselines for nearby surfaces"
    )
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 3))
    parser.add_argument(
        "--backend", choices=("auto", "cpu", "cuda", "metal"),
        default=os.environ.get("SPLAT_STEREO_BACKEND", "auto"),
        help="Rectified disparity backend. Auto uses validated X4 shapes and hardware.",
    )
    parser.add_argument("--max-points", type=int, default=100000)
    parser.add_argument(
        "--save-depth",
        action="store_true",
        help="Keep verified training depths for the final X4 cleanup",
    )
    parser.add_argument(
        "--audit",
        action="store_true",
        help="Measure held-out references against training peers, never emit seeds",
    )
    parser.add_argument("--holdout-from", type=Path, help="Reuse the checkpoint's split.json")
    args = parser.parse_args()
    start = time.monotonic()
    cv2.setNumThreads(1)
    data = args.work / "colmap"
    sparse = data / "sparse"
    if (sparse / "0" / "cameras.bin").exists():
        sparse = sparse / "0"
    reconstruction = pycolmap.Reconstruction(str(sparse))
    sz = (args.size, args.height or args.size)
    all_views = geometry(reconstruction, size=sz)
    # COLMAP puts the top-left pixel centre at (0.5, 0.5), OpenCV at (0, 0).
    for view in all_views:
        view.K[:2, 2] -= 0.5
        view.sparse[:, :2] -= 0.5
    times = sorted({capture(v.name) for v in all_views})
    held = {times[i] for i in holdout_positions(len(times))}
    if args.holdout_from:
        held = set(json.loads(args.holdout_from.read_text())["holdout_capture_indices"])
        if not held or not held < set(times):
            raise ValueError("Invalid X4 holdout times for this reconstruction")
    train = [v for v in all_views if capture(v.name) not in held]
    times = [t for t in times if t not in held]
    references = set(times[:: args.stride])
    refs = (
        [v for v in all_views if capture(v.name) in held]
        if args.audit
        else [v for v in train if capture(v.name) in references]
    )
    scene_depth = float(np.median(np.concatenate([optical_depth(v) for v in train])))
    if not scene_depth > 0:
        raise ValueError("Sparse depth scale missing")
    print(
        f"{len(refs)} refs; {len(train)} train cameras; relative scene depth={scene_depth:.5f}; holdout={sorted(held)}",
        flush=True,
    )
    out = args.work / ("stereo-audit" if args.audit else "stereo")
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
        return cv2.erode((result >= 252).astype("uint8"), np.ones((7, 7), np.uint8)).astype(bool)

    index = PeerIndex(train, loop_peers=args.loop_peers)
    from x4.stereo_gpu import Matcher, automatic_backend

    device = args.backend
    if device == "auto":
        device = automatic_backend(
            refs, sz, args.workers, args.near_pairs, loop_peers=args.loop_peers
        )
    matcher = Matcher(device)
    matcher.report["requested"] = args.backend

    def process(ref, matcher=matcher):
        backend = matcher.report["device"] if matcher else "cpu"
        peers = index.ranked_peers(ref, scene_depth)
        wide = {capture(p.name) for p in peers}
        if args.near_pairs:
            extra = index.ranked_peers(ref, scene_depth, close=True)
            for peer in extra[:2]:
                if capture(peer.name) not in wide:
                    peers.append(peer)
        if len(peers) < 2:
            return None, "insufficient baseline"
        local = optical_depth(ref)
        q10, q90 = (
            np.percentile(local, [10, 90]) if len(local) >= 12 else scene_depth * np.array([0.32, 3])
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
                matcher=matcher,
                load_image=photo,
                size=sz,
                near_match=near if capture(peer.name) in wide else 0.092 * scene_depth,
                depth_limits=(
                    depth_limits
                    if capture(peer.name) in wide
                    else (0.042 * scene_depth, 0.60 * scene_depth)
                ),
            )
            for peer in peers
        ]
        if matcher and backend != matcher.report["device"]:
            # One pair failed on the shared GPU. Recompute the entire reference
            # with SGBM so its several estimates have one disparity convention.
            return process(ref, None)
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
        contributions = {}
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
            color_diff = np.mean(np.abs(photo(other.name)[v, u].astype(float) - ref_bgr), axis=1)
            confirmed = good_pair & inside & mask(other.name)[v, u] & (color_diff < 32)
            votes += confirmed
            contributions[other.name] = confirmed
        valid = votes >= 2
        depth[yy[~valid], xx[~valid]] = 0
        count, error = observations_error(ref, depth)
        if count < 6 or error is None or error > 0.065:
            # A poorly textured view can favour SGBM's path regularization.
            # Retry this reference without mixing the two disparity models.
            if backend != "cpu":
                return process(ref, None)
            return None, "sparse check"
        xx = xx[valid]
        yy = yy[valid]
        xyz = xyz[valid]
        rgb = ref_bgr[valid, ::-1]
        if len(xx) < 150:
            return None, "insufficient photometric agreement"
        if args.save_depth or args.audit:
            path = out / Path(ref.name).with_suffix(".npz")
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                path, depth=depth, K=ref.K, rotation=ref.rotation, translation=ref.translation
            )
        # Uniform image cells, with a deterministic sample in each cell.
        rng = np.random.default_rng(capture(ref.name) + sum(ref.name.encode()))
        order = rng.permutation(len(xx))
        cell = (yy // 5) * (1 + w // 5) + xx // 5
        _, first = np.unique(cell[order], return_index=True)
        pick = order[first]
        # A fully masked third candidate cannot vouch for any retained pixel.
        row = {
            "name": ref.name,
            "matcher": backend,
            "peers": [name for name, hits in contributions.items() if (hits & valid).any()],
            "count": len(pick),
            "coverage": len(xyz) / (w * h),
            "sparse_checks": count,
            "median_sparse_relative_error": error,
        }
        return (xyz[pick].astype("f4"), rgb[pick].astype("uint8"), row), None

    rows = []
    positions = []
    colors = []
    dropped = Counter()
    with closing(matcher), ThreadPoolExecutor(args.workers) as pool:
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
    evidence = {
        "matcher": matcher.report,
        "wall_seconds": round(time.monotonic() - start, 3),
        "split": "audit" if args.audit else "train",
        "size": sz,
        "holdout_times": sorted(held),
        "maps": rows,
        "depth_saved": args.save_depth or args.audit,
        "near_pairs": args.near_pairs,
        "loop_peers": args.loop_peers,
        "validated_reference_views": len(rows),
        "attempted_reference_views": len(refs),
        "source_train_cameras": len(train),
        "rejections": dropped,
    }
    if args.audit or not rows:
        if not args.audit:
            (out / "seeds.npz").unlink(missing_ok=True)
            print(f"Using sparse initialization: {dict(dropped)}", flush=True)
        (out / "metrics.json").write_text(json.dumps(evidence, indent=2) + "\n")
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
        **evidence,
        seed_points=len(xyz),
        ref_median_coverage=float(np.median([r["coverage"] for r in rows])),
        median_sparse_relative_error=float(
            np.median([r["median_sparse_relative_error"] for r in rows])
        ),
    )
    metrics["wall_seconds"] = round(time.monotonic() - start, 3)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps({k: v for k, v in metrics.items() if k != "maps"}), flush=True)


if __name__ == "__main__":
    main()
