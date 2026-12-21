"""Build calibrated, train-view stereo evidence for surface completion and splat cleanup."""

import argparse
from functools import lru_cache
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import pycolmap

from room_depth import agreement, geometry, sparse_error, stereo_depth


def verify_training_evidence(cameras, render_size, test_every, depth_dir, info):
    """Verify the split and camera coordinate frame before acting on cached depth."""
    holdout = {camera.image_name for camera in cameras[::test_every]}
    if info["split"] != "train" or info["testEvery"] != test_every or holdout != set(info["holdout"]):
        raise ValueError("Depth evidence and checkpoint training splits differ")
    training = {camera.image_name: camera for camera in cameras if camera.image_name not in holdout}
    width, height = info["size"]
    intrinsic_scale = np.array([width / render_size[0], height / render_size[1], 1])[:, None]
    checked = set()
    for row in info["maps"]:
        name = row["view"]
        peers = set(row["peers"])
        if name in checked or name not in training or name in peers or len(peers) < 2 or not peers <= training.keys():
            raise ValueError(f"Expected distinct registered training reference and peers for {name}")
        checked.add(name)
        camera = training[name]
        with np.load(depth_dir / Path(name).with_suffix(".npz")) as field:
            if (field["depth"].shape != (height, width)
                    or not np.allclose(field["K"], camera.K * intrinsic_scale, atol=1e-5)
                    or not np.allclose(field["rotation"], camera.viewmat[:3, :3], atol=1e-5)
                    or not np.allclose(field["translation"], camera.viewmat[:3, 3], atol=1e-5)):
                raise ValueError(f"Depth evidence uses different camera coordinates for {name}")
    return holdout


def choose_peers(reference, candidates, median_depth, limit=2):
    # Target a few dozen pixels of disparity near the middle of the scene.
    # Ratios to scene depth make this independent of COLMAP's arbitrary units.
    focal = 0.5 * (reference.K[0, 0] + reference.K[1, 1])
    ranked = []
    for peer in candidates:
        if peer.name == reference.name:
            continue
        delta = reference.rotation @ (peer.center - reference.center)
        transverse = np.linalg.norm(delta[:2])
        parallax = focal * transverse / median_depth
        alignment = reference.rotation[2] @ peer.rotation[2]
        if (alignment > 0.92 and 6 <= parallax <= 60
                and abs(delta[2]) < transverse * 0.85):
            score = abs(np.log(parallax / 22)) + 7 * (1 - alignment)
            ranked.append((score, peer))
    ranked.sort(key=lambda row: row[0])
    if len(ranked) < 2:
        return []
    first = ranked[0][1]
    # Independent baselines: prefer the opposite side, then distinct distances.
    delta0 = first.center - reference.center
    opposite = [peer for _, peer in ranked[1:] if delta0 @ (peer.center - reference.center) < 0]
    selected = [first]
    if opposite:
        selected.append(opposite[0])
    for _, peer in ranked[1:]:
        if len(selected) >= limit:
            break
        tolerance = 0.35 * (np.linalg.norm(delta0) if limit == 2 else np.linalg.norm(peer.center - reference.center))
        if all(np.linalg.norm(peer.center - other.center) >= tolerance for other in selected):
            selected.append(peer)
    return selected


def build_depth(dataset, output, max_views=28, long_edge=480, test_every=12, audit=False,
                holdout_names=None, peer_names=None):
    start = perf_counter()
    if test_every < 2 or max_views < 1 or long_edge < 96:
        raise ValueError("Expected test_every >= 2, max_views >= 1, and long_edge >= 96")
    sparse = dataset / "sparse"
    if not (sparse / "cameras.bin").is_file():
        sparse = sparse / "0"
    reconstruction = pycolmap.Reconstruction(str(sparse))
    camera = next(iter(reconstruction.cameras.values()))
    scale = min(1, long_edge / max(camera.width, camera.height))
    size = tuple(max(2, round(edge * scale)) for edge in (camera.width, camera.height))
    cv2.setNumThreads(4)
    all_views = geometry(reconstruction, size)
    holdout = ([view.name for i, view in enumerate(all_views) if i % test_every == 0]
               if holdout_names is None else sorted(holdout_names))
    train = [view for view in all_views if view.name not in holdout
             and (peer_names is None or view.name in peer_names)]
    references = [view for view in all_views if view.name in holdout] if audit else train

    @lru_cache(maxsize=12)
    def photo(name):
        path = dataset / "images" / name
        pixels = cv2.imread(str(path))
        if pixels is None:
            raise FileNotFoundError(path)
        return cv2.resize(pixels, size, interpolation=cv2.INTER_AREA)

    rows = []
    output.mkdir(parents=True, exist_ok=True)
    indices = np.linspace(0, len(references) - 1, min(max_views, len(references))).round().astype(int)
    for i in indices:
        reference = references[i]
        observed = reference.sparse[:, 2]
        observed = observed[observed > 0]
        if len(observed) < 12:
            continue
        near, middle, far = np.quantile(observed, [0.08, 0.5, 0.95])
        peers = choose_peers(reference, train, middle, limit=4 if audit else 2)
        if len(peers) < 2:
            continue
        pairs = [stereo_depth(reference, peer, load_image=photo, size=size,
                              near_match=near * 0.60, depth_limits=(near * 0.12, far * 5))
                 for peer in peers]
        combined = agreement(pairs, absolute_tolerance=near * 0.008)
        coverage = float(np.mean(combined > 0))
        error = sparse_error(reference, combined)
        if coverage < 0.035 or error is None or error > 0.07:
            continue
        name = reference.name
        path = output / Path(name).with_suffix(".npz")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, depth=combined, K=reference.K, rotation=reference.rotation,
                            translation=reference.translation)
        rows.append({"view": name, "peers": [peer.name for peer in peers],
                     "coverage": coverage, "sparse_error": error})
    info = {"count": len(rows), "split": "audit" if audit else "train", "testEvery": test_every,
            "holdout": holdout, "size": size, "maps": rows,
            "seconds": round(perf_counter() - start, 3)}
    temporary = output / "summary.json.tmp"
    temporary.write_text(json.dumps(info, indent=2) + "\n")
    temporary.replace(output / "summary.json")
    print(f"Stereo evidence: {len(rows)} / {len(indices)} valid {info['split']} maps in {info['seconds']} s",
          flush=True)
    return info


SPLAT_FIELDS = ("means", "log_scales", "opacity_logits", "quats_wxyz", "features_dc", "features_rest")


def free_space_votes(points, max_sigma, depth_dir, info):
    """Count independent free-space observations. A capture may have multiple virtual views."""
    import mlx.core as mx

    rows = sorted(info["maps"], key=lambda row: row.get("capture", 0))
    held_out = set(info.get("holdout", []))
    if info.get("split", "train") != "train" or any(
        name in held_out for row in rows for name in (row["view"], *row["peers"])
    ):
        raise ValueError("Cleanup requires training-only reference and peer images")
    if len(rows) < 3:
        return np.zeros(len(points), dtype=np.int32), np.zeros(len(points), dtype=np.int32)

    @mx.compile
    def accumulate(xyz, radius, seen, front, supported, diverse, initial_ray, last_seen, last_front,
                   group, bounds, intrinsic, rotation, translation, center):
        height, width = bounds.shape[:2]
        cam = xyz @ rotation.T + translation
        z = cam[:, 2]
        uvw = cam @ intrinsic.T
        uv = mx.round(uvw[:, :2] / mx.where(z > 0, z, 1)[:, None]).astype(mx.int32)
        x, y = uv[:, 0], uv[:, 1]
        inside = (z > 0) & (x >= 1) & (x < width - 1) & (y >= 1) & (y < height - 1)
        limits = bounds[mx.clip(y, 0, height - 1), mx.clip(x, 0, width - 1)]
        near, far = limits[:, 0], limits[:, 1]
        stable = inside & (near > 0) & (far < near * 1.06)
        # Keep a splat that could touch the observed surface, even if its center is closer.
        margin = near * 0.065 + 2 * radius
        contradicts = stable & (z < near - margin) & (last_front != group)
        touches = stable & (z >= near - margin) & (z <= far + margin)
        ray = center - xyz
        ray = ray / mx.maximum(mx.linalg.norm(ray, axis=1, keepdims=True), 1e-12)
        # Two cameras must see free space along rays separated by at least five degrees.
        angle = mx.sum(ray * initial_ray, axis=1) < 0.996194698
        diverse = diverse | (contradicts & (front > 0) & angle)
        initial_ray = mx.where(((front == 0) & contradicts)[:, None], ray, initial_ray)
        return (seen + (stable & (last_seen != group)), front + contradicts, supported | touches,
                diverse, initial_ray, mx.where(stable, group, last_seen),
                mx.where(contradicts, group, last_front))

    footprint = np.ones((3, 3), np.uint8)
    with mx.stream(mx.gpu):
        xyz, radius = mx.array(points.astype(np.float32, copy=False)), mx.array(max_sigma)
        n = len(points)
        counters = (mx.zeros(n, mx.int32), mx.zeros(n, mx.int32),
                    mx.zeros(n, mx.bool_), mx.zeros(n, mx.bool_), mx.zeros((n, 3)),
                    mx.full(n, -1, mx.int32), mx.full(n, -1, mx.int32))
        for i, row in enumerate(rows):
            with np.load(depth_dir / Path(row["view"]).with_suffix(".npz")) as field:
                depth = field["depth"]
                if "capture" in row:
                    # X4 stereo is sparse. Require a valid centre and a majority
                    # of the 3x3 patch, rejecting discontinuities as below.
                    hits = cv2.filter2D((depth > 0).astype(np.uint8), -1, footprint)
                    near = cv2.erode(np.where(depth > 0, depth, np.inf), footprint)
                    near[(depth <= 0) | (hits < 5)] = 0
                else:
                    near = cv2.erode(depth, footprint)
                limits = np.stack((near, cv2.dilate(depth, footprint)), axis=-1)
                rotation, translation = field["rotation"], field["translation"]
                camera = [limits, field["K"], rotation, translation, -rotation.T @ translation]
            counters = accumulate(xyz, radius, *counters, mx.array(row.get("capture", i)),
                                  *[mx.array(v.astype(np.float32)) for v in camera])
            mx.eval(*counters)
        seen, front, supported, diverse = counters[:4]
        return np.asarray(mx.where(diverse & ~supported, front, 0)), np.asarray(seen)


def free_space_mask(points, max_sigma, opacity, depth_dir, info):
    """Occlusion and unknown depth never vote for removal."""
    front, seen = free_space_votes(points, max_sigma, depth_dir, info)
    return (front >= np.where(opacity > 0.75, 6, 3)) & (front >= seen * 0.65)


def prune(checkpoint, depth_dir, output):
    start = perf_counter()
    if checkpoint.resolve() == output.resolve():
        raise ValueError("Use a separate output checkpoint to preserve the input")
    info = json.loads((depth_dir / "summary.json").read_text())
    with np.load(checkpoint) as data:
        model = dict(data)
    metadata = json.loads(str(model["summary_json"])) if "summary_json" in model else {}
    if metadata.get("normalize_world_space"):
        raise ValueError("Camera poses and splats must share the dataset coordinate system")
    opacities = 1 / (1 + np.exp(-np.clip(model["opacity_logits"].reshape(-1), -30, 30)))
    remove = free_space_mask(model["means"][0], np.exp(model["log_scales"][0].max(axis=1)),
                             opacities, depth_dir, info)
    report = {"inputSplats": len(remove), "removedSplats": int(np.sum(remove)),
              "outputSplats": int(np.sum(~remove)), "depthMaps": len(info["maps"]),
              "device": "MLX Metal", "voteSeconds": round(perf_counter() - start, 3)}
    for key in SPLAT_FIELDS:
        model[key] = model[key][:, ~remove]
    metadata["surfaceEvidence"] = report
    metadata["exported_gaussians"] = report["outputSplats"]
    model["summary_json"] = np.array(json.dumps(metadata))
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(".tmp")
    with temp.open("wb") as f:
        np.savez(f, **model)
    temp.replace(output)
    report["seconds"] = round(perf_counter() - start, 3)
    output.with_suffix(".pruning.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="command", required=True)
    depth = modes.add_parser("depth")
    depth.add_argument("--dataset", type=Path, required=True, help="Undistorted COLMAP dataset")
    depth.add_argument("--output", type=Path, required=True)
    depth.add_argument("--max-views", type=int, default=28)
    depth.add_argument("--long-edge", type=int, default=480)
    depth.add_argument("--test-every", type=int, default=12)
    depth.add_argument("--audit", action="store_true", help="Use held-out reference images for evaluation only")
    cleanup = modes.add_parser("prune")
    cleanup.add_argument("--checkpoint", type=Path, required=True)
    cleanup.add_argument("--depth", type=Path, required=True)
    cleanup.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "depth":
        build_depth(args.dataset, args.output, args.max_views, args.long_edge, args.test_every, args.audit)
    else:
        prune(args.checkpoint, args.depth, args.output)


if __name__ == "__main__":
    main()
