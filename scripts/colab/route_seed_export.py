"""Rebuild a portable distant initialization for a matched route comparison.

Run once per prepared block, in the same CUDA environment as route training.
This exports training-only seeds, without changing the block or rerunning fit.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def camera_digest(matrices, intrinsics):
    digest = hashlib.sha256()
    for array in (matrices, intrinsics):
        digest.update(np.ascontiguousarray(array, dtype="<f4"))
    return digest.hexdigest()


def export(block, out, size, quality=None):
    import torch
    from route_background import distant_seeds
    from train import Targets
    from train_data import capture, load_scene, split_cameras

    if not torch.cuda.is_available():
        raise RuntimeError("Rebuild the reference initialization on the NVIDIA runtime")
    if out.exists():
        raise FileExistsError(out)
    data, stereo = block / "colmap", block / "seeds.npz"
    views, source_xyz, source_rgb, digest = load_scene(
        data, size, stereo if stereo.is_file() else None
    )
    # The C++ COLMAP map does not guarantee iteration order across platforms.
    # Carry the ordering too. The receiver verifies the full multiset of rows.
    count = len(source_xyz)
    if stereo.is_file():
        with np.load(stereo) as other:
            count -= len(other["xyz"])
    targets = Targets(data, views, size, digest, accelerate=True)
    invalid = {name for name, area in targets.fractions.items() if area == 0}
    fixed = {capture(v)[0] for v in views if capture(v)[0] % 13 == 7}
    train, _, _ = split_cameras(views, 13, 80, invalid, fixed)
    matrices = np.stack([v.matrix for v in views])
    intrinsics = np.stack([v.intrinsics for v in views])
    centers = np.linalg.inv(matrices)[:, :3, 3]
    scale = 1.1 * float(
        np.percentile(np.linalg.norm(centers - np.median(centers, axis=0), axis=1), 95)
    )
    xyz, rgb, background = distant_seeds(
        targets,
        train,
        torch.from_numpy(matrices).cuda(),
        torch.from_numpy(intrinsics).cuda(),
        scale,
    )
    if quality is not None:
        pilot = json.loads(quality.read_text())
        if pilot["scene_sha256"] != digest.hexdigest() or pilot["size"] != size:
            raise ValueError("The supplied reference describes a different scene")
        if pilot["camera_geometry"]["distant"] != background:
            print("Regeneration differs from original metadata", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("xb") as file:
        np.savez_compressed(
            file,
            xyz=xyz,
            rgb=rgb,
            sparse_xyz=source_xyz[:count],
            sparse_rgb=source_rgb[:count],
            scene_sha256=digest.hexdigest(),
            camera_sha256=camera_digest(matrices, intrinsics),
            metadata=json.dumps(background, allow_nan=False),
            train_order=np.asarray([v.image_name for v in train]),
            size=size,
            scene_scale=scale,
            device=torch.cuda.get_device_name(),
        )
    print(
        json.dumps({"scene_sha256": digest.hexdigest(), **background, "out": str(out)})
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("block", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--size", type=int, default=960)
    parser.add_argument("--quality", type=Path)
    args = parser.parse_args()
    export(args.block, args.out, args.size, args.quality)
