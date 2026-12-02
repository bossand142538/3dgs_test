"""Build a training-only COLMAP input with the photometrically validated stereo seeds."""

import json
import sys
from pathlib import Path

import numpy as np
import pycolmap as pc
from scipy.spatial import cKDTree

W = Path(sys.argv[1])
base = W / "colmap"
data = W / "colmap-stereo"
(data / "sparse").mkdir(parents=True, exist_ok=True)
for n in ["images", "masks"]:
    if not (data / n).exists():
        (data / n).symlink_to(base / n, target_is_directory=True)
r = pc.Reconstruction(base / "sparse")
pts = np.stack([p.xyz for p in r.points3D.values()])
with np.load(W / "stereo/seeds.npz") as a:
    xyz = a["xyz"]
    rgb = a["rgb"]
d = cKDTree(pts).query(xyz, workers=3)[0]
radius = np.median(np.linalg.norm(pts - np.median(pts, axis=0), axis=1))
keep = (d > 0.0015 * radius) & np.isfinite(xyz).all(axis=1)
for p, c in zip(xyz[keep], rgb[keep], strict=True):
    r.add_point3D(p, pc.Track(), c)
r.write(data / "sparse")
print(json.dumps(dict(sparse=len(pts), added=int(keep.sum()), total=r.num_points3D())))
