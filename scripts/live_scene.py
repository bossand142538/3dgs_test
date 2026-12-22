"""Publish bounded 3D snapshots in the original COLMAP world coordinates."""

import json
import os
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement


def write_json(path, payload):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, allow_nan=False))
    temp.replace(path)


def write_vertices(path, vertices):
    temp = path.with_suffix(".tmp")
    PlyData([PlyElement.describe(vertices, "vertex")], byte_order="<").write(temp)
    temp.replace(path)


def sample_indices(count, limit):
    return np.linspace(0, count - 1, min(count, limit), dtype=int)


def camera_records(model):
    """Record each measured pose and intrinsics in the training coordinate frame."""
    images = sorted(model.images.values(), key=lambda im: im.name)
    cameras = []
    for im in images:
        pose = im.cam_from_world().rotation.matrix()
        cam = model.cameras[im.camera_id]
        k = cam.calibration_matrix()
        cameras.append(dict(
            name=im.name, position=im.projection_center().tolist(),
            forward=pose[2].tolist(), up=(-pose[1]).tolist(),
            aspect=cam.width / cam.height,
            focalRatio=float(k[0, 0] / k[1, 1]),
            principalPoint=[float(k[0, 2] / cam.width), float(k[1, 2] / cam.height)],
            fov=float(np.degrees(2 * np.arctan(cam.height / (2 * k[1, 1])))),
        ))
    return cameras


def publish_cameras(model, folder):
    folder.mkdir(parents=True, exist_ok=True)
    cameras = camera_records(model)
    ids = np.asarray(list(model.points3D.keys()))
    points = [model.points3D[int(ids[i])] for i in sample_indices(len(ids), 100_000)]
    vertices = np.empty(len(points), dtype=[(n, "<f4") for n in ("x", "y", "z")]
                        + [(n, "u1") for n in ("red", "green", "blue")])
    if points:
        xyz = np.array([p.xyz for p in points])
        for name, col in zip(vertices.dtype.names, np.column_stack((xyz, [p.color for p in points])).T):
            vertices[name] = col
    positions = np.array([c["position"] for c in cameras])
    focus = np.median(xyz if points else positions, axis=0)
    radius = max(.001, float(np.percentile(np.linalg.norm(positions - focus, axis=1), 75)),
                 float(np.percentile(np.linalg.norm(xyz - focus, axis=1), 75)) if points else 0)
    write_vertices(folder / "points.ply", vertices)
    write_json(folder / "cameras.json", dict(cameras=cameras, focus=focus.tolist(),
                                             radius=radius, points=len(vertices)))


def publish_gaussians(model, folder, phase, step):
    # The live PLY carries DC colour and a bounded sample. The final export retains all SH bands.
    n = model.means.shape[1]
    indices = sample_indices(n, 200_000)
    fields = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
              "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    columns = [np.asarray(a)[0][indices].reshape(len(indices), -1) for a in
               (model.means, model.features_dc, model.opacity_logits, model.log_scales, model.quats)]
    vertices = np.ascontiguousarray(np.column_stack(columns), dtype="<f4").view(
        [(f, "<f4") for f in fields]).reshape(-1)
    folder.mkdir(parents=True, exist_ok=True)
    name = f"{phase}-{step:06}.ply"
    write_vertices(folder / name, vertices)
    write_json(folder / "latest.json", dict(file=name, phase=phase, step=step, splats=len(vertices)))
    # Retain the previous revision for browsers that already fetched its manifest.
    snapshots = sorted(folder.glob("*-*.ply"), key=lambda p: p.stat().st_mtime_ns)
    for old in snapshots[:-2]:
        old.unlink(missing_ok=True)


def training_snapshot(model, phase, step):
    destination = os.environ.get("SPLAT_STUDIO_LIVE_DIR")
    if destination:
        try:
            publish_gaussians(model, Path(destination), phase, step)
        except Exception as exc:
            print(f"Skipping 3D preview at {phase} step {step}: {exc}", flush=True)


if __name__ == "__main__":
    import sys
    import pycolmap

    publish_cameras(pycolmap.Reconstruction(sys.argv[1]), Path(sys.argv[2]))
