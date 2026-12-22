"""Build an initialization using masked training observations in the original coordinates."""

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pycolmap as pc
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from video_sampling import holdout_positions
from x4.background import sky_shell
from x4.stereo_seeds import capture


def training_colors(data, scene, training):
    """Recompute track colors without using held-out frames or masked pixels.

    Calibration uses all camera poses. Photometric evidence, including every
    sparse color passed to the trainer, comes from training captures only.
    """
    indices = {pid: i for i, pid in enumerate(scene.points3D)}
    n = len(indices)
    total = np.zeros((n, 3), dtype=np.float64)
    count = np.zeros(n, dtype=np.int32)
    first = np.full(n, -1, dtype=np.int32)
    multi = np.zeros(n, dtype=bool)

    def observations(im):
        photo = cv2.imread(str(data / "images" / im.name))
        mask = cv2.imread(str(data / "masks" / (im.name + ".png")), 0)
        if photo is None or mask is None:
            raise FileNotFoundError(im.name)
        if photo.shape[:2] != mask.shape:
            raise ValueError(f"Unaligned mask for {im.name}")
        # Read the calibrated pixel center for each actual feature track.
        points = im.get_observation_points2D()
        ids = np.fromiter((indices[p.point3D_id] for p in points), dtype=np.int32)
        xy = np.asarray([p.xy for p in points]).reshape(-1, 2)
        x, y = np.floor(xy).astype(np.int32).T
        h, w = mask.shape
        keep = (x >= 0) & (y >= 0) & (x < w) & (y < h)
        ids, x, y = ids[keep], x[keep], y[keep]
        good = mask[y, x] == 255
        return capture(im.name), ids[good], photo[y[good], x[good], ::-1]

    cv2.setNumThreads(1)
    with ThreadPoolExecutor(4) as pool:
        for t, ids, colors in pool.map(observations, training):
            # A physical capture can appear in multiple virtual directions.
            multi[ids] |= (first[ids] != -1) & (first[ids] != t)
            fresh = first[ids] != t
            ids = ids[fresh]
            first[ids] = t
            total[ids] += colors[fresh]
            count[ids] += 1
    color = np.uint8(np.rint(total / np.maximum(1, count)[:, None]))
    keep = multi & (count >= 2)
    if keep.sum() < 3:
        raise ValueError("Insufficient unmasked multi-view color observations")
    for pid, i in indices.items():
        if keep[i]:
            scene.points3D[pid].color = color[i]
        else:
            scene.delete_point3D(pid)
    return {"sparseInput": n, "sparse": int(keep.sum()), "unsupportedTracks": int((~keep).sum())}


def build(work, background=True, *, measure_edges=False):
    base = work / "colmap"
    data = work / "colmap-stereo"
    if data.exists():
        raise FileExistsError(f"Training initialization must be new: {data}")
    scene = pc.Reconstruction(base / "sparse")
    views = list(scene.images.values())
    metrics = work / "stereo/metrics.json"
    times = sorted({capture(im.name) for im in views})
    held = {times[i] for i in holdout_positions(len(times))}
    from x4.human_volume import locate, training_masks, within_volumes

    frame, volumes = None, []
    if metrics.exists():
        stats = json.loads(metrics.read_text())
        if stats["split"] != "train" or set(stats["holdout_times"]) != held:
            raise ValueError("Initialization requires training-only depth maps for the same captures")
        frame, volumes, _ = locate(work, stats)
    data.mkdir(parents=True)
    (data / "images").symlink_to(base / "images", target_is_directory=True)
    approved = None
    observed = np.empty((0, 16))
    local = None
    if measure_edges and volumes:
        from x4.occlusion_evidence import prepare

        approved, observed, local = prepare(work, frame, volumes, held)
    extended, recovered, pixels = training_masks(
        base, data / "masks", scene, held, frame, volumes, approved=approved
    )
    training = sorted(
        [im for im in views if capture(im.name) not in held], key=lambda im: (capture(im.name), im.name)
    )
    report = training_colors(data, scene, training)
    # Expose only points with repeated unmasked observations. The raw SfM
    # reconstruction can still contain colors contributed by occluders.
    if destination := os.environ.get("SPLAT_STUDIO_LIVE_DIR"):
        from live_scene import publish_cameras

        try:
            publish_cameras(scene, Path(destination))
        except Exception as exc:
            print(f"Skipping camera preview: {exc}", flush=True)
    report.update(trainingMasksExtended=extended, personVolumes=len(volumes))
    report.update(holdoutTimes=sorted(held), added=0, sky=None)
    pts = np.stack([p.xyz for p in scene.points3D.values()])
    if (work / "stereo/seeds.npz").exists():
        if not metrics.exists():
            raise ValueError("Missing training evidence for seeds")
        with np.load(work / "stereo/seeds.npz") as a:
            xyz = a["xyz"]
            rgb = a["rgb"]
        d = cKDTree(pts).query(xyz, workers=3)[0]
        radius = np.median(np.linalg.norm(pts - np.median(pts, axis=0), axis=1))
        keep = (d > 0.0015 * radius) & np.isfinite(xyz).all(axis=1)
        keep &= ~within_volumes(xyz, frame, volumes)
        for p, c in zip(xyz[keep], rgb[keep], strict=True):
            scene.add_point3D(p, pc.Track(), c)
        report["added"] = int(keep.sum())
    if local is not None:
        track_ids = np.empty(0, dtype=np.int64)
        scene_ids = []
        if len(observed):
            # Keep the measured XYZ and reference RGB together. Discard
            # duplicates, never turn a gap into a synthetic surface.
            cloud = np.stack([p.xyz for p in scene.points3D.values()])
            dist = cKDTree(cloud).query(observed[:, :3])[0]
            keep = dist > 0.003 * frame.height
            track_ids = np.flatnonzero(keep)
            for row in observed[keep]:
                scene_ids.append(scene.add_point3D(row[:3], pc.Track(), row[3:6].astype("u1")))
        with (work / "occlusion-observations/applied.npz").open("xb") as stream:
            np.savez(stream, rows=track_ids, points=np.asarray(scene_ids, dtype=np.uint64))
        local.update(added=len(scene_ids), releasedViews=recovered, releasedPixels=pixels)
        report["observedEdges"] = local
    if background:
        shell = sky_shell(data, scene, training, pts)
        if shell is not None:
            xyz, rgb, report["sky"] = shell
            for p, c in zip(xyz, rgb, strict=True):
                scene.add_point3D(p, pc.Track(), c)
    (data / "sparse").mkdir(parents=True)
    scene.write(data / "sparse")
    report["total"] = scene.num_points3D()
    (data / "initialization.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)
    return report


if __name__ == "__main__":
    build(Path(sys.argv[1]).resolve(), measure_edges="--measure-edges" in sys.argv[2:])
