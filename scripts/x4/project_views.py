"""Project each physical X4 lens separately; derive pinhole poses from its registered pose."""

import argparse
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import pycolmap as pc
from lens_projection import ROTS, SIDE, F, make_maps, recorded_side

ROOT = Path(sys.argv[2])
DATA = ROOT / "colmap"
LENSES = json.loads((ROOT / "sfm/calibrated-rig.json").read_text())[0]["cameras"]


def project(phase, times):
    cv2.setNumThreads(1)
    channels = ("images", "masks") if phase == "both" else (phase,)
    sensor = recorded_side(ROOT)
    backend = os.environ.get("SPLAT_X4_PROJECTOR", "auto")
    if backend not in {"auto", "cpu", "metal"}:
        raise ValueError("SPLAT_X4_PROJECTOR must be auto, cpu or metal")
    for lens in ["a", "b"]:
        start = perf_counter()
        maps = make_maps(LENSES["ab".index(lens)]["camera_params"], sensor_side=sensor)
        for channel in channels:
            for view in ROTS:
                (DATA / channel / f"{lens}_{view}").mkdir(parents=True, exist_ok=True)

        def load(n, lens=lens):
            photo = exclusion = None
            if "images" in channels:
                photo = cv2.imread(str(ROOT / "raw" / lens / f"{n:04}.jpg"))
                if photo is None:
                    raise FileNotFoundError(f"raw/{lens}/{n:04}.jpg")
                if photo.shape[:2] != (sensor, sensor):
                    raise ValueError("Physical lens dimensions changed during extraction")
            if "masks" in channels:
                exclusion = cv2.imread(
                    str(ROOT / "moving" / lens / f"{n:04}.png"), cv2.IMREAD_GRAYSCALE
                )
                if exclusion is None:
                    raise FileNotFoundError(f"moving/{lens}/{n:04}.png")
                exclusion = cv2.resize(exclusion, (800, 800), interpolation=cv2.INTER_NEAREST)
            return photo, exclusion

        def store(n, result, lens=lens):
            views, masks = result
            name = f"frame_{n:05}.jpg"
            for i, view in enumerate(ROTS):
                folder = f"{lens}_{view}"
                if "images" in channels:
                    path = DATA / "images" / folder / name
                    if not cv2.imwrite(str(path), views[i], [cv2.IMWRITE_JPEG_QUALITY, 95]):
                        raise OSError(f"Cannot write {path}")
                if "masks" in channels:
                    path = DATA / "masks" / folder / (name + ".png")
                    if not cv2.imwrite(str(path), masks[i]):
                        raise OSError(f"Cannot write {path}")

        if phase == "both" and (
            backend == "metal"
            or (backend == "auto" and sys.platform == "darwin" and len(times) >= 24)
        ):
            try:
                from metal_projection import pipeline, plan

                pipeline(times, load, plan(maps, sensor), store, maps)
            except (ImportError, RuntimeError, ValueError) as exc:
                if backend == "metal":
                    raise
                print(f"Retrying lens {lens} on CPU after {exc}", flush=True)
            else:
                print(f"lens {lens} Metal + CPU {perf_counter() - start:.3f}s", flush=True)
                continue

        def one(n, maps=maps):
            photo, exclusion = load(n)
            views, masks = [], []
            for m, small, valid in maps.values():
                if photo is not None:
                    views.append(cv2.remap(photo, *m, cv2.INTER_LINEAR))
                if exclusion is not None:
                    person = cv2.remap(exclusion, small, None, cv2.INTER_NEAREST)
                    masks.append(255 * np.uint8(valid & (person == 0)))
            store(n, (views, masks))

        with ThreadPoolExecutor(4) as pool:
            list(pool.map(one, times))
        print(f"lens {lens} CPU {perf_counter() - start:.3f}s", flush=True)


def convert(times):
    models = [
        pc.Reconstruction(path)
        for path in (ROOT / "sfm/sparse").iterdir()
        if (path / "images.bin").is_file()
    ]
    src = max(models, key=lambda model: model.num_reg_frames())
    out = pc.Reconstruction()
    cam = pc.Camera(
        camera_id=1,
        model="PINHOLE",
        width=SIDE,
        height=SIDE,
        params=[F, F, SIDE / 2, SIDE / 2],
    )
    out.add_camera_with_trivial_rig(cam)
    tracks = defaultdict(list)
    img_id = 0
    for item in sorted(src.images.values(), key=lambda im: im.name):
        lens, name = item.name.split("/")
        n = int(Path(name).stem.split("_")[1])
        if n not in times:
            continue
        obs = item.get_observation_points2D()
        ids = np.array([p.point3D_id for p in obs])
        uvs = np.array([p.xy for p in obs]).reshape(-1, 2)
        fisheye = src.cameras[item.camera_id]
        normalized = fisheye.cam_from_img(uvs)
        rays = np.column_stack((normalized, np.ones(len(uvs))))
        pose = item.cam_from_world()
        for view, m in ROTS.items():
            img_id += 1
            target_name = f"{lens}_{view}/{name}"
            rel = pc.Rigid3d(pc.Rotation3d(m.T), np.zeros(3))
            d = rays @ m
            xy = F * d[:, :2] / np.maximum(1e-8, d[:, 2:]) + SIDE / 2
            keep = (d[:, 2] > 0) & (xy.min(axis=1) >= 0) & (xy.max(axis=1) < SIDE)
            ix = np.flatnonzero(keep)
            if len(ix):
                mask = cv2.imread(
                    str(DATA / "masks" / (target_name + ".png")), cv2.IMREAD_GRAYSCALE
                )
                if mask is None:
                    raise FileNotFoundError(target_name)
                px = xy[ix].astype(int)
                ix = ix[mask[px[:, 1], px[:, 0]] > 0]
            new = pc.Image(name=target_name, keypoints=xy[ix].copy(), camera_id=1, image_id=img_id)
            out.add_image_with_trivial_frame(new, rel * pose)
            for j, pid in enumerate(ids[ix]):
                tracks[int(pid)].append((img_id, j, n))
    for pid, obs in tracks.items():
        # Overlapping virtual headings reuse the same physical detector pixels.
        # Masks may leave several copies of a feature from only one instant.
        if len({n for _, _, n in obs}) < 2:
            continue
        old = src.points3D[pid]
        tr = pc.Track()
        for i, j, _ in obs:
            tr.add_element(i, j)
        out.add_point3D(old.xyz, tr, old.color)
    (DATA / "sparse").mkdir(parents=True, exist_ok=True)
    out.update_point_3d_errors()
    out.write(DATA / "sparse")
    print(out.summary(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["images", "masks", "both", "model"])
    p.add_argument("workspace")
    a = p.parse_args()
    times = sorted(int(f.stem) for f in (ROOT / "raw/a").glob("*.jpg"))
    selected = ROOT / "captures.json"
    # Studio projects both channels during mapping. Only the subsequent
    # model conversion admits registered timestamps.
    if a.phase != "both":
        times = json.loads(selected.read_text()) if selected.exists() else times[::2]
    if a.phase == "model":
        convert(times)
    else:
        project(a.phase, times)
