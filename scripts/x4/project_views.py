"""Project each physical X4 lens separately; derive pinhole poses from its registered pose."""

import argparse
import json
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pycolmap as pc
from scipy.spatial.transform import Rotation

ROOT = Path(sys.argv[2])
DATA = ROOT / "colmap"
SIDE = 1152
F = SIDE / (2 * np.tan(np.deg2rad(100 / 2)))
LENSES = json.loads((ROOT / "sfm/calibrated-rig.json").read_text())[0]["cameras"]
# Each rotation maps the virtual optical frame into the physical lens frame.
ROTS = {
    "mid": np.eye(3),
    "left": Rotation.from_euler("y", -62, degrees=True).as_matrix(),
    "right": Rotation.from_euler("y", 62, degrees=True).as_matrix(),
    "up": Rotation.from_euler("x", 62, degrees=True).as_matrix(),
    "down": Rotation.from_euler("x", -62, degrees=True).as_matrix(),
}


def make_maps(lens):
    fyx = LENSES["ab".index(lens)]["camera_params"]
    fx, fy, cx, cy, *ks = fyx
    y, x = np.mgrid[:SIDE, :SIDE].astype(np.float32)
    dirs = np.stack(
        ((x + 0.5 - SIDE / 2) / F, (y + 0.5 - SIDE / 2) / F, np.ones_like(x)), axis=-1
    )
    out = {}
    for key, r in ROTS.items():
        d = dirs @ r.T.astype(np.float32)
        radial = np.hypot(d[:, :, 0], d[:, :, 1])
        theta = np.arctan2(radial, d[:, :, 2])
        poly = 1 + sum(k * theta ** (2 + 2 * i) for i, k in enumerate(ks))
        scale = theta * poly / np.maximum(radial, 1e-10)
        u = ((cx + scale * fx * d[:, :, 0]) * 2.4 - 0.5).astype(np.float32)
        v = ((cy + scale * fy * d[:, :, 1]) * 2.4 - 0.5).astype(np.float32)
        valid = (
            (theta < np.deg2rad(93.5)) & (u >= 2) & (v >= 2) & (u < 3837) & (v < 3837)
        )
        out[key] = (
            cv2.convertMaps(u, v, cv2.CV_16SC2),
            cv2.convertMaps(
                (u + 0.5) / 4.8 - 0.5,
                (v + 0.5) / 4.8 - 0.5,
                cv2.CV_16SC2,
                nninterpolation=True,
            )[0],
            valid,
        )
    return out


def project(phase, times):
    cv2.setNumThreads(1)
    channels = ("images", "masks") if phase == "both" else (phase,)
    for lens in ["a", "b"]:
        maps = make_maps(lens)
        for channel in channels:
            for view in ROTS:
                (DATA / channel / f"{lens}_{view}").mkdir(parents=True, exist_ok=True)

        def one(n, lens=lens, maps=maps):
            name = f"frame_{n:05}.jpg"
            if "images" in channels:
                photo = cv2.imread(str(ROOT / "raw" / lens / f"{n:04}.jpg"))
                if photo is None:
                    raise FileNotFoundError(f"raw/{lens}/{n:04}.jpg")
            if "masks" in channels:
                exclusion = cv2.imread(
                    str(ROOT / "moving" / lens / f"{n:04}.png"), cv2.IMREAD_GRAYSCALE
                )
                if exclusion is None:
                    raise FileNotFoundError(f"moving/{lens}/{n:04}.png")
                exclusion = cv2.resize(exclusion, (800, 800), interpolation=cv2.INTER_NEAREST)
            for view, (m, small, valid) in maps.items():
                folder = f"{lens}_{view}"
                if "images" in channels:
                    rgb = cv2.remap(photo, *m, cv2.INTER_LINEAR)
                    path = DATA / "images" / folder / name
                    if not cv2.imwrite(str(path), rgb, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                        raise OSError(f"Cannot write {path}")
                if "masks" in channels:
                    person = cv2.remap(exclusion, small, None, cv2.INTER_NEAREST)
                    mask = 255 * np.uint8(valid & (person == 0))
                    path = DATA / "masks" / folder / (name + ".png")
                    if not cv2.imwrite(str(path), mask):
                        raise OSError(f"Cannot write {path}")

        with ThreadPoolExecutor(4) as pool:
            list(pool.map(one, times))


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
            new = pc.Image(
                name=target_name, keypoints=xy[ix].copy(), camera_id=1, image_id=img_id
            )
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
