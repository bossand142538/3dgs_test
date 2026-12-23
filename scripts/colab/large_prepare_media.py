"""Decode bounded native lens windows and project calibrated, masked pinhole views."""

import math
import os
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np
import pycolmap as pc
from scipy.spatial.transform import Rotation


def studio_pairs(folder, names, lo, hi, rate):
    """Share Mac Studio's paired sharpness score, fixed holdout clock and endpoints."""
    from x4.pair_sampling import choose_pairs, lens_score

    paths = [folder / lens / name for name in names for lens in "ab"]
    with ThreadPoolExecutor(4) as pool:
        scores = np.asarray(list(pool.map(lens_score, paths))).reshape(-1, 2)
    # Both backends decode two candidates per exposure in detail mode.
    count = min(len(names), hi - lo + 1, max(3, round(len(names) / 2)))
    if count < 2:
        raise ValueError("Not enough synchronized X4 exposures")
    selected = choose_pairs(scores, count, 2 if count >= 4 else None)
    groups = {}
    for idx, pos in enumerate(selected, lo):
        name = names[pos]
        n = int(Path(name).stem)
        groups[idx] = [(float(scores[pos].mean()), n, name, float(n / rate))]
    return groups


def decode_select(
    source, scratch, stream, lo, hi, fps, *, verify_hw_frames=False, timing=None,
    offset_seconds=0.0, duration_seconds=None, studio_selection=False,
):
    """Capture indices are absolute time bins. Overlapping windows select identical frames."""
    started = time.perf_counter()
    rate = Fraction(stream["avg_frame_rate"])
    start, end = offset_seconds + (lo - 1) / fps, offset_seconds + hi / fps
    if duration_seconds is not None:
        end = min(end, offset_seconds + duration_seconds)
    seek = max(0.0, start - 0.15)
    ffmpeg = ["ffmpeg", "-hide_banner", "-v", "error", "-nostdin", "-y"]
    helps = subprocess.check_output(
        ["ffmpeg", "-hide_banner", "-h", "full"], stderr=subprocess.STDOUT
    )
    modern = b"-fps_mode" in helps
    filt = (
        f"select='gte(t,{start:.9f})*lt(t,{end:.9f})*"
        f"gt(floor((t-{offset_seconds:.9f}+0.000001)*{2 * fps}),"
        f"floor((t-{offset_seconds:.9f}-{1 / float(rate):.12f}+0.000001)*{2 * fps}))'"
    )
    args = [
        "-threads",
        "4",
        "-ss",
        f"{seek:.9f}",
        "-t",
        str(end - seek + 0.1),
        "-copyts",
        "-i",
        str(source),
        "-filter_threads",
        "2",
    ]
    if not modern:
        args += ["-vsync", "0"]
    for i, l in enumerate("ab"):
        (scratch / "candidates" / l).mkdir(parents=True, exist_ok=True)
        args += [
            "-map",
            f"0:v:{i}",
            "-vf",
            filt,
            *(["-fps_mode", "passthrough"] if modern else []),
            "-enc_time_base",
            f"{rate.denominator}:{rate.numerator}",
            "-frame_pts",
            "1",
            "-threads",
            "2",
            "-q:v",
            "2",
            str(scratch / "candidates" / l / "%09d.jpg"),
        ]
    decoder = "software"
    hw_args = list(args)
    hw_flags = ["-hwaccel", "cuda"]
    if verify_hw_frames:
        fmt = "p010le" if "10" in stream.get("pix_fmt", "") else "nv12"
        hw_flags += ["-hwaccel_output_format", "cuda"]
        # hwdownload accepts only hardware frames. Filtering by timestamp first avoids
        # transferring the many native frames that never reach sharp-frame selection.
        hw_args = [
            arg + f",hwdownload,format={fmt}" if arg == filt else arg for arg in args
        ]
    try_hardware = sys.platform.startswith("linux") and os.environ.get(
        "CUDA_VISIBLE_DEVICES"
    ) not in ("", "-1")
    if (
        try_hardware
        and subprocess.run(ffmpeg + hw_flags + hw_args, check=False).returncode == 0
    ):
        decoder = "NVDEC"
    else:
        if try_hardware:
            print(
                "NVDEC failed; retrying both lenses with software decoding", flush=True
            )
            for partial in (scratch / "candidates").glob("*/*.jpg"):
                partial.unlink()
        subprocess.run(ffmpeg + args, check=True)
    decoded = time.perf_counter()
    pairs = [
        sorted(p.name for p in (scratch / "candidates" / l).glob("*.jpg")) for l in "ab"
    ]
    if pairs[0] != pairs[1] or not pairs[0]:
        raise RuntimeError("Unsynchronized or empty dual-lens window")
    for l in "ab":
        (scratch / "raw" / l).mkdir(exist_ok=True, parents=True)

    def score(filename):
        scores = []
        for lens in "ab":
            image = cv2.imread(
                str(scratch / "candidates" / lens / filename),
                cv2.IMREAD_REDUCED_GRAYSCALE_4,
            )
            if image is None:
                raise OSError(f"Corrupt sampled image {lens}/{filename}")
            n = image.shape[0]
            patch = image[n // 4 : 3 * n // 4, n // 4 : 3 * n // 4]
            exposure = np.mean((patch > 7) & (patch < 247))
            scores.append(math.log1p(cv2.Laplacian(patch, cv2.CV_32F).var()) * exposure)
        return float(np.mean(scores))

    cv2.setNumThreads(1)
    if studio_selection:
        groups = studio_pairs(scratch / "candidates", pairs[0], lo, hi, rate)
    else:
        groups = defaultdict(list)
        with ThreadPoolExecutor(4) as pool:
            for name, quality in zip(pairs[0], pool.map(score, pairs[0])):
                n = int(Path(name).stem)
                t = n / float(rate)
                idx = 1 + math.floor((t - offset_seconds + 1e-6) * fps)
                if lo <= idx <= hi:
                    groups[idx].append((quality, n, name, t))
    chosen = {}
    for idx, candidates in sorted(groups.items()):
        quality, frame, name, t = max(candidates, key=lambda c: (c[0], -c[1]))
        for lens in "ab":
            (scratch / "candidates" / lens / name).replace(
                scratch / "raw" / lens / f"{idx:04d}.jpg"
            )
        chosen[idx] = {"time": t, "native_frame": frame, "sharpness": quality}
    shutil.rmtree(scratch / "candidates")
    if not chosen:
        raise RuntimeError("No frames survived temporal sampling")
    if timing is not None:
        timing.update(
            decode=round(decoded - started, 3),
            sharp_selection=round(time.perf_counter() - decoded, 3),
        )
    return chosen, decoder


DIRECTIONS = {
    "mid": np.eye(3),
    "left": Rotation.from_euler("y", -62, degrees=True).as_matrix(),
    "right": Rotation.from_euler("y", 62, degrees=True).as_matrix(),
    "up": Rotation.from_euler("x", 62, degrees=True).as_matrix(),
    "down": Rotation.from_euler("x", -62, degrees=True).as_matrix(),
}


def lens_maps(params, width, side):
    focal = side / (2 * np.tan(np.deg2rad(50)))
    y, x = np.mgrid[:side, :side].astype(np.float32)
    dirs = np.stack(
        ((x + 0.5 - side / 2) / focal, (y + 0.5 - side / 2) / focal, np.ones_like(x)),
        axis=-1,
    )
    maps = {}
    fx, fy, cx, cy, *ks = params
    for view, rotation in DIRECTIONS.items():
        d = dirs @ rotation.T.astype(np.float32)
        radial = np.hypot(d[:, :, 0], d[:, :, 1])
        theta = np.arctan2(radial, d[:, :, 2])
        rho = (
            theta
            * (1 + sum(k * theta ** (2 + 2 * j) for j, k in enumerate(ks)))
            / np.maximum(radial, 1e-10)
        )
        u = ((cx + fx * rho * d[:, :, 0]) * width / 1600 - 0.5).astype("f4")
        v = ((cy + fy * rho * d[:, :, 1]) * width / 1600 - 0.5).astype("f4")
        valid = (
            (theta < np.deg2rad(93.5))
            & (u >= 2)
            & (v >= 2)
            & (u < width - 2)
            & (v < width - 2)
        )
        small = cv2.convertMaps(
            (u + 0.5) * 800 / width - 0.5,
            (v + 0.5) * 800 / width - 0.5,
            cv2.CV_16SC2,
            nninterpolation=True,
        )[0]
        maps[view] = (cv2.convertMaps(u, v, cv2.CV_16SC2), small, valid)
    return maps


def project_images(scratch, out, ids, lenses, width, side):
    cv2.setNumThreads(1)
    for lens, params in zip("ab", lenses):
        maps = lens_maps(params, width, side)
        project_lens_cpu(scratch, out, ids, lens, maps, width)


def project_lens_cpu(scratch, out, ids, lens, maps, width):
    for view in maps:
        for name in ["images", "masks"]:
            (out / name / f"{lens}_{view}").mkdir(parents=True, exist_ok=True)

    def one(n, lens=lens, maps=maps):
        rgb = cv2.imread(str(scratch / "raw" / lens / f"{n:04d}.jpg"))
        moving = cv2.imread(
            str(scratch / "moving" / lens / f"{n:04d}.png"), cv2.IMREAD_GRAYSCALE
        )
        if rgb is None or moving is None or rgb.shape[:2] != (width, width):
            raise ValueError(f"Missing native frame or mask for {lens}/{n}")
        for view, (mapping, small, valid) in maps.items():
            name = f"{lens}_{view}/frame_{n:05d}.jpg"
            image = cv2.remap(rgb, *mapping, cv2.INTER_LINEAR)
            mask = 255 * (
                valid & (cv2.remap(moving, small, None, cv2.INTER_NEAREST) == 0)
            ).astype("uint8")
            if not cv2.imwrite(
                str(out / "images" / name), image, [cv2.IMWRITE_JPEG_QUALITY, 94]
            ):
                raise OSError(f"Could not save {name}")
            if not cv2.imwrite(str(out / "masks" / (name + ".png")), mask):
                raise OSError(f"Could not save mask {name}")

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(one, sorted(ids)))


def project(scratch, out, model, ids, lenses, width, side=1152):
    project_images(scratch, out, ids, lenses, width, side)
    return project_tracks(out, model, ids, side)


def project_tracks(out, model, ids, side):
    focal = side / (2 * np.tan(np.deg2rad(50)))
    new = pc.Reconstruction()
    new.add_camera_with_trivial_rig(
        pc.Camera(
            camera_id=1,
            model="PINHOLE",
            width=side,
            height=side,
            params=[focal, focal, side / 2, side / 2],
        )
    )
    tracks = defaultdict(list)
    for im in sorted(model.images.values(), key=lambda im: im.name):
        lens, name = im.name.split("/")
        n = int(Path(name).stem.split("_")[-1])
        if n not in ids or not im.has_pose:
            continue
        obs = im.get_observation_points2D()
        uv = np.array([p.xy for p in obs]).reshape(-1, 2)
        pts = np.array([p.point3D_id for p in obs])
        rays = np.column_stack(
            (model.cameras[im.camera_id].cam_from_img(uv), np.ones(len(uv)))
        )
        for view, rot in DIRECTIONS.items():
            target = f"{lens}_{view}/{name}"
            ray = rays @ rot
            xy = focal * ray[:, :2] / np.maximum(1e-8, ray[:, 2:]) + side / 2
            ix = np.where((ray[:, 2] > 0) & (xy.min(1) >= 0) & (xy.max(1) < side))[0]
            if len(ix):
                mask = cv2.imread(
                    str(out / "masks" / (target + ".png")), cv2.IMREAD_GRAYSCALE
                )
                pix = xy[ix].astype(int)
                ix = ix[mask[pix[:, 1], pix[:, 0]] > 0]
            image_id = new.num_images() + 1
            image = pc.Image(
                name=target, keypoints=xy[ix].copy(), camera_id=1, image_id=image_id
            )
            new.add_image_with_trivial_frame(
                image,
                pc.Rigid3d(pc.Rotation3d(rot.T), np.zeros(3)) * im.cam_from_world(),
            )
            for j, k in enumerate(pts[ix]):
                tracks[int(k)].append((image_id, j, n))
    for k, observations in tracks.items():
        # Multiple virtual directions at one instant share the physical detector.
        if len({n for _, _, n in observations}) >= 2:
            tr = pc.Track()
            for i, j, _ in observations:
                tr.add_element(i, j)
            pt = model.points3D[k]
            new.add_point3D(pt.xyz, tr, pt.color)
    (out / "sparse").mkdir(exist_ok=True)
    new.update_point_3d_errors()
    new.write(out / "sparse")
    return new.num_points3D(), new.num_reg_images()
