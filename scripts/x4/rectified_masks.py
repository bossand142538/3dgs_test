"""Detect full bodies on pinhole views and send the exclusions back to each fisheye."""

import json
import subprocess
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


def charts(params, mask_side=800, side=640):
    """LUT pairs for a 1600px SfM fisheye, including rays beyond 90 degrees."""
    fx, fy, cx, cy, *ks = params
    yy, xx = np.mgrid[:mask_side, :mask_side].astype(np.float32) + 0.5
    dx = (xx * (1600 / mask_side) - cx) / fx
    dy = (yy * (1600 / mask_side) - cy) / fy
    radius = np.hypot(dx, dy)
    theta = np.minimum(radius, 1.64)
    # Invert the calibrated COLMAP OPENCV_FISHEYE radial polynomial.
    for _ in range(6):
        terms = [k * theta ** (2 * i + 2) for i, k in enumerate(ks)]
        derivative = 1 + sum((2 * i + 3) * q for i, q in enumerate(terms))
        error = theta * (1 + sum(terms)) - radius
        theta = np.clip(theta - error / np.maximum(0.1, derivative), 0, 1.65)
    s = np.sin(theta) / np.maximum(radius, 1e-8)
    lens = np.stack((dx * s, dy * s, np.cos(theta)), axis=2)
    y, x = np.mgrid[:side, :side].astype(np.float32) + 0.5
    focal = side / (2 * np.tan(np.deg2rad(46)))
    pinhole = np.stack(((x - side / 2) / focal, (y - side / 2) / focal, np.ones_like(x)), axis=2)
    tilt = Rotation.from_euler("x", -17, degrees=True).as_matrix()
    for heading in (-61, 0, 61):
        rotation = (Rotation.from_euler("y", heading, degrees=True).as_matrix() @ tilt).astype(
            np.float32
        )
        a, b, c = (pinhole @ rotation.T).transpose(2, 0, 1)
        length = np.hypot(a, b)
        angle = np.arctan2(length, c)
        poly = 1 + sum(k * angle ** (2 * i + 2) for i, k in enumerate(ks))
        gain = angle * poly / np.maximum(1e-7, length)
        u = np.where(angle < 1.63, cx + fx * a * gain - 0.5, -1)
        v = cy + fy * b * gain - 0.5
        project = cv2.convertMaps(u.astype("f4"), v.astype("f4"), cv2.CV_16SC2)
        rays = lens @ rotation
        reverse = rays[:, :, :2] * focal / np.maximum(rays[:, :, 2:], 1e-6) + (side - 1) / 2
        reverse[(rays[:, :, 2] <= 0) | (theta >= 1.63)] = -1
        restore = cv2.convertMaps(reverse.astype("f4"), None, cv2.CV_16SC2, nninterpolation=True)[0]
        yield project, restore


def augment(root, records, directory, binary):
    calibration = json.loads((root / "sfm/calibrated-rig.json").read_text())[0]["cameras"]
    maps = {cam["image_prefix"].rstrip("/"): list(charts(cam["camera_params"])) for cam in calibration}

    def detect(batch):
        inputs, outputs, command = [], [], [binary, "--rectified"]
        for lens, image, dest in batch:
            frame = root / "sfm/images" / lens / f"frame_{int(image.stem):05d}.jpg"
            photo = cv2.imread(str(frame))
            if photo is None:
                raise FileNotFoundError(frame)
            for i, (forward, reverse) in enumerate(maps[lens]):
                view = cv2.remap(photo, *forward, cv2.INTER_LINEAR)
                name = directory / f"{lens}-{i}-{image.stem}.jpg"
                mask = name.with_suffix(".png")
                if not cv2.imwrite(str(name), view):
                    raise OSError(name)
                command.extend([name, name, mask])
                inputs.append(name)
                outputs.append((dest, mask, reverse))
        subprocess.run(command, check=True)
        extra = {}
        for dest, mask, reverse in outputs:
            data = cv2.imread(str(mask), 0)
            if data is None:
                raise FileNotFoundError(mask)
            if np.any(data > 64):
                projected = cv2.remap(data, reverse, None, cv2.INTER_NEAREST)
                extra[dest] = np.maximum(extra.get(dest, 0), projected)
            mask.unlink()
        for name in inputs:
            name.unlink()
        enlarged = 0
        for dest, projected in extra.items():
            initial = cv2.imread(str(dest), 0)
            if initial is None:
                raise FileNotFoundError(dest)
            mask = cv2.dilate(
                np.uint8(projected > 64) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            )
            added = int(np.count_nonzero((mask > 0) & (initial == 0)))
            if added and added < 0.24 * mask.size:
                if not cv2.imwrite(str(dest), initial | mask):
                    raise OSError(dest)
                enlarged += 1
        return enlarged

    with ThreadPoolExecutor(3) as pool:
        total = sum(pool.map(detect, [records[i : i + 18] for i in range(0, len(records), 18)]))
    print(f"Rectified person coverage extended in {total}/{len(records)} lens frames", flush=True)
    return total
