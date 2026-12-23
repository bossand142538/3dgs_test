"""Estimate depth from calibrated stereo triples and retain agreeing pixels."""

from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
import pycolmap

from room_pipeline import ROOM, publish

WORK = Path("work/room")
SIZE = (768, 432)


@dataclass
class View:
    name: str
    K: np.ndarray
    rotation: np.ndarray
    translation: np.ndarray
    center: np.ndarray
    sparse: np.ndarray


@lru_cache(maxsize=20)
def image(name):
    photo = cv2.imread(str(WORK / "colmap/images" / name))
    if photo is None:
        raise FileNotFoundError(name)
    return cv2.resize(photo, SIZE, interpolation=cv2.INTER_AREA)


def geometry(reconstruction, size=SIZE):
    cloud = {idx: point.xyz for idx, point in reconstruction.points3D.items()}
    views = []
    for item in sorted(reconstruction.images.values(), key=lambda value: value.name):
        camera = reconstruction.cameras[item.camera_id]
        K = np.asarray(camera.calibration_matrix(), dtype=np.float64)
        K[0] *= size[0] / camera.width
        K[1] *= size[1] / camera.height
        pose = item.cam_from_world().matrix()
        observations = item.get_observation_points2D()
        xyz = np.asarray([cloud[point.point3D_id] for point in observations]).reshape(-1, 3)
        xy = np.asarray([point.xy for point in observations]).reshape(-1, 2)
        xy *= [size[0] / camera.width, size[1] / camera.height]
        depth = xyz @ pose[2, :3] + pose[2, 3]
        views.append(View(item.name, K, pose[:3, :3], pose[:3, 3], item.projection_center(),
                          np.column_stack((xy, depth))))
    return views


def pick_peers(reference_index, views):
    reference = views[reference_index]
    ranked = []
    for index in range(max(0, reference_index - 13), min(reference_index + 14, len(views))):
        if index == reference_index:
            continue
        peer = views[index]
        delta = reference.rotation @ (peer.center - reference.center)
        distance = np.linalg.norm(delta)
        alignment = reference.rotation[2] @ peer.rotation[2]
        if 0.20 <= distance <= 1.25 and abs(delta[0]) > distance * 0.72 and alignment > 0.945:
            score = abs(distance - 0.54) + 1.5 * (1 - alignment)
            ranked.append((score, index))
    ranked.sort()
    earlier = [index for _, index in ranked if index < reference_index]
    later = [index for _, index in ranked if index > reference_index]
    chosen = earlier[:2] + later[:2]
    chosen.extend([index for _, index in ranked if index not in chosen][:4-len(chosen)])
    return [views[index] for index in chosen]


def disparity(left, right, minimum, count):
    matcher = cv2.StereoSGBM_create(minDisparity=minimum, numDisparities=count, blockSize=5,
                                    P1=8 * 5 * 5, P2=32 * 5 * 5, uniquenessRatio=12,
                                    speckleWindowSize=70, speckleRange=2, disp12MaxDiff=1,
                                    mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    return matcher.compute(left, right).astype(np.float32) / 16.0


@lru_cache(maxsize=4)
def _reference_grid(size, intrinsics):
    """Pixel centres and pinhole rays shared by every pair with the same calibration."""
    width, height = size
    xy = np.empty((height, width, 2), dtype=np.float32)
    xy[..., 0] = np.arange(width)
    xy[..., 1] = np.arange(height)[:, None]
    pixels = xy.reshape(-1, 1, 2)
    k = np.asarray(intrinsics, dtype=np.float64).reshape(3, 3)
    rays = cv2.undistortPoints(pixels, k, None).reshape(height, width, 2)
    pixels.flags.writeable = rays.flags.writeable = False
    return pixels, rays


def stereo_depth(reference, peer, *, load_image=image, size=SIZE, near_match=1.55,
                 depth_limits=(0.35, 65.0), matcher=None):
    R = peer.rotation @ reference.rotation.T
    T = (peer.translation - R @ reference.translation).reshape(3, 1)
    zero = np.zeros(4)
    R1, R2, P1, P2, _, _, _ = cv2.stereoRectify(reference.K, zero, peer.K, zero, size, R, T,
                                               flags=cv2.CALIB_ZERO_DISPARITY, alpha=-1.0)
    axis = int(abs(P2[1, 3]) > abs(P2[0, 3]))
    if abs(P2[axis, 3]) < 1e-8:
        return np.zeros(size[::-1], dtype=np.float32)
    maps = [cv2.initUndistortRectifyMap(view.K, zero, Rn, Pn, size, cv2.CV_32FC1)
            for view, Rn, Pn in ((reference, R1, P1), (peer, R2, P2))]
    rectified = [cv2.remap(cv2.cvtColor(load_image(view.name), cv2.COLOR_BGR2GRAY), mx, my, cv2.INTER_LINEAR)
                 for view, (mx, my) in zip((reference, peer), maps, strict=True)]
    if axis == 1:
        rectified = [np.ascontiguousarray(photo.T) for photo in rectified]
    flow = -P2[axis, 3]
    count = int(np.clip(np.ceil(abs(flow) / near_match / 16) * 16, 48, 160))
    count = min(count, ((rectified[0].shape[1] - 6) // 16) * 16)
    if count < 16:
        return np.zeros(size[::-1], dtype=np.float32)
    left_min = 0 if flow > 0 else 1 - count
    right_min = 1 - count - left_min
    if matcher is None:
        left = disparity(rectified[0], rectified[1], left_min, count)
        right = disparity(rectified[1], rectified[0], right_min, count)
    else:
        left, right = matcher(*rectified, 1 if flow > 0 else -1, count)
    h, w = left.shape
    xr = np.rint(np.arange(w, dtype=np.float32) - left).astype(np.int32)
    back = right[np.arange(h)[:, None], np.clip(xr, 0, w - 1)]
    valid = (xr >= 0) & (xr < w) & (left * np.sign(flow) >= 2.5)
    valid &= (left > left_min - 1) & (back > right_min - 1)
    valid &= (back * np.sign(flow) <= -2.5) & (abs(left + back) <= 1.25)
    # Reject homogeneous pixels away from visible borders. They can agree by chance.
    local_std = cv2.blur(rectified[0].astype(np.float32) ** 2, (7, 7)) - cv2.blur(rectified[0].astype(np.float32), (7, 7)) ** 2
    valid &= local_std > 4
    rectified_depth = np.where(valid, abs(flow) / np.maximum(abs(left), 1), 0).astype(np.float32)

    if axis == 1:
        rectified_depth = np.ascontiguousarray(rectified_depth.T)
    pixels, normalized = _reference_grid(tuple(size), tuple(reference.K.ravel()))
    # Views are already pinhole images. An explicit zero vector still runs the
    # iterative inverse distortion solver in OpenCV, whereas None skips it.
    rect = cv2.undistortPoints(pixels, reference.K, None, R=R1, P=P1[:, :3]).reshape(normalized.shape)
    zscale = normalized @ R1[2, :2] + R1[2, 2]
    depth = cv2.remap(rectified_depth, rect[..., 0], rect[..., 1], cv2.INTER_NEAREST) / np.maximum(zscale, 0.05)
    return np.where((depth > depth_limits[0]) & (depth < depth_limits[1]), depth, 0).astype(np.float32)


def agreement(pairs, absolute_tolerance=0.10):
    values = np.stack(pairs)
    result = np.zeros_like(values[0])
    support = np.zeros_like(values[0], dtype=np.uint8)
    for a in values:
        valid = (a > 0) & (values > 0) & (abs(a - values) < np.maximum(absolute_tolerance, np.minimum(a, values) * 0.048))
        count = valid.sum(axis=0)
        trusted = (count >= 2) & (count > support)
        result[trusted] = (np.sum(values * valid, axis=0) / np.maximum(count, 1))[trusted]
        support[trusted] = count[trusted]
    return result


def sparse_error(view, depth):
    h, w = depth.shape
    x, y = np.rint(view.sparse[:, :2]).astype(np.int32).T
    valid = (x >= 0) & (x < w) & (y >= 0) & (y < h) & (view.sparse[:, 2] > 0)
    observed = depth[y[valid], x[valid]]
    expected = view.sparse[valid, 2]
    usable = observed > 0
    if np.count_nonzero(usable) < 12:
        return None
    return float(np.median(abs(observed[usable] - expected[usable]) / expected[usable]))


def depth_colors(depth):
    scale = 1 - np.clip((np.log(np.maximum(depth, 1.5)) - np.log(2)) / (np.log(25) - np.log(2)), 0, 1)
    colors = cv2.applyColorMap(np.uint8(scale * 255), cv2.COLORMAP_INFERNO)
    colors[depth <= 0] = (32, 39, 36)
    return cv2.cvtColor(colors, cv2.COLOR_BGR2RGB)


def visual(index, view, pairs, combined):
    page = Image.new("RGB", (3 * 410 + 20, 256), "#202722")
    draw = ImageDraw.Draw(page)
    photos = [cv2.cvtColor(image(view.name), cv2.COLOR_BGR2RGB), depth_colors(pairs[0]), depth_colors(combined)]
    captions = ["Captured frame", "One stereo pair", "Agreement across multiple views"]
    for i, (array, caption) in enumerate(zip(photos, captions, strict=True)):
        x = 5 + i * 414
        page.paste(Image.fromarray(array).resize((410, 230), Image.Resampling.LANCZOS), (x, 22))
        draw.text((x, 4), caption, fill="#e8f1ea")
    name = f"depth-{index:03d}.webp"
    page.save(ROOM / name, quality=92)
    return {"path": name, "label": f"{view.name} · สีอุ่นอยู่ใกล้ สีเข้มคือไม่มีค่าความลึกที่ยืนยันได้"}


def main():
    cv2.setNumThreads(4)
    registration = json.loads((WORK / "registration.json").read_text())
    holdout = set(registration["holdout"])
    reconstruction = pycolmap.Reconstruction(str(WORK / "colmap/sparse"))
    all_views = geometry(reconstruction)
    views = [view for view in all_views if view.name not in holdout]
    references = [(index, view) for index, view in enumerate(views) if index % 2 == 0]
    out = WORK / "depth"
    out.mkdir(exist_ok=True)
    rows, gallery = [], []
    publish("depth", "running", "กำลังจับคู่ภาพจากกล้องใกล้เคียงและตรวจว่าระยะตรงกัน",
            current=0, total=len(references))
    for counter, (index, view) in enumerate(references, start=1):
        peers = pick_peers(index, views)
        if len(peers) >= 2:
            pairs = [stereo_depth(view, peer) for peer in peers]
            combined = agreement(pairs)
            coverage = float(np.mean(combined > 0))
            error = sparse_error(view, combined)
            if coverage > 0.08 and error is not None and error < 0.075:
                np.savez_compressed(out / Path(view.name).with_suffix(".npz"),
                                    depth=combined, K=view.K, rotation=view.rotation, translation=view.translation)
                rows.append({"view": view.name, "peers": [peer.name for peer in peers],
                             "coverage": coverage, "sparse_error": error})
                if not gallery or len(rows) in (15, 30, 45, 60, 75):
                    gallery.append(visual(index, view, pairs, combined))
        if counter % 5 == 0:
            publish("depth", "running", "กำลังเทียบระยะจากหลายคู่กล้อง และตรวจเทียบกับจุด COLMAP",
                    current=counter, total=len(references), images=gallery,
                    metrics={"แผนที่ผ่านการตรวจ": len(rows)})
    if len(rows) < 25:
        raise RuntimeError(f"Only {len(rows)} stereo depth maps passed validation")
    median_coverage = float(np.median([row["coverage"] for row in rows]))
    median_error = float(np.median([row["sparse_error"] for row in rows]))
    audit_dir = out / "audit"
    audit_dir.mkdir(exist_ok=True)
    audited = []
    for view in all_views:
        if view.name not in holdout:
            continue
        nearby = sorted([*views, view], key=lambda item: item.name)
        index = next(i for i, item in enumerate(nearby) if item.name == view.name)
        peers = pick_peers(index, nearby)
        if len(peers) < 2:
            continue
        depth = agreement([stereo_depth(view, peer) for peer in peers])
        error = sparse_error(view, depth)
        if np.mean(depth > 0) > 0.04 and error is not None and error < 0.075:
            np.savez_compressed(audit_dir / Path(view.name).with_suffix(".npz"), depth=depth)
            audited.append(view.name)
    summary = {"count": len(rows), "medianCoverage": median_coverage,
               "medianSparseRelativeError": median_error, "maps": rows, "audit": audited}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    publish("depth", "done", "เก็บความลึกเฉพาะพิกเซลที่มีคู่กล้องหลายชุดยืนยันระยะตรงกัน",
            current=len(references), total=len(references), images=gallery,
            metrics={"แผนที่ผ่านการตรวจ": len(rows), "พื้นที่ผ่านต่อภาพ (มัธยฐาน)": f"{median_coverage:.1%}",
                     "คลาดเคลื่อนเทียบจุด COLMAP": f"{median_error:.1%}"})
    print(json.dumps({k: v for k, v in summary.items() if k != "maps"}), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        publish("depth", "error", str(error))
        raise
