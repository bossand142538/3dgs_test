"""Recover missed detections of stationary, distant people by ray intersection."""

import json
from dataclasses import dataclass

import cv2
import numpy as np
from video_sampling import holdout_positions
from x4.stereo_seeds import capture


@dataclass
class Track:
    center: np.ndarray
    size: np.ndarray
    inliers: np.ndarray
    error: float


def intersect(eyes, directions, sizes, times):
    """Robustly triangulate angular boxes. Each time can vote only once."""
    # Test multiple baselines. A moving object or a single accidental overlap
    # should not create missing texture in a neighboring camera.
    if len(np.unique(times)) < 5:
        return []
    if len(times) > 400:
        first, second = np.random.default_rng(44).integers(0, len(times), (2, 80000))
    else:
        first, second = np.triu_indices(len(times), 1)
    a, b = directions[first], directions[second]
    delta = eyes[second] - eyes[first]

    def dot(left, right):
        return np.einsum("...i,...i->...", left, right)

    cos = dot(a, b)
    x = (dot(a, delta) - cos * dot(b, delta)) / np.maximum(1e-8, 1 - cos * cos)
    y = x * cos - dot(b, delta)
    difference = np.linalg.norm(delta + y[:, None] * b - x[:, None] * a, axis=1)
    footprint = x * sizes[first, 0]
    peer = y * sizes[second, 0]
    keep = (cos < 0.997) & (cos > -0.6) & (x > 0) & (y > 0) & (times[first] != times[second])
    keep &= (difference < 0.40 * footprint) & (footprint > peer * 0.52) & (peer > footprint * 0.52)
    hypotheses = eyes[first] + x[:, None] * a + 0.5 * (delta + y[:, None] * b - x[:, None] * a)
    hypotheses = hypotheses[keep]
    anchors = first[keep]
    if len(anchors) > 3000:
        ids = np.random.default_rng(43).choice(len(anchors), 3000, replace=False)
        hypotheses, anchors = hypotheses[ids], anchors[ids]
    candidates = []
    for point, i in zip(hypotheses, anchors, strict=True):
        relative = point - eyes
        distance = dot(relative, directions)
        physical = sizes * distance[:, None]
        residual = np.linalg.norm(relative - distance[:, None] * directions, axis=1)
        error = residual / np.maximum(1e-9, physical[:, 0])
        similar = (physical[:, 0] > 0.46 * physical[i, 0]) & (
            physical[:, 0] < 2.15 * physical[i, 0]
        )
        ids = np.flatnonzero((distance > 0) & similar & (error < 0.49))
        if len(ids) < 5:
            continue
        ids = ids[np.argsort(error[ids])]
        _, single = np.unique(times[ids], return_index=True)
        ids = ids[single]
        if len(ids) >= 5:
            candidates.append((len(ids) - np.mean(error[ids]), ids))
    tracks = []
    used = set()
    for _, indices in sorted(candidates, key=lambda row: -row[0]):
        ids = np.array([i for i in indices if i not in used], int)
        if len(ids) < 5:
            continue
        ray = directions[ids]
        spread = np.sqrt(np.mean(np.sum((ray - ray.mean(axis=0)) ** 2, axis=1)))
        if spread < 0.045:
            continue
        matrices = np.eye(3) - ray[:, :, None] * ray[:, None, :]
        target = np.einsum("nij,nj->i", matrices, eyes[ids])
        point = np.linalg.lstsq(matrices.sum(axis=0), target, rcond=None)[0]
        relative = point - eyes[ids]
        depths = dot(relative, ray)
        size = np.median(sizes[ids] * depths[:, None], axis=0)
        errors = np.linalg.norm(relative - depths[:, None] * ray, axis=1) / max(1e-9, size[0])
        if np.any(depths <= 0) or np.median(errors) > 0.30 or np.mean(errors < 0.48) < 0.8:
            continue
        tracks.append(Track(point, size, ids, float(np.median(errors))))
        used.update(ids)
    return tracks


def observations(raw, records, allowed):
    """Compute center rays and angular widths using actual lens intrinsics."""
    points = []
    for im in sorted(raw.images.values(), key=lambda im: im.name):
        if capture(im.name) not in allowed or im.name not in records:
            continue
        row = records[im.name]
        camera = raw.cameras[im.camera_id]
        factors = np.array([camera.width, camera.height]) / row["size"]
        for x, y, w, h, confidence in row["confirmed"]:
            if confidence < 0.28:
                continue
            xy = (
                np.array(
                    [
                        [x + 0.5 * w, y + 0.5 * h],
                        [x, y + 0.5 * h],
                        [x + w, y + 0.5 * h],
                        [x + 0.5 * w, y],
                        [x + 0.5 * w, y + h],
                    ]
                )
                * factors
            )
            if np.any(xy[0] < 0) or np.any(xy[0] > [camera.width, camera.height]):
                continue
            rays = camera.cam_ray_from_img(xy)
            if not np.isfinite(rays).all() or rays[0, 2] < 0.12:
                continue
            size = np.linalg.norm(rays[[1, 3]] - rays[[2, 4]], axis=1)
            if 0.005 < size[0] < 0.115 and 0.008 < size[1] < 0.23:
                direction = im.cam_from_world().rotation.matrix().T @ rays[0]
                points.append((im.projection_center(), direction, size, capture(im.name)))
    return points


def solve(raw, records, names):
    times = sorted({capture(n) for n in names})
    held = {times[i] for i in holdout_positions(len(times))}
    points = observations(raw, records, set(times) - held)
    if not points:
        return [], [], held
    eyes, directions, sizes, observed = [np.asarray(a) for a in zip(*points, strict=True)]
    tracks = intersect(eyes, directions, sizes, observed)
    return tracks, observed, held


def project(im, camera, track):
    """Reproject a small angular box; reject close-ups and clipped sightlines."""
    xyz = im.cam_from_world() * track.center
    if xyz[2] <= 0:
        return None
    uv = camera.img_from_cam(xyz)
    if uv is None or not np.isfinite(uv).all():
        return None
    width, height = camera.width, camera.height
    if not (0 <= uv[0] < width and 0 <= uv[1] < height):
        return None
    scale = camera.mean_focal_length() / xyz[2] * np.hypot(1, xyz[:2] / xyz[2])
    w, h = track.size * scale
    if min(w, h) < 3 or w > 0.125 * width or h > 0.26 * height or w * h > 0.014 * width * height:
        return None
    return uv, np.array([w, h]), float(xyz[2])


def bounds(uv, extent, width, height):
    left, top = np.maximum(0, np.floor(uv - extent)).astype(int)
    right, bottom = np.minimum([width, height], np.ceil(uv + extent)).astype(int)
    return np.s_[top:bottom, left:right]


def projected_tracks(image):
    """Index all feature projections once per camera, preserving track order."""
    points = image.get_observation_points2D()
    xy = np.asarray([p.xy for p in points]).reshape(-1, 2)
    return xy, points, image.cam_from_world().matrix()[2]


def occluded(projected, scene, uv, wh, depth):
    """Do not extend a distant mask onto a closer, well-observed object."""
    xy, points, r = projected
    inside = (np.abs(xy - uv) <= 0.8 * wh).all(axis=1)
    hits = near = 0
    for index in np.flatnonzero(inside):
        p = points[index]
        hits += 1
        z = r[:3] @ scene.points3D[p.point3D_id].xyz + r[3]
        near += int(z < 0.78 * depth)
        if near >= 5 and near >= 0.8 * hits:
            return True
    return hits >= 3 and near >= 0.6 * hits


def extend_tracks(work, raw, scene, records, *, write=True):
    from concurrent.futures import ThreadPoolExecutor

    images = {im.name: im for im in scene.images.values()}
    tracks, observed, held = solve(raw, records, images)
    summary = dict(
        tracks=[
            dict(
                captures=len(t.inliers),
                medianWidthError=t.error,
                center=t.center.tolist(),
                size=t.size.tolist(),
                extended=0,
            )
            for t in tracks
        ],
        extendedViews=0,
        extendedPixels=0,
    )
    if not tracks:
        return summary
    cv2.setNumThreads(1)
    examples = [set(observed[t.inliers]) for t in tracks]
    proposals = {}
    references = [{} for _ in tracks]

    def inspect(im):
        camera = scene.cameras[im.camera_id]
        results = []
        photo = None
        for index, track in enumerate(tracks):
            box = project(im, camera, track)
            if not box:
                continue
            uv, wh, z = box
            if photo is None:
                photo = cv2.imread(str(work / "colmap/images" / im.name))
                if photo is None:
                    raise FileNotFoundError(im.name)
            pixels = photo[bounds(uv, wh * 0.39, camera.width, camera.height)]
            signature = np.percentile(pixels.reshape(-1, 3), [15, 50, 85], axis=0)
            results.append((index, signature, uv, wh, z))
        return im.name, results

    # Inlier appearance and projection tests operate strictly on training times.
    with ThreadPoolExecutor(4) as pool:
        visible = (im for name, im in images.items() if capture(name) not in held)
        for name, items in pool.map(inspect, visible):
            if items:
                proposals[name] = items
            for index, signature, *_ in items:
                if capture(name) in examples[index]:
                    references[index].setdefault(capture(name), signature)
    references = [np.asarray(list(group.values())) for group in references]
    for name, items in proposals.items():
        path = work / "colmap/masks" / (name + ".png")
        mask = cv2.imread(str(path), 0)
        if mask is None:
            raise FileNotFoundError(path)
        original = cv2.countNonZero(mask)
        if not original:
            continue
        changed = []
        projected = None
        for index, signature, uv, wh, z in items:
            if len(references[index]) < 3:
                continue
            distances = np.mean(abs(references[index] - signature), axis=(1, 2))
            if np.partition(distances, 2)[2] > 34:
                continue
            area = bounds(uv, 0.71 * wh + 2.5, mask.shape[1], mask.shape[0])
            if not cv2.countNonZero(mask[area]):
                continue
            if projected is None:
                projected = projected_tracks(images[name])
            if occluded(projected, scene, uv, wh, z):
                continue
            mask[area] = 0
            changed.append(index)
        added = original - cv2.countNonZero(mask)
        if 0 < added < min(0.05 * mask.size, 0.30 * original):
            if write and not cv2.imwrite(str(path), mask):
                raise OSError(path)
            for index in changed:
                summary["tracks"][index]["extended"] += 1
            summary["extendedViews"] += 1
            summary["extendedPixels"] += added
    return summary


def complete(work, raw, scene):
    evidence = work / "distant.json"
    if not evidence.exists():
        return
    records = json.loads(evidence.read_text())["frames"]
    report = extend_tracks(work, raw, scene, records)
    (work / "distant-tracks.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        f"Distant tracks: {len(report['tracks'])}, extended {report['extendedViews']} views",
        flush=True,
    )
