"""Measure real background observations that a coarse person mask obscured."""

import json
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from x4.human_volume import boundary_points
from x4.occlusion_inputs import extract, read_sources, sensor_grid
from x4.occlusion_tracks import compact_tracks, confirmed_pixels, measure, visible_photo
from x4.stereo_seeds import capture

CODE = Path(__file__).resolve().parents[1]


def fixed_foreground(work, held):
    """Never reopen areas with camera-fixed occluders, e.g. the rig carrier."""
    masks = {}
    if not (work / "moving").is_dir():
        return masks
    for lens in "ab":
        files = [
            p for p in sorted((work / "moving" / lens).glob("*.png")) if int(p.stem) not in held
        ]
        if not files:
            continue
        counts = None
        for path in files:
            mask = cv2.imread(str(path), 0)
            if mask is None:
                raise FileNotFoundError(path)
            current = (mask > 0).astype("i4")
            counts = current if counts is None else counts + current
        fixed = np.uint8(counts > 0.56 * len(files))
        masks[lens] = cv2.dilate(fixed, np.ones((23, 23), "u1"))
    return masks


def warp_mask(mask, source, rotation, k, size):
    """Transfer decisions along the same ray, between co-located pinhole views."""
    src = source.intrinsic(len(mask))
    src[:2, 2] -= 0.5
    transform = k @ rotation @ source.rotation.T @ np.linalg.inv(src)
    front = (source.rays(len(mask)) @ rotation[2]) > 0
    return cv2.warpPerspective(mask * front, transform, size, flags=cv2.INTER_NEAREST)


def foreground_masks(folder, views, side):
    """A human detection in *any* overlapping crop vetoes that sensor ray."""
    by_source = defaultdict(list)
    masks = {}
    for pose in views:
        name = pose.name + ".png"
        semantic = cv2.imread(str(folder / "semantic" / name), 0)
        if semantic is None or semantic.shape != (side, side):
            raise ValueError("Missing semantic mask or misaligned image")
        instance = folder / "instances" / name
        if instance.is_file():
            silhouette = cv2.imread(str(instance), 0)
            if silhouette is None or silhouette.shape != semantic.shape:
                raise ValueError("Missing instance mask or misaligned image")
            semantic = np.maximum(silhouette, semantic)
            masks[pose.name] = semantic
        # Missing instance detections cannot approve a track, but a semantic
        # detection must still block a neighbouring crop on the same sensor.
        by_source[pose.source].append((pose, semantic))
    for group in by_source.values():
        if len(group) < 2:
            continue
        for target, _ in group:
            if target.name not in masks:
                continue
            k = target.intrinsic(side)
            k[:2, 2] -= 0.5
            for other, pixels in group:
                if other.name == target.name:
                    continue
                if other.time != target.time or not np.allclose(other.center, target.center):
                    raise ValueError("Overlapping masks have inconsistent source poses")
                veto = warp_mask(pixels, other, target.rotation, k, (side, side))
                masks[target.name] = np.maximum(masks[target.name], veto)
    return masks


def measurements(work, folder, views, frame, volumes, held, side=576, step=2):
    fixed = fixed_foreground(work, held)
    foreground = foreground_masks(folder, views, side)
    scene = read_sources(work)
    sources = {im.name: im for im in scene.images.values()}
    approved = defaultdict(list)
    reports = []
    evidence = {}

    def read(pose):
        if pose.time in held or capture(pose.source) != pose.time:
            raise ValueError("Unexpected crop timestamp")
        name = pose.name + ".png"
        if pose.name not in foreground:
            return
        pixels = cv2.imread(str(folder / name))
        valid = cv2.imread(str(folder / (pose.name + "-valid.png")), 0)
        if pixels is None or valid is None:
            raise ValueError("Missing observation or independent mask")
        if fixed:
            key = pose.source.split("/")[0]
            im = sources[pose.source]
            grid, inside = sensor_grid(
                pose, side, im, scene.cameras[im.camera_id], fixed[key].shape
            )
            blocked = cv2.remap(fixed[key], grid, None, cv2.INTER_NEAREST) != 0
            valid[blocked | ~inside] = 0
        return visible_photo(
            pose, pixels, valid, foreground[pose.name], boundary_points(frame, volumes[pose.region])
        )

    for i, volume in enumerate(volumes):
        selected = [v for v in views if v.region == i]
        with ThreadPoolExecutor(3) as pool:
            photos = [p for p in pool.map(read, selected) if p is not None]
        rows = measure(photos, frame.height, step)
        samples = compact_tracks(rows, frame, volume)
        evidence[f"region{i}"] = samples
        info = dict(region=i, views=len(photos), matches=len(rows), uniqueSamples=len(samples))
        reports.append(info)
        if len(samples):
            info["minSupport"] = int(samples[:, 9].min())

        def approve(photo, rows=rows, photos=photos):
            return confirmed_pixels(photo, rows, photos, step)

        counts = np.zeros(3, int)
        with ThreadPoolExecutor(3) as pool:
            for photo, ok in zip(photos, pool.map(approve, photos), strict=True):
                if ok.any():
                    counts += np.bincount(ok.ravel(), minlength=3)
                    approved[photo.pose.time].append((photo.pose, ok))
        info.update(nearPixels=int(counts[2]), distantPixels=int(counts[1]))
        print(json.dumps(info), flush=True)
    return approved, reports, evidence


def sensor_coverage(work, scene, approved):
    """Original sensor support, independent of the person masks being refined."""
    if (work / "moving").is_dir():
        from x4.lens_projection import make_maps, recorded_side

        lenses = json.loads((work / "sfm/calibrated-rig.json").read_text())[0]["cameras"]
        sensor = recorded_side(work)
        side = next(iter(scene.cameras.values())).width
        valid = {}
        for lens, camera in zip("ab", lenses, strict=True):
            for key, maps in make_maps(camera["camera_params"], side, sensor_side=sensor).items():
                valid[lens + "_" + key] = maps[2]
        return lambda im: valid[im.name.split("/")[0]]

    from mask_video import undistort_map

    raw = read_sources(work)
    sensors = {im.name: im.camera_id for im in raw.images.values()}
    pairs = {}
    for im in scene.images.values():
        if capture(im.name) not in approved:
            continue
        key = (sensors[im.name], im.camera_id)
        if key not in pairs:
            sensor = raw.cameras[key[0]]
            uv = undistort_map(sensor, scene.cameras[key[1]])
            pairs[key] = ((uv >= 2) & (uv < [sensor.width - 3, sensor.height - 3])).all(2)
    return lambda im: pairs[sensors[im.name], im.camera_id]


def mask_evidence(im, camera, approved, rig):
    """Bring a permission mask into the matching sensor's own virtual view."""
    size = (camera.width, camera.height)
    result = np.zeros(size[::-1], "u1")
    rotation = im.cam_from_world().rotation.matrix()
    k = camera.calibration_matrix()
    k[:2, 2] -= 0.5
    for pose, support in approved.get(capture(im.name), []):
        if rig and pose.source.split("/")[0] != im.name.split("_")[0]:
            continue
        if not rig and im.name != pose.source:
            continue
        if np.linalg.norm(pose.center - im.projection_center()) > 1e-5 * pose.distance:
            raise ValueError("A training mask is associated with the wrong camera")
        if rotation[2] @ pose.rotation[2] < -0.25:
            continue
        aligned = warp_mask(support, pose, rotation, k, size)
        result = np.maximum(result, aligned)
    return result


def prepare(work, frame, volumes, held):
    """No explicit frames, boxes or object categories are supplied by the user."""
    from person_edges import ASSETS, REVISION

    folder = work / "occlusion-observations"
    views = extract(work, folder, frame, volumes, held)
    if views:
        subprocess.run(
            [sys.executable, "-u", CODE / "person_edges.py", "--observations", folder],
            check=True,
        )
    approved, reports, evidence = measurements(work, folder, views, frame, volumes, held)
    with (folder / "tracks.npz").open("xb") as stream:
        np.savez(stream, **evidence)
    rows = np.concatenate(list(evidence.values()))
    summary = dict(
        assetDigests=ASSETS,
        modelRevision=REVISION,
        observations=len(views),
        regions=reports,
        tracks=len(rows),
        references=len(approved),
        withheld=sorted(held),
    )
    return approved, rows, summary
