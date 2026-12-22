"""Independent audit of visibility, time, source colour and parallax at restored edges."""

import json

import cv2
import numpy as np
from verify_scene import digest

FOLDER = "occlusion-observations"


def check_seeds(measured, indices, points, model):
    """Match every new point actually used for training to its recorded track."""
    if (
        indices.ndim != 1
        or points.shape != indices.shape
        or not np.issubdtype(indices.dtype, np.integer)
        or not np.issubdtype(points.dtype, np.integer)
        or (indices < 0).any()
        or (indices >= len(measured)).any()
        or (indices[1:] <= indices[:-1]).any()
        or len(np.unique(points)) != len(points)
    ):
        raise ValueError("Invalid mapping between recorded tracks and training points")
    for index, pid in zip(indices, points, strict=True):
        row = measured[index]
        point = model.points3D[int(pid)]
        if not np.array_equal(row[:3], point.xyz) or not np.array_equal(row[3:6], point.color):
            raise ValueError("A training seed differs from its recorded track")
    return len(indices)


def verify_track_rows(rows, views, read, side):
    """Reproject all retained 3D measurements to the three recorded image pixels."""
    if rows.ndim != 2 or rows.shape[1] != 16 or not np.isfinite(rows).all():
        raise ValueError("Invalid measured track table")
    if not len(rows):
        return 0.0
    times = rows[:, [6, 10, 11]]
    if (
        (np.diff(np.sort(times, axis=1), axis=1) <= 0).any()
        or not np.isin(times, list(views)).all()
        or (rows[:, 9] < 3).any()
    ):
        raise ValueError("Three different training exposures must see each measured point")
    worst = 0.0
    for t in np.unique(times):
        pose = views[t]
        photo, valid = read(pose)
        for j, start in enumerate((7, 12, 14)):
            local = rows[times[:, j] == t]
            if not len(local):
                continue
            uv, z = pose.project(local[:, :3], side)
            pixel = local[:, start : start + 2]
            limit = 1.40001 if j else 0.0001
            error = np.linalg.norm(uv - pixel, axis=1)
            if not np.isfinite(error).all() or not (z > 0).all() or error.max() > limit:
                raise ValueError("A measured point does not reproject to its observed pixel")
            worst = max(worst, float(error.max()))
            for projected in (pixel, uv):
                x, y = np.rint(projected).astype(int).T
                if (x < 0).any() or (y < 0).any() or (x >= side).any() or (y >= side).any():
                    raise ValueError("Occlusion evidence projects outside the recorded crop")
                if not valid[y, x].all():
                    raise ValueError("A masked observation entered the track set")
                diff = abs(photo[y, x, ::-1] - local[:, 3:6])
                ok = (diff.max(1) < 45) & (diff.mean(1) < 22) if j else diff.max(1) == 0
                if not ok.all():
                    raise ValueError("Track colour is not supported by recorded pixels")
    return worst


def verify_tracks(work, *, inspection=None):
    """Check all the measurements, including calibration and source-frame identity."""
    import pycolmap
    from x4.occlusion_evidence import fixed_foreground, foreground_masks
    from x4.occlusion_inputs import Crop, read_sources, sensor_grid, source_path
    from x4.stereo_seeds import capture

    init = json.loads((work / "colmap-stereo/initialization.json").read_text())
    report = init.get("observedEdges")
    if report is None:
        return None
    folder = work / FOLDER
    meta = json.loads((folder / "views.json").read_text())
    split = json.loads((work / "training/split.json").read_text())
    held = set(split["holdout_capture_indices"])
    if not held == set(meta["withheld"]) == set(report["withheld"]) == set(init["holdoutTimes"]):
        raise ValueError("Inconsistent holdout sets for mask refinement")
    sources = read_sources(work)
    images = {im.name: im for im in sources.images.values()}
    side = meta["side"]
    regions = {r["region"]: {} for r in report["regions"]}
    for row in meta["views"]:
        p = Crop(**dict(row, center=np.array(row["center"]), rotation=np.array(row["rotation"])))
        if (
            p.time in held
            or p.time in regions[p.region]
            or p.name != f"r{p.region}-{p.time:06d}"
            or p.source not in images
            or p.time != capture(p.source)
            or not np.allclose(p.center, images[p.source].projection_center(), atol=1e-6, rtol=0)
            or not np.allclose(p.rotation @ p.rotation.T, np.eye(3), atol=1e-6)
            or abs(np.linalg.det(p.rotation) - 1) > 1e-6
        ):
            raise ValueError("Unverified exposure or crop orientation")
        regions[p.region][p.time] = p

    masks = foreground_masks(folder, [p for r in regions.values() for p in r.values()], side)
    fixed = fixed_foreground(work, held)

    def read(pose, with_source=False):
        im = images[pose.source]
        cam = sources.cameras[im.camera_id]
        path = source_path(work, pose)
        raw = cv2.imread(str(path))
        if raw is None:
            raise FileNotFoundError(path)
        grid, inside = sensor_grid(pose, side, im, cam, raw.shape[:2])
        original = cv2.remap(raw, grid, None, cv2.INTER_CUBIC)
        if pose.name not in masks:
            raise ValueError("Missing a person mask for a measured point")
        safe = inside & (masks[pose.name] < 12)
        if fixed:
            carrier = fixed[pose.source.split("/")[0]]
            fixed_grid, good = sensor_grid(pose, side, im, cam, carrier.shape)
            safe &= good & (cv2.remap(carrier, fixed_grid, None, cv2.INTER_NEAREST) == 0)
        margin = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        safe = cv2.erode(safe.astype("u1"), margin) > 0
        if with_source:
            return original, safe, grid, raw.shape[:2]
        return original, safe

    errors = []
    tracks = []
    with np.load(folder / "tracks.npz") as archive:
        if set(archive.files) != {f"region{i}" for i in regions}:
            raise ValueError("Unexpected number of measured regions")
        for i, group in regions.items():
            rows = archive[f"region{i}"]
            errors.append(verify_track_rows(rows, group, read, side))
            tracks.append(rows)
    data = np.concatenate(tracks)
    count = len(data)
    model = pycolmap.Reconstruction(work / "colmap-stereo/sparse")
    with np.load(folder / "applied.npz") as applied:
        indices, pids = applied["rows"], applied["points"]
        added = check_seeds(data, indices, pids, model)
    initial_count = init["sparse"] + init["added"] + (init.get("sky") or {}).get("seeds", 0)
    if added != report["added"] or initial_count + added != model.num_points3D():
        raise ValueError("Unaccounted training points")
    if count != report["tracks"] or len(meta["views"]) != report["observations"]:
        raise ValueError("Measured point counts differ from the training inputs")
    proof = dict(
        tracks=count,
        verifiedSeeds=added,
        regions=len(regions),
        checkedObservations=3 * count,
        maxReprojectionErrorPx=max(errors, default=0.0),
        originalPixelColors=True,
        withheld=sorted(held),
        evidenceSHA256=digest(folder / "tracks.npz"),
    )
    if added and inspection is not None:
        from edge_inspection import write_inspection

        groups = np.repeat(list(regions), [len(t) for t in tracks])
        sampling = json.loads((work / "sampling.json").read_text())
        write_inspection(
            inspection, proof, sampling, regions, groups[indices], data[indices], pids, side, read
        )
    return proof
