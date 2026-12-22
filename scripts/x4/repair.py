"""Remove confirmed occluders without adding points or changing retained attributes."""

import json

import numpy as np
from x4.human_volume import locate, votes


def classified(local, volumes, core, seen, masked, support, angle):
    """Reject points only where multiple independent views agree on a human."""
    remove = np.zeros(len(local), bool)
    height = local[:, 2]
    for v in volumes:
        distance = v.distance(local[:, :2])
        standing = v.profile[0] > 0.32
        # With seated people retain low surfaces when the silhouettes stop
        # above the floor. A strong vote on a protruding limb still qualifies.
        main = (distance < 1.25) & (height > (-0.012 if standing else 0.235))
        limb = (distance < 1.72) & (height > 0.01) & (core >= 0.34 * seen) & (support < 0.25 * seen)
        confirmed = (core >= 6) & (angle >= 10) & (masked >= 0.32 * seen)
        person = (main | limb) & confirmed & (height <= v.top)
        # A wide lower outline can be visible in fewer masks than the torso.
        if standing:
            person |= (
                (height > -0.05)
                & (height < 0.48)
                & (distance < 1.25)
                & (masked >= 0.18 * seen)
                & (core >= 5)
                & (angle >= 9)
            )
        else:
            # Below a seated torso, part of a leg can be split off by the
            # foreground object. Require parallax and independent interior
            # votes, preserving surfaces with repeated clear observations.
            person |= (
                (height > 0.016)
                & (height < 0.27)
                & (distance < 1.55)
                & (core >= 8)
                & (angle >= 10)
                & (masked >= 0.25 * seen)
                & (support < 0.38 * seen)
                & (core >= 0.52 * support)
            )
        remove |= person
    return remove


def repair(work, model):
    from refine_room import FIELDS, model_from

    depth = json.loads((work / "stereo/metrics.json").read_text())
    if depth["split"] != "train":
        raise ValueError("Expected training-only depth")
    frame, volumes, observations = locate(work, depth)
    report = dict(
        observations=len(observations),
        volumes=[v.report() for v in volumes],
        removed=0,
        interpolatedFloor=0,
        interpolatedSurfaces=0,
        interpolatedBackground=0,
        mode="remove-only",
    )
    if not volumes:
        report["reason"] = (
            "no supported stationary person volume" if frame else "insufficient floor evidence"
        )
        return model, report, np.empty(0, dtype=np.int64)
    xyz = np.asarray(model.means[0])
    rgb = np.asarray(model.features_dc[0]) * 0.2820947918 + 0.5
    local = frame.local(xyz)
    close = np.zeros(len(xyz), bool)
    for volume in volumes:
        close |= (
            (volume.distance(local[:, :2]) < 1.8)
            & (local[:, 2] > -0.02)
            & (local[:, 2] < volume.top)
        )
    if not close.any():
        report["reason"] = "no residual geometry inside detected volumes"
        return model, report, np.empty(0, dtype=np.int64)
    core, seen, masked, support, angle = votes(xyz[close], observations, frame.height, rgb[close])
    bad = classified(local[close], volumes, core, seen, masked, support, angle)
    archive = work / "occlusion-observations/tracks.npz"
    if bad.any() and archive.is_file():
        with np.load(archive) as data:
            measured = np.concatenate([data[key] for key in data.files])
        retained = observed_surface(xyz[close][bad], rgb[close][bad], frame.height, measured)
        report["protectedByTracks"] = int(retained.sum())
        bad[bad] = ~retained
    removed = np.zeros(len(xyz), bool)
    removed[close] = bad
    if removed.sum() > min(25000, 0.035 * len(xyz)):
        report["reason"] = "uncertain silhouette extent"
        return model, report, np.empty(0, dtype=np.int64)
    report["removed"] = int(removed.sum())
    if not removed.any():
        return model, report, np.empty(0, dtype=np.int64)
    return (
        model_from([np.asarray(getattr(model, field))[:, ~removed] for field in FIELDS]),
        report,
        np.flatnonzero(removed),
    )


def observed_surface(xyz, rgb, height, measured):
    """Do not delete a surface merely because it overlaps a coarse silhouette.

    Require spatially local, colour-consistent triangulations of that surface
    with more than one reference exposure. A distant or isolated match never
    releases a person point.
    """
    from scipy.spatial import cKDTree

    clear = np.zeros(len(xyz), bool)
    if not len(xyz) or len(measured) < 4 or not height > 0:
        return clear
    samples = measured[measured[:, 9] >= 3]
    if len(samples) < 4:
        return clear
    tree = cKDTree(samples[:, :3])
    for start in range(0, len(xyz), 16384):
        part = slice(start, start + 16384)
        d, ids = tree.query(xyz[part], k=min(len(samples), 18))
        delta = abs(rgb[part, None, :] - samples[ids, 3:6] / 255)
        good = (d < 0.030 * height) & (delta.mean(2) < 0.135) & (delta.max(2) < 0.24)
        times = np.where(good, samples[ids, 6], -1)
        times.sort(axis=1)
        count = (np.diff(times, axis=1) > 0).sum(1) + (times[:, 0] >= 0)
        close = (good & (d < 0.017 * height)).any(1)
        clear[part] = (count >= 2) & (good.sum(1) >= 3) & close
    return clear
