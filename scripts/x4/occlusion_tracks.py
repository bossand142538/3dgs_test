"""Measure static scene points at the borders of person masks.

A candidate starts at a real image pixel. Track its patch to independent
exposures, triangulate and reject points with bad cycle, disparity, colour or
reprojection agreement. Never transfer attributes between objects.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np
from x4.occlusion_inputs import Crop


@dataclass
class Photo:
    pose: Crop
    image: np.ndarray
    gray: np.ndarray
    clear: np.ndarray
    candidate: np.ndarray

    @property
    def side(self):
        return self.gray.shape[0]


def correspondence_views(ref, views, limit=8):
    """Require useful transverse baselines, balanced over both sides if possible."""
    best = {}
    for v in views:
        if ref.region != v.region or v.time == ref.time:
            continue
        angle = np.degrees(np.arccos(np.clip(ref.rotation[2] @ v.rotation[2], -1, 1)))
        stretch = abs(np.log(v.distance / ref.distance))
        if not (2.1 < angle < 19.0 and stretch < 0.57):
            continue
        direction = np.sign((v.center - ref.center) @ ref.rotation[0])
        score = abs(np.log(angle / 7.0)) + 1.3 * stretch
        if v.time not in best or best[v.time][0] > score:
            best[v.time] = (score, direction, v)
    sides = {1: 0, -1: 0, 0: 0}
    queue = []
    for time in sorted(best, key=lambda t: (best[t][0], t)):
        quality, direction, v = best[time]
        queue.append((quality + 0.19 * sides[direction], v))
        sides[direction] += 1
    return [v for _, v in sorted(queue, key=lambda item: item[0])[:limit]]


def pixel_rays(ref, uv, side):
    camera = np.column_stack([(uv - 0.5 * (side - 1)) / ref.focal, np.ones(len(uv))])
    return camera @ ref.rotation


def triangulate(ref, points, peers, matches, usable, side, height):
    """Robust one-dimensional fit on each measured reference ray."""
    if len(peers) < 2 or len(set([ref.time] + [cam.time for cam in peers])) != len(peers) + 1:
        raise ValueError("At least three independent physical exposures are required")
    rays = pixel_rays(ref, points, side)
    # For peer pixel q (normalised), write a collinear ray as
    # q*(Rz + tz/d) = Rxy + txy/d for reference optical depth d.
    rotations = np.stack([p.rotation for p in peers])
    b = rays[None, :, :] @ rotations.transpose(0, 2, 1)
    t = np.stack([p.rotation @ (ref.center - p.center) for p in peers])[:, None]
    f = np.array([p.focal for p in peers])[:, None, None]
    q = (matches - (side - 1) * 0.5) / f
    vector = (t[:, :, :2] - q * t[:, :, 2:]) * f
    offsets = (q * b[:, :, 2:] - b[:, :, :2]) * f
    dot = np.sum(vector * offsets, axis=2)
    scale = np.sum(vector**2, axis=2)
    guess = dot / np.maximum(scale, 1e-7)
    minimum = max(0.37 * ref.distance, ref.distance - 0.72 * height)
    maximum = ref.distance + 1.15 * height
    ok = usable & (guess > 1 / maximum) & (guess < 1 / minimum)
    ok &= np.sqrt(scale) * guess > 8.0
    residual = np.linalg.norm(offsets - vector * guess[..., None], axis=2)
    ok &= residual < 1.7 * (b[:, :, 2] + t[:, :, 2] * guess)
    # A median between two inconsistent modes can lie in empty space.
    # Start with a measured hypothesis, then refine in the dominant mode.
    votes = []
    for inv in guess:
        disparity = np.abs(guess - inv) * np.sqrt(scale)
        votes.append(np.sum(ok * (disparity < 2.0) / (1 + disparity**2 * 0.30), axis=0))
    best = np.argmax(np.where(ok, np.stack(votes), -1), axis=0)
    inv = guess[best, np.arange(len(points))]
    for limit in (2.0, 1.55, 1.32):
        z = b[:, :, 2] + t[:, :, 2] * inv
        error = np.linalg.norm(offsets - vector * inv[None, :, None], axis=2) / np.maximum(z, 1e-6)
        found = ok & (error < limit)
        weight = found / (1 + error**2)
        inv = np.sum(weight * dot, 0) / np.maximum(1e-8, np.sum(weight * scale, 0))
    xyz = ref.center + rays / np.maximum(inv, 1e-6)[:, None]
    # Recheck the final position as well as the tracked pixel in each image.
    present = []
    for i, peer in enumerate(peers):
        uv, depth = peer.project(xyz, side)
        delta = np.linalg.norm(uv - matches[i], axis=1)
        present.append(found[i] & (depth > 0) & (delta < 1.4))
    votes = np.stack(present)
    keep = (votes.sum(0) >= 2) & (inv >= 1 / maximum) & (inv <= 1 / minimum)
    return xyz, keep, votes


def flow(ref, peer, xy, rays):
    """Motion-compensated forward/backward patch tracks, with two mask checks."""
    side = ref.side
    initial, _ = peer.pose.project(ref.pose.center + rays * ref.pose.distance, side)
    args = dict(
        winSize=(13, 13),
        maxLevel=3,
        flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 18, 0.03),
    )
    uv, status, error = cv2.calcOpticalFlowPyrLK(
        ref.gray, peer.gray, xy, initial.astype("f4"), **args
    )
    x, y = np.rint(uv).astype(int).T
    inside = (x >= 7) & (x < side - 7) & (y >= 7) & (y < side - 7)
    usable = inside & (status[:, 0] > 0) & (error[:, 0] < 14)
    usable[usable] = peer.clear[y[usable], x[usable]]
    idx = np.flatnonzero(usable)
    if len(idx):
        back, st, _ = cv2.calcOpticalFlowPyrLK(peer.gray, ref.gray, uv[idx], xy[idx].copy(), **args)
        ok = (st[:, 0] > 0) & (np.linalg.norm(back - xy[idx], axis=1) < 1.15)
        u, v = xy[idx].astype(int).T
        diff = np.abs(ref.image[v, u].astype(int) - peer.image[y[idx], x[idx]].astype(int))
        usable[idx] = ok & (diff.mean(axis=1) < 22) & (diff.max(axis=1) < 45)
    return uv, usable


def tracks_one(ref, peers, height, step=3):
    """Measure colour at the source pixel, withholding all masked flanks."""
    if len(peers) < 2:
        return
    mask = ref.candidate & ref.clear
    y, x = np.nonzero(mask[::step, ::step])
    if len(x) < 10:
        return
    xy = np.column_stack([x * step, y * step]).astype("f4")
    rays = pixel_rays(ref.pose, xy, ref.side)
    samples = [flow(ref, p, xy, rays) for p in peers]
    uv, ok = map(np.stack, zip(*samples, strict=True))
    pick = np.flatnonzero(ok.sum(0) >= 2)
    if not len(pick):
        return
    xyz, keep, votes = triangulate(
        ref.pose, xy[pick], [p.pose for p in peers], uv[:, pick], ok[:, pick], ref.side, height
    )
    if not keep.any():
        return
    x, y = xy[pick].astype(int).T
    rgb = ref.image[y, x, ::-1]
    # Prefer a pair of distinct, well-supported witnesses. Verify projected
    # masks and colours again after the subpixel triangulation.
    for i, p in enumerate(peers):
        projected, _ = p.pose.project(xyz, ref.side)
        u, v = np.rint(projected).astype(int).clip(0, ref.side - 1).T
        delta = np.abs(p.image[v, u, ::-1].astype(int) - rgb.astype(int))
        votes[i] &= p.clear[v, u] & (delta.mean(axis=1) < 22) & (delta.max(axis=1) < 45)
    count = votes.sum(0)
    keep &= count >= 2
    if not keep.any():
        return
    indices = np.flatnonzero(keep)
    witnesses = np.argsort(~votes[:, keep], axis=0, kind="stable")[:2].T
    times = np.array([p.pose.time for p in peers])[witnesses]
    matches = uv[witnesses, pick[indices, None]]
    # Keep source and witness identities for independent validation.
    return np.column_stack(
        [
            xyz[keep],
            rgb[keep],
            np.full(len(indices), ref.pose.time),
            xy[pick[keep]],
            count[keep] + 1,
            times,
            matches.reshape(-1, 4),
        ]
    )


def measure(photos, height, step=3):
    poses = [v.pose for v in photos]
    by_name = {p.pose.name: p for p in photos}

    def one(ref):
        peers = [by_name[v.name] for v in correspondence_views(ref.pose, poses)]
        return tracks_one(ref, peers, height, step)

    cv2.setNumThreads(1)
    with ThreadPoolExecutor(4) as pool:
        rows = [s for s in pool.map(one, photos) if s is not None]
    return np.concatenate(rows) if rows else np.empty((0, 16))


def visible_photo(pose, image, valid, person, outline, *, erosion=5):
    """Exclude uncertain person boundaries before any tracking or colour reads."""
    if image.shape[:2] != valid.shape or person.shape != valid.shape:
        raise ValueError("Mismatched source, crop or person mask")
    side = valid.shape[0]
    polygon, z = pose.project(outline, side)
    if z.min() <= 0:
        return
    support = np.zeros(valid.shape, "u1")
    cv2.fillConvexPoly(support, cv2.convexHull(np.rint(polygon).astype("i4")), 1)
    area = (support > 0) & (valid > 0)
    # Never use the absence of a detection as evidence for a clear ray.
    if area.sum() < 64 or (person[area] > 128).mean() < 0.060:
        return
    clear = np.uint8((person < 12) & (valid > 0))
    clear = cv2.erode(clear, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erosion + 1,) * 2))
    clear[:7] = clear[-7:] = 0
    clear[:, :7] = clear[:, -7:] = 0
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # Give tracks some context on every side. This is only a search window,
    # never an instruction to modify a pixel or assume an unobserved surface.
    context = cv2.dilate(support, np.ones((59, 59), "u1"))
    return Photo(pose, image, gray, clear.astype(bool), context.astype(bool))


def distant_agreement(ref, photos, step=2):
    """Confirm low-parallax colour at the same bearing in other clear views.

    This can release overly broad training masks. It never assigns a depth,
    or proposes a point. Far-field triangulation has its own stricter tests.
    """
    side = ref.side
    confirmed = np.zeros(ref.gray.shape, "u1")
    y, x = np.nonzero((ref.candidate & ref.clear)[::step, ::step])
    if not len(y):
        return confirmed
    x, y = x * step, y * step
    xy = np.column_stack([x, y])
    rays = pixel_rays(ref.pose, xy, side)
    rgb = ref.image[y, x].astype(int)
    gray = cv2.blur(ref.gray, (7, 7))[y, x].astype(int)
    support = np.zeros(len(xy), int)
    spread = np.zeros(len(xy))
    unique = set()
    angles = [(p.pose.rotation[2] @ ref.pose.rotation[2], p) for p in photos]
    for cos, p in sorted(angles, key=lambda item: -item[0])[:22]:
        if p.pose.time in unique or p.pose.time == ref.pose.time or cos < 0.68:
            continue
        unique.add(p.pose.time)
        lateral = np.linalg.norm((p.pose.center - ref.pose.center) @ ref.pose.rotation[:2].T)
        if lateral < ref.pose.distance * 0.035:
            continue
        direction = rays @ p.pose.rotation.T
        uv = p.pose.focal * direction[:, :2] / np.maximum(direction[:, 2:], 1e-5)
        u, v = np.rint(uv + 0.5 * (side - 1)).astype(int).T
        idx = np.flatnonzero((u > 4) & (v > 4) & (u < side - 5) & (v < side - 5))
        idx = idx[p.clear[v[idx], u[idx]]]
        if not len(idx):
            continue
        diff = abs(p.image[v[idx], u[idx]] - rgb[idx])
        rough = abs(cv2.blur(p.gray, (7, 7))[v[idx], u[idx]] - gray[idx])
        match = (diff.mean(1) < 19) & (diff.max(1) < 34) & (rough < 16)
        hit = idx[match]
        support[hit] += 1
        spread[hit] = np.maximum(spread[hit], lateral)
    ok = (support >= 3) & (spread > ref.pose.distance * 0.105)
    confirmed[y[ok], x[ok]] = 1
    return confirmed


def confirmed_pixels(ref, rows, photos, step=2):
    """Return same-view evidence, never a colour sampled from another pixel."""
    near = np.zeros(ref.gray.shape, dtype="u1")
    # Every match has a measured source and two different witnesses.
    for clock, start in ((6, 7), (10, 12), (11, 14)):
        matches = rows[rows[:, clock] == ref.pose.time]
        uv = matches[:, start : start + 2]
        x, y = np.rint(uv).astype(int).T
        near[y, x] = 1
    far = distant_agreement(ref, photos, step)
    # The sampling grid represents a small pixel footprint. Keep only pixels
    # clear in the original view and well inside the fine segmentation margin.
    safe = (ref.clear & ref.candidate).astype("u1")
    patch = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (step * 2 + 1,) * 2)
    return np.maximum(cv2.dilate(near, patch) * 2, cv2.dilate(far, patch)) * safe


def compact_tracks(rows, frame, volume):
    """Retain an observed point per small surface cell. No fitted infill."""
    from scipy.spatial import cKDTree

    if not len(rows):
        return rows
    local = frame.local(rows[:, :3])
    use = (volume.distance(local[:, :2]) < 1.92) & (local[:, 2] > -0.035)
    use &= local[:, 2] < volume.top + 0.065
    if use.sum() < 16:
        return rows[:0]
    samples = rows[use]
    xyz = local[use]
    d, nearest = cKDTree(xyz).query(xyz, k=10)
    repeated = (samples[nearest, 6] != samples[:, 6:7]) & (d < 0.018)
    keep = (d[:, 3] < 0.021) & ((repeated.sum(1) >= 2) | (samples[:, 9] >= 5))
    idx = np.flatnonzero(keep)
    rank = -samples[idx, 9] + 20 * d[idx, 3]
    order = idx[np.argsort(rank, kind="stable")]
    _, chosen = np.unique(np.floor(xyz[order] / 0.005), axis=0, return_index=True)
    return samples[order[np.sort(chosen)[:20000]]]
