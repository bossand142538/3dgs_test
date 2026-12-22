"""Recover low-parallax structure missed by ordinary near-field stereo.

The camera rotation predicts the motion of an infinitely distant background.
After undoing it, residual image motion across a known translation constrains
inverse distance. Only use matches supported by independent training times.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from x4.stereo_seeds import capture


@dataclass
class View:
    name: str
    time: int
    k: np.ndarray
    rotation: np.ndarray
    eye: np.ndarray

    @classmethod
    def create(cls, camera, size, grid):
        k = camera.K * np.array([[grid[0] / size[0]], [grid[1] / size[1]], [1]])
        k[:2, 2] -= 0.5
        r = camera.viewmat[:3, :3].astype(float)
        eye = -r.T @ camera.viewmat[:3, 3]
        return cls(camera.image_name, capture(camera.image_name), k, r, eye)

    def rays(self, xy):
        return (xy - self.k[:2, 2]) / self.k.diagonal()[:2]


def distant_peers(view, views, times, eyes, axes, extent, count=8):
    """Choose peers with lateral parallax and an overlapping field of view."""
    delta = (eyes - view.eye) @ view.rotation.T
    distance = np.linalg.norm(delta, axis=1)
    transverse = np.linalg.norm(delta[:, :2], axis=1)
    cos = axes @ view.rotation[2]
    use = (times != view.time) & (cos > 0.58) & (transverse > 0.13 * extent)
    use &= transverse >= 0.45 * distance
    best = np.flatnonzero(use)
    if not len(best):
        return []
    error = abs(np.log(transverse[best] / (0.35 * extent))) + 4 * (1 - cos[best])
    order = best[np.argsort(error, kind="stable")]
    chosen = []
    for idx in order:
        if all(
            abs(times[idx] - times[j]) >= 2 and np.linalg.norm(eyes[idx] - eyes[j]) > 0.055 * extent
            for j in chosen
        ):
            chosen.append(idx)
            if len(chosen) == count:
                break
    return [views[idx] for idx in chosen]


def motion_vectors(uv, delta, k):
    """Epipolar displacements per inverse Z after pure-rotation compensation."""
    return (uv - k[:2, 2]) * delta[2] - k.diagonal()[:2] * delta[:2]


def robust_depth(points, vectors, offsets, good, extent):
    """Triangulate with subpixel reprojection and reject accidental flow matches."""
    baseline = np.linalg.norm(vectors, axis=-1)
    weight = np.maximum(baseline, 1e-6)
    along = np.sum(vectors * offsets, axis=-1) / weight
    residual = np.linalg.norm(offsets - vectors * (along / weight)[..., None], axis=-1)
    inv = along / weight
    ok = good & (residual < 1.25) & (inv * extent < 0.28) & (along > -1.4)
    ok &= baseline > 14 * extent
    # Fit a single inverse depth, not the mean of ill-conditioned depths.
    order = np.argsort(np.where(ok, inv, np.inf), axis=0)
    index = order[(ok.sum(0) - 1).clip(min=0) // 2, np.arange(len(points))]
    depth = inv[index, np.arange(len(points))]
    for limit in (2.2, 1.55):
        error = np.linalg.norm(offsets - vectors * depth[None, :, None], axis=-1)
        agree = ok & (error < limit)
        n = np.sum(agree * weight**2, axis=0)
        depth = np.sum(agree * along * weight, axis=0) / np.maximum(n, 1e-9)
    support = agree.sum(0)
    keep = (support >= 3) & (depth * extent < 0.21) & (depth * extent > -0.018)
    return keep, depth, support


def track(view, peers, image, extent):
    gray, valid = image(view.name)
    corners = cv2.goodFeaturesToTrack(gray, 1600, 0.0035, 3.5, mask=valid, blockSize=5)
    if corners is None or len(corners) < 12:
        return None
    coords = corners[:, 0]
    h, w = gray.shape
    vectors, offsets, good = [], [], []
    for peer in peers:
        photo, mask = image(peer.name)
        matrix = view.k @ view.rotation @ peer.rotation.T @ np.linalg.inv(peer.k)
        warped = cv2.warpPerspective(photo, matrix, (w, h), flags=cv2.INTER_LINEAR)
        projected = cv2.warpPerspective(mask, matrix, (w, h), flags=cv2.INTER_NEAREST)
        # Low-parallax tracking only. Larger motions are covered by regular stereo.
        guess, status, err = cv2.calcOpticalFlowPyrLK(
            gray,
            warped,
            corners,
            None,
            winSize=(11, 11),
            maxLevel=1,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 14, 0.025),
        )
        xy = guess[:, 0]
        inside = (status[:, 0] > 0) & (err[:, 0] < 14)
        u, v = np.rint(xy).astype(int).T
        inside &= projected[v.clip(0, h - 1), u.clip(0, w - 1)] > 0
        inside &= (u > 5) & (u < w - 6) & (v > 5) & (v < h - 6)
        delta = view.rotation @ (peer.eye - view.eye)
        vectors.append(motion_vectors(xy, delta, view.k))
        offsets.append(xy - coords)
        good.append(inside)
    keep, inv, support = robust_depth(
        coords, np.stack(vectors), np.stack(offsets), np.stack(good), extent
    )
    if keep.sum() < 8:
        return None
    return np.column_stack([coords[keep], inv[keep], support[keep]])


def find_tracks(data, cameras, withheld, size, edge=576, *, invalid=()):
    grid = tuple(round(dim * edge / max(size)) for dim in size)
    held = {capture(name) for name in withheld}
    train = [
        View.create(c, size, grid)
        for c in cameras
        if capture(c.image_name) not in held and c.image_name not in invalid
    ]
    if len({cam.time for cam in train}) < 6:
        return [], None
    eyes = np.stack([cam.eye for cam in train])
    times = np.array([cam.time for cam in train])
    axes = np.stack([cam.rotation[2] for cam in train])
    origin = np.median(eyes, axis=0)
    extent = np.linalg.norm(eyes - origin, axis=1).max()
    if extent <= 0:
        return [], None
    cv2.setNumThreads(1)

    @lru_cache(maxsize=224)
    def image(name):
        gray = cv2.imread(str(data / "images" / name), cv2.IMREAD_REDUCED_GRAYSCALE_2)
        mask = cv2.imread(str(data / "masks" / (name + ".png")), cv2.IMREAD_GRAYSCALE)
        if gray is None or mask is None:
            raise FileNotFoundError(name)
        valid = cv2.resize(mask, grid, interpolation=cv2.INTER_AREA) == 255
        safe = cv2.erode(np.uint8(valid), np.ones((15, 15), np.uint8))
        return cv2.resize(gray, grid, interpolation=cv2.INTER_AREA), safe

    def one(ref):
        peers = distant_peers(ref, train, times, eyes, axes, extent)
        if len(peers) < 3:
            return None
        values = track(ref, peers, image, extent)
        return (ref, values) if values is not None else None

    with ThreadPoolExecutor(4) as pool:
        hits = [hit for hit in pool.map(one, train) if hit is not None]
    image.cache_clear()
    return hits, (origin, extent, grid)


def supported_bearings(hits, origin, extent):
    """Require independent nearby matches across multiple registered captures."""
    from scipy.spatial import cKDTree

    tracks = []
    for i, (view, values) in enumerate(hits):
        xy = view.rays(values[:, :2])
        rays = np.c_[xy, np.ones(len(xy))] @ view.rotation
        bearing = rays + (view.eye - origin) * values[:, 2:3]
        length = np.linalg.norm(bearing, axis=1, keepdims=True)
        tracks.append(
            np.c_[
                bearing / length,
                values[:, 2:3] * extent / length,
                values[:, 3],
                np.full(len(xy), view.time),
                np.full(len(xy), i),
            ]
        )
    if not tracks:
        return np.empty((0, 7))
    samples = np.concatenate(tracks)
    tree = cKDTree(samples[:, :3])
    distance, nearby = tree.query(samples[:, :3], k=min(len(samples), 48))
    if distance.ndim < 2:
        return samples[:0]
    times = np.where(distance <= 0.028, samples[nearby, 5], -1)
    times.sort(axis=1)
    counts = (times[:, 0] >= 0).astype(int) + (np.diff(times, axis=1) > 0).sum(1)
    return samples[counts >= 4]


def face_rays(face, coords):
    """Continuous angular grid; the seam belongs to just one face."""
    other = np.delete(np.eye(3), face // 2, axis=0)
    rays = coords @ other + np.eye(3)[face // 2] * (1 - 2 * (face % 2))
    return rays / np.linalg.norm(rays, axis=-1, keepdims=True)


def field_cells(samples, hits, origin, extent, side=64, donors=12):
    """Locally fit a radial distance and gather independent colour observations."""
    from scipy.spatial import cKDTree

    tree = cKDTree(samples[:, :3])
    x, y = np.meshgrid(*(2 * [(np.arange(side) + 0.5) * 2 / side - 1]))
    uv = np.column_stack([x.ravel(), y.ravel()])
    cells = []
    for face in range(6):
        rays = face_rays(face, uv)
        near, _ = tree.query(rays)
        idx = np.flatnonzero(near < 0.32)
        if not len(idx):
            continue
        distance, nearby = tree.query(rays[idx], k=min(len(samples), 224))
        for i, row in enumerate(idx):
            ordered = nearby[i, distance[i] < near[row] + 0.075]
            if len(ordered) < 8:
                continue
            unique = set()
            sources = []
            for j in ordered:
                key = int(samples[j, 6])
                t = hits[key][0].time
                if t not in unique:
                    unique.add(t)
                    sources.append(key)
                    if len(sources) == donors:
                        break
            if len(sources) < 4:
                continue
            eyes = np.stack([hits[key][0].eye for key in sources])
            delta = eyes - eyes.mean(axis=0)
            lateral = delta - np.outer(delta @ rays[row], rays[row])
            if np.linalg.norm(lateral, axis=1).max() < 0.12 * extent:
                continue
            # At infinity we can estimate direction, not absolute metric distance.
            # Use a finite, trainable shell within both renderer and SPZ limits.
            inverse = np.median(samples[ordered[:20], 3])
            radius = min(1100, 1700 - np.max(abs(origin)), extent / max(1 / 180, inverse))
            if radius < 6 * extent:
                continue
            cells.append((face, uv[row], radius, near[row], sources))
    return cells


def grid_samples(cells, spacing, side):
    """Ray positions, tangents and footprint in original COLMAP units."""
    sub = max(2, round(2 / (side * spacing)))
    x, y = np.meshgrid(*(2 * [((np.arange(sub) + 0.5) / sub - 0.5) * 2 / side]))
    offsets = np.column_stack([x.ravel(), y.ravel()])
    coords = np.stack([c[1] for c in cells])[:, None] + offsets
    directions = np.empty((*coords.shape[:2], 3))
    faces = np.array([c[0] for c in cells])
    for face in np.unique(faces):
        directions[faces == face] = face_rays(face, coords[faces == face])
    footprint = (2 / side / sub) / (1 + np.sum(coords**2, axis=-1)) ** 0.75
    return directions, footprint


def continuous_distance(cells, rays):
    """Smooth inverse range in angular space across tile and cubemap boundaries."""
    from scipy.spatial import cKDTree

    centers = np.stack([face_rays(c[0], c[1]) for c in cells])
    if len(cells) == 1:
        return np.full(rays.shape[:2], cells[0][2])
    tree = cKDTree(centers)
    distance = np.empty(rays.shape[:2])
    inverse = 1 / np.array([c[2] for c in cells])
    for start in range(0, len(cells), 160):
        part = rays[start : start + 160]
        d, ix = tree.query(part, k=min(16, len(cells)))
        weight = np.exp(-0.5 * (d / 0.028) ** 2)
        distance[start : start + len(part)] = weight.sum(2) / (weight * inverse[ix]).sum(2)
    return distance


def observe_field(data, hits, cells, xyz, grid, donors):
    """Gather RGB evidence, excluding people and invalid borders in every view."""
    assignments = [[] for _ in hits]
    for i, cell in enumerate(cells):
        for slot, key in enumerate(cell[-1]):
            assignments[key].append((i, slot))
    colors = np.full((*xyz.shape[:2], donors, 3), 256, dtype=np.uint16)

    def project(key):
        if not assignments[key]:
            return
        view = hits[key][0]
        photo = cv2.imread(str(data / "images" / view.name))
        valid = cv2.imread(str(data / "masks" / (view.name + ".png")), 0)
        if photo is None or valid is None or valid.shape != photo.shape[:2]:
            raise ValueError(f"Missing training image or mask for {view.name}")
        valid = cv2.erode(valid, np.ones((7, 7), np.uint8))
        entries, slots = np.asarray(assignments[key]).T
        rays = (xyz[entries] - view.eye) @ view.rotation.T
        p = rays @ view.k.T
        uv = p[..., :2] / np.maximum(p[..., 2:], 1e-6)
        uv = ((uv + 0.5) * (np.array(photo.shape[1::-1]) / grid) - 0.5).astype(np.float32)
        observed = cv2.remap(photo, uv, None, cv2.INTER_LINEAR)
        good = (cv2.remap(valid, uv, None, cv2.INTER_LINEAR) == 255) & (rays[..., 2] > 0)
        colors[entries, :, slots] = np.where(
            good[..., None], observed[..., ::-1].astype(np.uint16), 256
        )

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(project, range(len(hits))))
    return colors


def color_consensus(colors, nearest):
    """Choose a measured colour close to the median. Leave unobserved rays empty."""
    valid = colors[..., 0] < 256
    n = valid.sum(axis=2)
    ordered = np.sort(colors, axis=2)
    mid = np.take_along_axis(ordered, (n // 2)[..., None, None], axis=2)[:, :, 0]
    diff = np.max(np.abs(colors.astype(np.int16) - mid[:, :, None].astype(np.int16)), axis=-1)
    support = valid & (diff < np.where(nearest[:, None, None] < 0.065, 35, 21))
    count = support.sum(axis=2)
    ok = (count >= 4) & (count >= 0.48 * n)
    # Reject smooth interior walls beyond the measured angular cluster.
    # Expand into the open sky only when several exposures see the same light.
    sky = (mid[..., 2] > 145) & (mid[..., 1] > 120) & (mid[..., 2] + 5 >= mid[..., 0])
    ok &= (nearest[:, None] < 0.11) | (sky & (count >= 5))
    ok &= ok.mean(axis=1)[:, None] >= 0.25
    # Preserve a real RGB triplet from a supporting view. An independent
    # channel-wise median could combine three different observations.
    nearest_photo = np.where(support, diff, 512).argmin(axis=2)
    actual = np.take_along_axis(colors, nearest_photo[..., None, None], axis=2)[:, :, 0]
    return actual, ok, count


def distant_samples(data, hits, params, budget=180000):
    """Return learnable surface seeds, never a texture applied after rendering."""
    stats = dict(views=len(hits), tracks=sum(len(m) for _, m in hits), added=0)
    if len(hits) < 4:
        return None, stats
    origin, extent, grid = params
    support = supported_bearings(hits, origin, extent)
    stats["clustered"] = len(support)
    if len(support) < 36:
        return None, stats
    side, donors = 64, 12
    cells = field_cells(support, hits, origin, extent, side, donors)
    stats["cells"] = len(cells)
    if len(cells) < 4:
        return None, stats
    pitch = max(0.0019, 2 / side * np.sqrt(len(cells) / (budget * 1.60)))
    rays, width = grid_samples(cells, pitch, side)
    radius = continuous_distance(cells, rays)
    xyz = origin + rays * radius[..., None]
    colors = observe_field(data, hits, cells, xyz, grid, donors)
    median, ok, count = color_consensus(colors, np.array([c[3] for c in cells]))
    if ok.sum() < 150:
        return None, stats
    valid_before = int(ok.sum())
    overrun = max(1, ok.sum() / budget)
    if ok.sum() > budget:
        rng = np.random.default_rng(37)
        drop = rng.choice(np.flatnonzero(ok), ok.sum() - budget, replace=False)
        ok.flat[drop] = False
    sigma = (0.93 * np.sqrt(overrun) * radius * width)[ok]
    stats.update(
        added=int(ok.sum()),
        supportedBeforeBudget=valid_before,
        minSupport=int(count[ok].min()),
        medianSupport=float(np.median(count[ok])),
        medianDistance=float(np.median(np.linalg.norm(xyz[ok] - origin, axis=1))),
        pitch=float(pitch),
    )
    return np.column_stack([xyz[ok], median[ok], sigma, count[ok], rays[ok]]), stats


def field_parameters(samples, sh):
    from x4.detail_seeds import ellipse_geometry

    axes, sizes = ellipse_geometry(samples[:, 8:11], samples[:, 8:11], samples[:, 6])
    n = len(samples)
    return [
        block[None].astype("f4")
        for block in (
            samples[:, :3],
            axes,
            np.log(sizes),
            (samples[:, 3:6] / 255 - 0.5) / 0.2820947918,
            np.zeros((n, *sh), dtype="f4"),
            np.full(n, 1.05, dtype="f4"),
        )
    ]


def far_evidence(data, views, field, grid, degree=3):
    """Require agreement of *rendered* background colour with actual training pixels."""
    import mlx.core as mx
    from refine_room import model_from, render

    model = model_from(field)
    proxy = mx.zeros((1, 1, model.means.shape[1], 2))
    for view in sorted(views, key=lambda v: v.time):
        pose = np.eye(4)
        pose[:3, :3] = view.rotation
        pose[:3, 3] = -view.rotation @ view.eye
        k = view.k.copy()
        k[:2, 2] += 0.5
        rgb, _, alpha = render(
            model,
            mx.array(pose[None, None], mx.float32),
            mx.array(k[None, None], mx.float32),
            *grid,
            proxy,
            True,
            degree,
            with_alpha=True,
        )
        mx.eval(alpha, rgb)
        a = np.asarray(alpha[0])
        covered = a > 0.56
        if covered.sum() < 64:
            continue
        bg = (np.asarray(rgb[0]) - (1 - a[..., None]) * 0.025) / np.maximum(0.1, a[..., None])
        image = cv2.imread(str(data / "images" / view.name))
        mask = cv2.imread(str(data / "masks" / (view.name + ".png")), 0)
        if image is None or mask is None:
            raise FileNotFoundError(view.name)
        color = cv2.resize(image, grid, interpolation=cv2.INTER_AREA)[..., ::-1] / np.float32(255)
        safe = cv2.resize(mask, grid, interpolation=cv2.INTER_AREA) == 255
        error = np.max(abs(bg - color), axis=2)
        # Preserve contrasting edges such as window frames, blinds and tables.
        visible = covered & safe
        match = visible & (error < 0.115)
        strong = cv2.erode(np.uint8(match), np.ones((3, 3), "uint8")) > 0
        yield view, visible, match, strong


def displacement_votes(xyz, evidence, depth_dir):
    """Count at most one vote per physical time, even for overlapping pinholes."""
    import mlx.core as mx

    @mx.compile
    def project(points, counts, last, maps, projection, group):
        h, w = maps.shape[:2]
        uvz = points @ projection[:, :3].T + projection[:, 3]
        z = uvz[:, 2]
        uv = mx.round(uvz[:, :2] / mx.maximum(z, 1e-4)[:, None]).astype(mx.int32)
        u, v = uv[:, 0], uv[:, 1]
        inside = (z > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        obs = maps[mx.clip(v, 0, h - 1), mx.clip(u, 0, w - 1)]
        near = (obs[:, 3] > 0) & (mx.abs(z - obs[:, 3]) < 0.08 * z)
        flags = mx.concatenate([obs[:, :3] > 0, near[:, None]], axis=1)
        vote = flags & inside[:, None] & (last != group)
        return counts + vote, mx.where(vote, group, last)

    count = mx.zeros((len(xyz), 4), mx.int32)
    last = mx.full(count.shape, -1, mx.int32)
    points = mx.array(xyz, mx.float32)
    for view, seen, matched, clear in evidence:
        depth_path = depth_dir / Path(view.name).with_suffix(".npz")
        if depth_path.is_file():
            with np.load(depth_path) as field:
                depth = cv2.resize(
                    field["depth"], seen.shape[::-1], interpolation=cv2.INTER_NEAREST_EXACT
                )
        else:
            depth = np.zeros_like(seen, dtype="f4")
        flags = np.stack([seen, matched, clear, depth], axis=-1)
        mat = view.k @ np.column_stack([view.rotation, -view.rotation @ view.eye])
        count, last = project(
            points,
            count,
            last,
            mx.array(flags, mx.float32),
            mx.array(mat, mx.float32),
            mx.array(view.time),
        )
        mx.eval(count, last)
    return np.asarray(count).T


def confidence(votes):
    """Leave uncertain occlusions, real frames and stereo-supported surfaces alone."""
    seen, matched, interior, supported = votes
    ratio = matched / np.maximum(seen, 1)
    reject = (supported == 0) & (interior >= 3) & (ratio >= 0.50)
    return np.where(reject, np.clip((ratio - 0.38) * 6 + 0.11 * interior, 0, 6), 0)


def combine(arrays, field, votes, stats):
    attenuation = confidence(votes)
    stats["occluding"] = int((attenuation > 0).sum())
    if stats["occluding"] > 0.17 * len(attenuation):
        stats["reason"] = "excessive foreground displacement"
        stats["added"] = 0
        return arrays
    result = [np.concatenate([a, b], axis=1) for a, b in zip(arrays, field, strict=True)]
    result[-1][0, : len(attenuation)] -= attenuation.astype("f4")
    return result


def seed_background(work, arrays, size, budget):
    import json

    from refine_room import load_colmap_scene

    data = work / "colmap-stereo"
    split = json.loads((work / "training/split.json").read_text())
    ignored = set(split["withheld"])
    if {capture(name) for name in ignored} != set(split["holdout_capture_indices"]):
        raise ValueError("Far-field training received a mismatched capture split")
    scene = load_colmap_scene(data, 1, *size, normalize_world_space=False)
    hits, params = find_tracks(
        data, scene.cameras, ignored, size, invalid=set(split["fully_masked_views"])
    )
    samples, stats = distant_samples(data, hits, params, budget)
    if samples is None:
        return arrays, stats
    field = field_parameters(samples, arrays[4].shape[2:])
    maps = far_evidence(data, [v for v, _ in hits], field, params[-1])
    votes = displacement_votes(arrays[0][0], maps, work / "stereo")
    return combine(arrays, field, votes, stats), stats
