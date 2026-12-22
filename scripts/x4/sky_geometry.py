"""Move poorly constrained open-sky radiance off the foreground during training.

A blue background can be learned as an opaque surface just beyond the camera
path. Such a surface projects well in the input video but intersects novel
views. Find it by integrating actual alpha-compositing weights on sky rays
from independent training captures. Seed the distant background from measured
directions, leaving the model free to optimise colour and opacity afterwards.
"""

import json
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial import cKDTree
from x4.background import intersect_sphere, open_sky
from x4.stereo_seeds import capture


@dataclass
class Observation:
    view: np.ndarray
    k: np.ndarray
    support: np.ndarray
    samples: np.ndarray


def collect_view(work, camera, shape, center, radius, rng):
    source = work / "colmap-stereo"
    name = camera.image_name
    img = cv2.imread(str(source / "images" / name), cv2.IMREAD_REDUCED_COLOR_4)
    mask = cv2.imread(str(source / "masks" / (name + ".png")), 0)
    if img is None or mask is None:
        raise FileNotFoundError(name)
    k = camera.K * np.array([[shape[0] / mask.shape[1]], [shape[1] / mask.shape[0]], [1]])
    img = cv2.resize(img, shape, interpolation=cv2.INTER_AREA)
    valid = cv2.resize(mask, shape, interpolation=cv2.INTER_AREA) == 255
    sky = open_sky(img, valid)
    # Use extra evidence on the border of a blue component but never seed it
    # from the looser test. Only the interior supplies radiance samples.
    blue = img[:, :, 0].astype(float) > img[:, :, 2] + 10.0
    smooth = (
        cv2.morphologyEx(
            cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.MORPH_GRADIENT, np.ones((3, 3), "u1")
        )
        < 20
    )
    adjacent = cv2.dilate(sky.astype("u1"), np.ones((15, 15), "u1")) > 0
    support = np.stack([sky, sky | (blue & smooth & adjacent & valid), valid], axis=-1).astype("u1")
    y, x = np.nonzero(sky)
    use = rng.choice(len(y), min(2300, len(y)), replace=False)
    y, x = y[use], x[use]
    uv = np.column_stack([x + 0.5, y + 0.5, np.ones(len(x))])
    view = camera.viewmat
    rays = uv @ np.linalg.inv(k).T @ view[:3, :3]
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    eye = -view[:3, :3].T @ view[:3, 3]
    positions = intersect_sphere(rays, eye, center, radius)
    samples = np.column_stack([positions / radius, img[y, x, ::-1], np.full(len(x), capture(name))])
    return Observation(view, k, support, samples)


def fibonacci_sphere(pitch):
    """Approximately equal solid angle per Gaussian, including near the poles."""
    n = round(4 * np.pi / pitch**2)
    t = np.arange(n)
    z = 1 - 2 * (t + 0.5) / n
    angle = t * np.pi * (3 - np.sqrt(5))
    rho = np.sqrt(1 - z * z)
    return np.column_stack([rho * np.cos(angle), rho * np.sin(angle), z])


def directional_sky(observations, center, radius, pitch=0.012):
    """Subsample observed sky rays, keeping their original directions and pixels.

    The sphere is used to bound sampling density only. Each retained seed
    lies exactly on a recorded, unmasked ray and needs independent agreement
    inside the same projected footprint. No extrapolation beyond observations.
    """
    if not observations:
        return np.empty((0, 11))
    raw = np.concatenate([o.samples for o in observations])
    if len(raw) < 1000:
        return np.empty((0, 11))
    grid = fibonacci_sphere(pitch)
    tree = cKDTree(raw[:, :3])
    dist, near = tree.query(grid)
    near = np.unique(near[dist < pitch * 0.90])
    d, ix = tree.query(raw[near, :3], k=24)
    rgb = raw[ix, 3:6]
    compatible = np.max(abs(rgb - raw[near, None, 3:6]), axis=-1) < 23
    close = d < pitch * 1.14
    match = close & compatible
    times = np.sort(np.where(match, raw[ix, 6], -1), axis=1)
    count = (np.diff(times, axis=1) > 0).sum(1) + (times[:, 0] >= 0)
    valid = (count >= 3) & (match.sum(1) >= close.sum(1) * 0.60)
    selected = raw[near[valid]]
    rays = selected[:, :3]
    sigma = np.full(len(rays), pitch * radius * 1.15)
    return np.column_stack([center + radius * rays, selected[:, 3:6], sigma, count[valid], rays])


def sky_support(model, observations):
    """Measure how much light a particular Gaussian contributes to visible sky."""
    import mlx.core as mx
    from x4.visibility import integrator

    h, w = observations[0].support.shape[:2]
    measure = integrator(model, (w, h))
    total = mx.zeros((model.means.shape[1], 3))
    count = mx.zeros((model.means.shape[1],), mx.int32)
    for observation in observations:
        weight = measure(observation.view, observation.k, observation.support)
        total += weight
        count += weight[:, 0] > 0.05
        mx.eval(total, count)
    return np.asarray(total), np.asarray(count)


def sky_proxies(visibility, count, xyz, scales, color, center, radius):
    """Avoid using hue alone. Protect thin structures and mixed silhouettes."""
    sky, border, all_rays = visibility.T
    fraction = sky / np.maximum(all_rays, 1.0e-5)
    soft = border / np.maximum(all_rays, 1.0e-5)
    blue = (
        (color[:, 2] > color[:, 0] + 0.046)
        & (color[:, 2] > color[:, 1] - 0.025)
        & (color[:, 1] > 0.34)
    )
    distance = np.linalg.norm(xyz - center, axis=1)
    broad = np.exp(scales.max(1)) > radius * 0.0012
    interior = (fraction > 0.70) & (soft > 0.78)
    supported = (count >= 3) & (sky > 0.40) & (fraction > 0.41) & (soft > 0.59) & broad & blue
    return (distance < 0.80 * radius) & ((interior & blue & (count >= 2)) | supported)


def prepare_sky(work, arrays, *, passes=2, evidence=None):
    from refine_room import model_from
    from x4.far_field import field_parameters
    from x4.human_volume import geometry_cameras

    init = json.loads((work / "colmap-stereo/initialization.json").read_text())
    sky = init.get("sky")
    stats = {"added": 0, "removed": 0}
    if not sky or sky["evidenceViews"] < 6 or sky["medianSkyFraction"] < 0.10:
        return arrays, stats
    split = json.loads((work / "training/split.json").read_text())
    held = set(split["holdout_capture_indices"])
    if held != set(init["holdoutTimes"]) or held != {capture(n) for n in split["withheld"]}:
        raise ValueError("Sky fitting and stereo must share the same training times")
    cameras = geometry_cameras(work, held)
    invalid = set(split["fully_masked_views"])
    cameras = [c for c in cameras if c.image_name not in invalid]
    if len(cameras) < 8 or any("/" in c.image_name for c in cameras):
        return arrays, stats
    eyes = np.stack([-c.viewmat[:3, :3].T @ c.viewmat[:3, 3] for c in cameras])
    center = np.median(eyes, axis=0)
    limit = max(0, 1600.0 - np.max(abs(center)))
    # A distant but finite shell keeps the model portable to PLY and SPZ.
    radius = min(
        limit, 1050.0, max(4 * sky["radius"], 90 * np.linalg.norm(eyes - center, axis=1).max())
    )
    if radius <= sky["radius"] * 1.25:
        return arrays, stats
    chosen = np.linspace(0, len(cameras) - 1, min(len(cameras), 72)).round().astype(int)
    rng = np.random.default_rng(731)
    k = cameras[0].K
    size = np.rint(448 * k[:2, 2] / max(k[0, 2], k[1, 2])).astype(int)
    observations = [
        collect_view(work, cameras[i], tuple(size), center, radius, rng) for i in chosen
    ]
    samples = directional_sky(observations, center, radius)
    stats.update(trainingViews=len(chosen), radius=float(radius), candidateSamples=len(samples))
    if len(samples) < 250:
        return arrays, stats
    original = arrays
    results = []
    for i in range(passes):
        # Re-evaluate visibility after lifting the first layer. Measure only
        # the original scene, no inserted radiance or withheld observations.
        visibility, counts = sky_support(model_from(arrays), observations)
        color = arrays[3][0] * 0.2820947918 + 0.5
        proxies = sky_proxies(
            visibility, counts, arrays[0][0], arrays[2][0], color, center, sky["radius"]
        )
        removal = int(proxies.sum())
        if not removal:
            break
        sky_fraction = float(visibility[proxies, 0].sum() / max(1, visibility[:, 0].sum()))
        outside = float(
            (visibility[proxies, 2] - visibility[proxies, 1]).sum() / max(1, visibility[:, 2].sum())
        )
        if (i == 0 and sky_fraction < 0.025) or sky_fraction < 0.002:
            break
        if removal > 0.08 * len(proxies) or outside > 0.025:
            return original, dict(stats, reason="mixed or excessive foreground coverage")
        results.append(dict(removed=removal, skyFraction=sky_fraction, otherFraction=outside))
        arrays = [a[:, ~proxies] for a in arrays]
    if not results:
        return original, stats
    # The initial sparse-data pass also supplied a sky shell. Its coefficients
    # may encode compensation for the removed foreground. Replace the wide
    # samples in that band only where independent sky rays support a new one.
    offsets = arrays[0][0] - center
    distance = np.linalg.norm(offsets, axis=1)
    width = np.exp(arrays[2][0].max(1)) / sky["radius"]
    drift = abs(distance / sky["radius"] - 1.0)
    near = (drift < 0.025) & (width > 0.0035)
    near |= (drift < 0.115) & (width > 0.007)
    if near.any():
        angle = cKDTree(samples[:, 8:11]).query(offsets[near] / distance[near, None])[0]
        near[near] = angle < 0.048
        if near.sum() < 1.20 * sky["seeds"]:
            arrays = [a[:, ~near] for a in arrays]
            stats["superseded"] = int(near.sum())
    field = field_parameters(samples, arrays[4].shape[2:])
    if evidence is not None:
        from x4.sky_guard import record

        stats["clearRays"] = record(
            evidence, work, cameras, held, samples, tuple(size), 0.70 * sky["radius"]
        )
    stats.update(
        removed=stats.get("superseded", 0) + sum(r["removed"] for r in results),
        added=len(samples),
        minSupport=int(samples[:, 7].min()),
        passes=results,
    )
    return [np.concatenate([a, b], axis=1) for a, b in zip(arrays, field, strict=True)], stats
