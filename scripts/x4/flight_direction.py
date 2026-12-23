"""Choose a stable heading along a 360 recording from observed 3D support."""

from collections import defaultdict

import numpy as np
from scipy.ndimage import gaussian_filter1d
from x4.stereo_seeds import capture


def smooth_aim(scores, angles, step):
    """Choose a complete circular path with bounded speed and low turning cost."""
    if len(scores) < 3 or len(scores) != len(step) + 1:
        raise ValueError("Invalid camera path samples")
    delta = angles[:, None] - angles[None, :]
    delta = np.arctan2(np.sin(delta), np.cos(delta))
    best = scores[0]
    back = []
    for energy, dt in zip(scores[1:], step, strict=True):
        span = max(np.deg2rad(5.1), 0.77 * dt)
        costs = np.where(abs(delta) <= span, 0.22 * (delta / span) ** 2, np.inf)
        choices = best[:, None] - costs
        back.append(np.argmax(choices, axis=0))
        best = energy + np.max(choices, axis=0)
    track = [int(best.argmax())]
    for pointer in reversed(back):
        track.append(int(pointer[track[-1]]))
    phase = np.unwrap(angles[np.array(track[::-1])])
    return gaussian_filter1d(phase, 1.4, mode="nearest")


def guided_rotations(scene, indices, centers, rotations, times, *, world_down=None):
    """Keep every pose on the captured route. Resolve the 360 yaw from track coverage."""
    down = (np.mean(rotations[:, :, 1], axis=0) if world_down is None
            else np.array(world_down, dtype=float))
    if np.linalg.norm(down) < 0.65 or len(indices) < 6:
        return rotations, None
    down /= np.linalg.norm(down)
    right = np.cross(down, rotations[0, :, 2])
    if world_down is not None and np.linalg.norm(right) < 0.7:
        # A hand-held X4 may face the ground when recording begins.
        candidates = np.cross(down, rotations[:, :, 2])
        right = candidates[np.linalg.norm(candidates, axis=1).argmax()]
    if np.linalg.norm(right) < 0.7:
        return rotations, None
    right /= np.linalg.norm(right)
    forward = np.cross(right, down)
    refs = defaultdict(set)
    for im in scene.images.values():
        refs[capture(im.name)].update(int(p.point3D_id) for p in im.get_observation_points2D())
    points = {int(k): v.xyz for k, v in scene.points3D.items()}
    angles = np.arange(72) * np.pi / 36
    directions = np.cos(angles[:, None]) * forward + np.sin(angles[:, None]) * right
    motion = gaussian_filter1d(np.gradient(centers, axis=0), 2.2, axis=0)
    motion /= np.maximum(np.linalg.norm(motion, axis=1, keepdims=True), 1e-8)
    edges = np.linspace(-np.pi / 10, np.pi / 5, 11)
    scores = []
    supported = []
    for i, idx in enumerate(indices):
        if len(refs[idx]) < 12:
            scores.append(np.zeros(len(angles)))
            continue
        ray = np.array([points[p] for p in refs[idx]]) - centers[i]
        axis = ray / np.maximum(np.linalg.norm(ray, axis=1, keepdims=True), 1e-8)
        angle = np.mod(np.arctan2(axis @ right, axis @ forward), np.pi * 2)
        elevation = np.arcsin(np.clip(axis @ down, -1, 1))
        cells = np.histogram2d(angle, elevation, bins=[np.linspace(0, np.pi * 2, 73), edges])[0]
        # Capping local evidence favors structure across the frame over a
        # single feature-rich patch. Smooth in azimuth, including the seam.
        support = np.sum(1 - np.exp(-cells / 2), axis=1)
        signal = gaussian_filter1d(support, 4.8, mode="wrap")
        scores.append(signal / max(1.0, float(signal.max())))
        supported.append(i)
    if len(supported) < 0.6 * len(indices):
        return rotations, None
    scores = gaussian_filter1d(np.stack(scores), 1.6, axis=0)
    moving = 0.20 if world_down is None else 0.38
    energy = scores + moving * (motion @ directions.T) + 0.12 * (rotations[:, :, 2] @ directions.T)
    yaw = smooth_aim(energy, angles, np.diff(times))
    front = np.cos(yaw[:, None]) * forward + np.sin(yaw[:, None]) * right
    # Center the horizontal band of well-constrained geometry in the wide frame.
    pitch = np.deg2rad(7.0 if world_down is None else 2.0)
    look = np.cos(pitch) * front + np.sin(pitch) * down
    x = np.cross(down, front)
    aimed = np.stack([x, np.cross(look, x), look], axis=-1)

    def score(heading):
        selection = (heading @ directions.T).argmax(1)
        return float(np.mean(scores[np.arange(len(indices)), selection]))

    before, after = score(rotations[:, :, 2]), score(look)
    # With a reliable accelerometer reading, stabilise roll and pitch even
    # when the optical yaw already points at a well-observed part of the scene.
    if after < before + (0.04 if world_down is None else -0.05):
        return rotations, None
    return aimed, dict(
        method="automatic multiview coverage",
        observations=len(supported),
        coverageOriginal=before,
        coverageGuided=after,
    )
