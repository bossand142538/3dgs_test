"""Optional route geometry controls for the matched MLX benchmark.

The CPU computes the same sparse samples and path guard decisions as the route
CUDA trainer. MLX evaluates and differentiates the rendered depth loss on Metal.
"""

import json
import sys
from contextlib import contextmanager
from dataclasses import replace
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np


def sparse_loss(render, rgba, prior):
    """Match large_depth.SparseDepthGuide.loss at COLMAP pixel centres."""
    import mlx.core as mx

    if prior is None:
        return 0.0
    samples, x0, y0, strength = prior
    depth = render["expected_depth"]
    _, h, w = depth.shape
    u, v = samples[:, 0] - x0 - 0.5, samples[:, 1] - y0 - 0.5
    x, y = mx.floor(u), mx.floor(v)
    dx, dy = u - x, v - y
    x, y = x.astype(mx.int32), y.astype(mx.int32)
    x1 = mx.clip(x + 1, 0, w - 1)
    y1 = mx.clip(y + 1, 0, h - 1)
    x, y = mx.clip(x, 0, w - 1), mx.clip(y, 0, h - 1)
    indices = mx.stack([y * w + x, y * w + x1, y1 * w + x, y1 * w + x1], axis=-1)
    weights = mx.stack(
        [(1 - dx) * (1 - dy), dx * (1 - dy), (1 - dx) * dy, dx * dy], axis=-1
    )

    def at(image):
        return mx.sum(mx.take(image.reshape(-1), indices, axis=0) * weights, axis=-1)

    observed = at(depth)
    opacity = at(mx.stop_gradient(render["alpha"]))
    valid = (
        (u >= 0)
        & (v >= 0)
        & (u <= w - 1)
        & (v <= h - 1)
        & mx.isfinite(observed)
        & mx.isfinite(opacity)
    )
    valid = valid & (at(rgba[..., 3]) > 0.995)
    opacity = mx.clip(mx.where(valid, opacity, 0.0), 0, 1)
    support = samples[:, 3] * valid
    confidence = support * opacity / (opacity + 0.12)
    ratio = mx.maximum(mx.where(valid, observed, 0.0), 0) / samples[:, 2]
    residual = mx.maximum(-0.15 - mx.log((ratio + 0.03) / 1.03), 0)
    penalty = mx.where(residual < 0.15, mx.square(residual) / 0.30, residual - 0.075)
    return strength * mx.sum(confidence * penalty) / mx.maximum(mx.sum(support), 1.0)


class Prior:
    """Pass per-batch sparse samples through Studio's existing training-only depth hook."""

    def __init__(self, guide):
        self.maps = guide.active
        self.sky = {}
        self.samples = guide.samples
        self.index = guide.index
        self.step = 0

    def prior(self, camera, active):
        import mlx.core as mx

        self.step += 1
        name = camera.image_name
        if name not in self.maps:
            return None
        samples = mx.array(self.samples[self.index[name]])
        return samples, active[0], active[1], 0.06 * min(1.0, self.step / 300)


def decisions(guard, means, quats, log_scales, logits):
    """NumPy equivalent of Geometry._decisions, using the same measured lens paths."""
    from scipy.spatial.transform import Rotation
    from scipy.special import expit

    near = guard.near_plane
    nearest = guard.path_distance(means)
    extent = 2.5 * np.exp(np.max(log_scales, axis=1))
    selected = np.flatnonzero(
        nearest - guard.max_sample_error <= np.maximum(2 * near, extent)
    )
    factor, drop = (
        np.ones(len(selected), dtype=np.float32),
        np.zeros(len(selected), dtype=bool),
    )
    batch = max(1, min(2048, 65536 // len(guard.start)))
    for first in range(0, len(selected), batch):
        sl = slice(first, first + batch)
        ix = selected[sl]
        # The MLX model stores quaternions in wxyz order, SciPy accepts xyzw.
        rot = (
            Rotation.from_quat(quats[ix][:, [1, 2, 3, 0]])
            .as_matrix()
            .astype(np.float32)
        )
        sigma = np.maximum(np.exp(log_scales[ix]), 1e-15)
        vec = guard.start[None] - means[ix, None]
        t = (
            -np.sum(vec * guard.delta, axis=2) / np.maximum(guard.length2, 1e-25)
        ).clip(0, 1)
        directions = vec + t[..., None] * guard.delta
        best = np.argmin(np.sum(directions**2, axis=2), axis=1)
        ray = directions[np.arange(len(ix)), best]
        distance = np.linalg.norm(ray, axis=1)
        ray /= np.maximum(distance[:, None], 1e-15)
        # Measure optical support at the closest point along each camera segment.
        local = (vec @ rot) / sigma[:, None]
        motion = (guard.delta @ rot) / sigma[:, None]
        t = (
            -np.sum(local * motion, axis=2)
            / np.maximum(np.sum(motion**2, axis=2), 1e-25)
        ).clip(0, 1)
        md = np.sqrt(
            np.min(np.sum((local + t[..., None] * motion) ** 2, axis=2), axis=1)
        )
        reaches = (md < 2) & (expit(logits[ix]) * np.exp(-0.5 * md**2) > 0.08)
        factor[sl] = np.where(reaches, np.clip(md / 3, 1e-4, 1), 1)
        axis = np.eye(3, dtype=np.float32)[np.argmin(np.abs(ray), axis=1)]
        u = np.cross(ray, axis)
        u /= np.maximum(np.linalg.norm(u, axis=1)[:, None], 1e-15)
        v = np.cross(ray, u)
        us = (u[:, None] @ rot)[:, 0] * sigma
        vs = (v[:, None] @ rot)[:, 0] * sigma
        a, b, c = np.sum(us**2, axis=1), np.sum(vs**2, axis=1), np.sum(us * vs, axis=1)
        minor = np.sqrt(np.maximum(0.5 * (a + b - np.hypot(a - b, 2 * c)), 0))
        drop[sl] = (distance < 0.5 * near) | (
            (distance < 2 * near) & (minor > 0.2 * np.maximum(distance, near / 2))
        )
    if drop.any() and guard.support is not None:
        hits = np.flatnonzero(drop)
        drop[hits[guard.support.query(means[selected[hits]], workers=4)[0] < near]] = (
            False
        )
    return selected, factor, drop


def apply_guard(model, guard, final):
    """Shrink encroaching splats during training and mask unsupported rows at export."""
    import mlx.core as mx

    xyz, quats = np.asarray(model.means[0]), np.asarray(model.quats[0])
    scales, logits = np.array(model.log_scales[0]), np.array(model.opacity_logits[0])
    keep = np.ones(len(xyz), dtype=bool)
    for export in [False, True] if final else [False]:
        idx, factor, drop = decisions(guard, xyz, quats, scales, logits)
        shrink = (factor < 0.99999) & ~drop
        scales[idx[shrink]] += np.log(factor[shrink])[:, None]
        if export:
            keep[idx[drop]] = False
            guard.report["export"] = {
                "rows_before": len(keep),
                "removed": int(drop.sum()),
                "scale_reductions": int(shrink.sum()),
                "opacity_suppressions": int(drop.sum()),
            }
        else:
            logits[idx[drop]] = np.minimum(logits[idx[drop]], -8)
            stats = guard.report["training"]
            stats["calls"] += 1
            stats["scale_reductions"] += int(shrink.sum())
            stats["opacity_suppressions"] += int(drop.sum())
    model.log_scales = mx.array(scales[None])
    model.opacity_logits = mx.array(logits[None])
    if not keep.all():
        if keep.sum() < 4:
            raise ValueError("No usable splats outside the camera path")
        ix = mx.array(np.flatnonzero(keep).astype(np.int32))
        for attr in (
            "means",
            "quats",
            "log_scales",
            "opacity_logits",
            "features_dc",
            "features_rest",
        ):
            setattr(model, attr, mx.take(getattr(model, attr), ix, axis=1))


def training_near(version, calibrated):
    if version == 1:
        return calibrated
    if version == 2:
        return 0.001
    raise ValueError("Unknown route geometry version")


@contextmanager
def guarded(
    trainer, scene, xyz, rgb, data, out, size, steps, inputs, version, background=None
):
    from colab.large_geometry import prepare
    from x4 import stereo_loss, train_x4, training_runtime, trajectory

    # The Colab scripts also run directly with scripts/colab as their import root.
    with patch.object(sys, "path", [str(Path(__file__).parent / "colab"), *sys.path]):
        from colab.large_depth import SparseDepthGuide

    xyz, rgb, guard = prepare(data, xyz, rgb)
    original_growth = trajectory.growth_range
    measured = xyz
    if background:
        guard.report["distant"] = background.metadata
        xyz = np.concatenate((xyz, background.xyz))
        rgb = np.concatenate((rgb, background.rgb))

    def growth_range(train, points):
        if not background:
            return original_growth(train, points)
        if [v.image_name for v in train] != background.train_order:
            raise ValueError("MLX camera order differs from the CUDA training order")
        # Distant points represent radiance. Their distances are not measured.
        limit = original_growth(train, measured)
        guard.report["near_growth_range"] = limit
        return limit

    scene = replace(
        scene, points=xyz, colors=rgb.astype(np.float32) / 255, raw_point_count=len(xyz)
    )
    original_scales = trainer.knn_log_scales_from_points
    original_entry = train_x4.training_entry

    def scales(points, init_scale):
        log_scales = original_scales(points, init_scale)
        ceiling = np.log(np.maximum(guard.path_distance(points) / 3, 1e-15)).astype(
            np.float32
        )
        guard.report["initial_sigma_capped"] = int(
            np.count_nonzero(np.any(log_scales > ceiling[:, None], axis=1))
        )
        return np.minimum(log_scales, ceiling[:, None])

    class GuardedStrategy(training_runtime.MetalStrategy):
        def after_optimizer_step(self, step, model, optimizers, color_mode):
            super().after_optimizer_step(step, model, optimizers, color_mode)
            if step % 200 == 0 or step == steps:
                apply_guard(model, guard, step == steps)

    def entry(
        trainer, directory, mask_dir, diagnostics, growth_limit, depth, detail_budget
    ):
        split = json.loads((out / "split.json").read_text())
        exclude = set(split["withheld"]) | set(split["fully_masked_views"])
        train = [c for c in scene.cameras if c.image_name not in exclude]
        guide = SparseDepthGuide(data, train, size, device="numpy")
        guard.report["depth_supervision"] = guide.metadata
        print(
            f"Depth constraints from {guide.metadata['views_with_depth']} training views",
            flush=True,
        )
        return original_entry(
            trainer,
            directory,
            mask_dir,
            diagnostics,
            growth_limit,
            Prior(guide),
            detail_budget,
        )

    clip = training_near(version, guard.near_plane)
    inputs.update(geometry_version=version)
    guard.report.update(training_near_plane=clip, evaluation_near_plane=0.001)
    with (
        patch.object(trajectory, "growth_range", growth_range),
        patch.object(train_x4, "training_entry", entry),
        patch.object(
            train_x4,
            "training_render",
            partial(
                train_x4.training_render,
                near_plane=clip,
                expected_depth=True,
            ),
        ),
        patch.object(
            train_x4, "render_full", partial(train_x4.render_full, near_plane=0.001)
        ),
        patch.object(trainer, "knn_log_scales_from_points", scales),
        patch.object(stereo_loss, "stereo_loss", sparse_loss),
        patch.object(training_runtime, "MetalStrategy", GuardedStrategy),
    ):
        yield scene
    inputs.update(camera_geometry=guard.report)
    (out / "camera_geometry.json").write_text(
        json.dumps(guard.report, allow_nan=False, indent=2) + "\n"
    )
