"""Fused Adam updates and on-device densification statistics for X4 training."""

from functools import partial

import mlx.core as mx
from mlx.optimizers import Adam
import numpy as np
from scanner_points_training_utils import ScannerDefaultStrategyRuntime


@partial(mx.compile, shapeless=True)
def _adam(param, grad, momentum, variance, lr):
    """Fuse the default MLX Adam update across dynamically sized splat tensors."""
    m = 0.9 * momentum + 0.1 * grad
    v = 0.999 * variance + 0.001 * mx.square(grad)
    return param - lr * m / (mx.sqrt(v) + 1e-8), m, v


class MetalAdam(Adam):
    def apply_single(self, gradient, parameter, state):
        # Keep MLX's state layout so splitting and pruning can resize both moments.
        if self.bias_correction or self.betas != [0.9, 0.999] or self.eps != 1e-8:
            return super().apply_single(gradient, parameter, state)
        updated, state["m"], state["v"] = _adam(
            parameter, gradient, state["m"], state["v"], self.learning_rate.astype(gradient.dtype)
        )
        return updated


@mx.compile
def accumulate(grad, radii, sums, counts, scale):
    # X4 uses one image per batch. Every visible splat contributes exactly once.
    visible = mx.all(radii[0, 0] > 0, axis=-1)
    norm = mx.linalg.norm(grad[0, 0] * scale, axis=-1)
    return sums + mx.where(visible, norm, 0), counts + visible


class MetalStrategy(ScannerDefaultStrategyRuntime):
    """Run the original clone/split/prune logic with the accumulated statistics."""

    pending = None

    def _sync(self):
        if self.pending is not None:
            self.grad2d, self.count = (np.array(a) for a in self.pending)
            self.pending = None
            self.last_grad2d_stats = self._grad2d_stats()

    def update_state(self, d_viewspace, radii, width, height, n_cameras, d_viewspace_abs=None):
        if not self.config.enabled:
            return
        if n_cameras != 1 or self.config.absgrad or self.radii is not None:
            self._sync()
            return super().update_state(
                d_viewspace, radii, width, height, n_cameras, d_viewspace_abs
            )
        if self.pending is None:
            self.pending = mx.array(self.grad2d), mx.array(self.count)
        scale = mx.array([width * 0.5, height * 0.5])
        self.pending = accumulate(d_viewspace, radii, *self.pending, scale)
        mx.eval(*self.pending)

    def after_optimizer_step(self, step, model, optimizers, color_mode):
        if self.config.should_refine(step) or self.config.should_reset_opacity(step):
            self._sync()
        super().after_optimizer_step(step, model, optimizers, color_mode)

    def summary(self):
        self._sync()
        return super().summary()


def split_ellipsoids(means, scales, rotations, logits):
    """Symmetric long-axis split (arXiv:2508.12313, Long-Axis Split).

    Replace random offsets in all three dimensions with two children on the
    principal axis. In particular, a planar parent stays on the same plane.
    Ordering matches the paired feature/optimizer state in the MLX trainer.
    """
    axis = np.argmax(scales, axis=1)
    rows = np.arange(len(axis))
    offset = 0.45 * scales[rows, axis, None] * rotations[rows, :, axis]
    centers = np.concatenate((means - offset, means + offset))
    widths = scales * np.float32(np.sqrt(1 - 0.45**2))
    widths[rows, axis] = 0.55 * scales[rows, axis]
    # Children overlap. Reduce their alpha instead of duplicating opacity
    # along the training ray, which can introduce a front-facing veil.
    alpha = 0.65 / (1.0 + np.exp(-np.clip(logits, -30, 30)))
    return (
        centers.astype(np.float32),
        np.tile(np.log(np.maximum(widths, 1e-12)), (2, 1)).astype(np.float32),
        np.tile(np.log(alpha / (1 - alpha)), 2).astype(np.float32),
    )


class DetailStrategy(MetalStrategy):
    """Use both the geometry and angular visibility of high-gradient splats."""

    def _duplicate_high_grad_small(self, model, optimizers, color_mode):
        # Use a single ranked split operation for both large and small splats.
        return 0

    def _split_high_grad_large(self, step, original_gaussian_count, model, optimizers, color_mode):
        from scanner_points_training_utils import quat_wxyz_to_rotmat

        if color_mode != "sh":
            raise ValueError("Expected a spherical-harmonic model for detail fitting")
        available = self.detail_budget - original_gaussian_count
        if available <= 0:
            return 0
        score = self.grad2d / np.maximum(1, self.count)
        # Avoid allocating the budget to isolated gradients in a single view.
        score *= np.minimum(1, 0.5 + 0.25 * self.count)
        selected = np.flatnonzero(score > self.config.grow_grad2d)
        if len(selected) > available:
            order = np.argsort(-score[selected], kind="stable")
            selected = np.sort(selected[order[:available]])
        if not len(selected):
            return 0
        mask = np.zeros(original_gaussian_count, dtype=bool)
        mask[selected] = True
        mx.eval(model.means, model.log_scales, model.normalized_quats, model.opacity_logits)
        children = split_ellipsoids(
            np.asarray(model.means[0])[selected],
            np.exp(np.asarray(model.log_scales[0])[selected]),
            quat_wxyz_to_rotmat(np.asarray(model.normalized_quats[0])[selected]),
            np.asarray(model.opacity_logits[0])[selected],
        )
        for name in ("means", "quats", "log_scales", "opacity_logits", "features_dc", "features_rest"):
            self._apply_split_to_param_and_optimizer(model, optimizers, name, mask, *children)
        self._apply_split_to_state(mask)
        mx.eval(model.means, model.quats, model.log_scales, model.opacity_logits)
        return int(len(selected))
