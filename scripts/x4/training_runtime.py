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
