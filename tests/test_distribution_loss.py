"""Depth dispersion, pixel masking and visibility gradients on the Metal rasterizer."""

import sys
import unittest
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from refine_room import Target, model_from, render, training_loss
from x4.distribution_loss import (
    depth_code,
    distribution_loss,
    supported_ranges,
    thickness,
)
from x4.visibility import integrator


class DepthDistributionTests(unittest.TestCase):
    def test_accept_only_supported_unmasked_surfaces_away_from_silhouettes(self):
        z = np.ones((16, 20), "f4")
        z[:, 14:] *= 4.0
        z[2, 2] = np.nan
        mask = np.full((32, 40), 255, "u1")
        mask[7, 8] = 0
        depth, pivot = supported_ranges(z, mask)
        self.assertEqual(pivot, 1.0)
        self.assertTrue(np.isfinite(depth).all())
        self.assertEqual(depth[2, 2], 0)
        self.assertEqual(depth[3, 4], 0)
        self.assertTrue(np.all(depth[:, 13:15] == 0))
        self.assertEqual(depth[8, 16], 4.0)
        self.assertIsNone(supported_ranges(z, mask * 0))

    def test_separated_layers_fail_even_when_the_mean_is_right(self):
        measured = mx.array([2.0, 2.0])
        target = depth_code(measured, 2.0)
        valid = mx.array([True, False])

        def penalty(alpha, mean, squared):
            return float(
                thickness(mx.array([[alpha, mean, squared], [1.0, 4.0, 16.0]]), target, valid)
            )

        self.assertAlmostEqual(penalty(1.0, 2.0, 4.0), 0.0)
        self.assertGreater(penalty(1.0, 2.0, 5.0), 0.1)
        self.assertGreater(penalty(0.0, 0.0, 0.0), 0.1)

    def setUp(self):
        self.pose = mx.eye(4)[None, None]
        self.K = mx.array([[80.0, 0.0, 48.0], [0.0, 80.0, 32.0], [0.0, 0.0, 1.0]])[None, None]
        self.params = [
            mx.array(np.asarray(a)[None], mx.float32)
            for a in (
                [[0, 0, 1.2], [0.0, 0.0, 2.0]],
                np.tile([1.0, 0.0, 0.0, 0.0], (2, 1)),
                np.log([[0.22, 0.22, 0.015], [0.65, 0.65, 0.015]]),
                np.ones((2, 3)) * 0.1,
                np.zeros((2, 15, 3)),
                np.array([-0.5, 5.0]),
            )
        ]
        self.proxy = mx.zeros((1, 1, 2, 2))
        self.reference = (np.full((32, 48), 2.0, "f4"), 2.0)

    def test_depth_reference_reduces_opacity_of_front_layer(self):
        def objective(logits):
            m = model_from([*self.params[:-1], logits])
            return distribution_loss(m, self.pose, self.K, (96, 64), self.proxy, self.reference)

        val, grad = mx.value_and_grad(objective)(self.params[-1])
        self.assertTrue(np.isfinite(float(val)))
        self.assertGreater(float(grad[0, 0]), 0.0)
        self.assertLess(float(grad[0, 1]), 0.0)

    def test_combined_loss_differentiates_with_two_render_sizes(self):
        target = Target(
            "test",
            self.pose,
            self.K,
            mx.full((1, 64, 96, 4), 255, mx.uint8),
            mx.full((1, 22, 32), 0.5),
            mx.ones((1, 22, 32), mx.bool_),
            self.reference,
        )

        def objective(params):
            return training_loss(
                params,
                target,
                96,
                64,
                self.proxy,
                0.115,
                3,
                coverage_weight=2.15,
                distribution_weight=0.068,
            )

        value, grads = mx.value_and_grad(objective)(self.params)
        self.assertTrue(np.isfinite(float(value)))
        for g in grads:
            self.assertTrue(np.isfinite(np.asarray(g)).all())
        self.assertGreater(float(mx.max(mx.abs(grads[0]))), 0.0)

    def test_visibility_matches_accumulated_opacity(self):
        model = model_from(self.params)
        _, _, alpha = render(model, self.pose, self.K, 96, 64, self.proxy, True, 3, with_alpha=True)
        measure = integrator(model, (96, 64))
        regions = np.zeros((64, 96, 3), "f4")
        regions[:, :48, 0] = 1
        regions[:, 48:, 1] = 1
        regions[:, :, 2] = 1
        counts = np.asarray(measure(self.pose[0, 0], self.K[0, 0], regions))
        np.testing.assert_allclose(
            counts.sum(0),
            np.sum(np.asarray(alpha)[0, :, :, None] * regions, axis=(0, 1)),
            rtol=1.0e-4,
        )
        np.testing.assert_allclose(counts[:, :2].sum(1), counts[:, 2], rtol=1.0e-4)
