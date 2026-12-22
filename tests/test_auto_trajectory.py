"""Visibility and scale invariants for automatic 360° foreground cleanup."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from x4.trajectory import growth_range, haze_mask, scale_growth, limit_veil


class GrowthTest(unittest.TestCase):
    def test_densification_scales_with_depth_and_respects_world_transform(self):
        gradient = mx.ones((1, 1, 4, 2))
        view = np.eye(4, dtype="f4")
        view[2, 3] = -4
        points = mx.array([[[0, 0, z] for z in (3, 4.5, 5, 9)]], dtype=mx.float32)
        weighted = scale_growth(gradient, points, mx.array(view[None, None]), 1.0)
        np.testing.assert_allclose(np.asarray(weighted)[0, 0, :, 0], [0, 0.25, 1, 1])
        self.assertEqual(gradient.shape, weighted.shape)
        self.assertIs(scale_growth(gradient, points, None, 0), gradient)

    def test_long_rig_walk_uses_nearest_observed_surface_bound(self):
        def cameras(name):
            for x in np.arange(40):
                view = np.eye(4)
                view[0, 3] = -x
                yield SimpleNamespace(viewmat=view, image_name=name)

        points = np.column_stack([np.arange(40), np.zeros(40), np.full(40, 0.4)])
        self.assertAlmostEqual(growth_range(list(cameras("a_down/f.jpg")), points), 0.4)
        self.assertEqual(growth_range(list(cameras("frame.jpg")), points), 0)


class TrajectoryTests(unittest.TestCase):
    def setUp(self):
        self.centers = np.array([[0.0, 0.0, 0.0], [-0.5, 0.0, 0.0]])
        self.evidence = np.tile([0.0, 0.0, 0.5], (40, 1))
        self.xyz = np.tile([0.0, 0.0, 0.8], (500, 1))
        self.xyz[:4, 2] = [0.2, 0.22, 0.15, 0.5]
        self.logits = np.full((1, len(self.xyz)), -3.7)
        self.sigma = np.full(len(self.xyz), 0.2)
        self.logits[0, 1] = 2.0
        self.sigma[2] = 1e-4

    def mask(self, scale=1):
        return haze_mask(
            self.xyz * scale,
            self.sigma * scale,
            self.logits,
            self.centers * scale,
            scale,
            self.evidence * scale,
        )

    def test_suppress_only_near_broad_faint_unsupported_point(self):
        for scale in [0.025, 1, 27]:
            with self.subTest(scale=scale):
                np.testing.assert_array_equal(np.flatnonzero(self.mask(scale)), [0])

    def test_unreliable_scale_and_missing_anchors_leave_model_intact(self):
        self.assertFalse(self.mask(0).any())
        self.evidence = self.evidence[:4]
        self.assertFalse(self.mask().any())

    def test_skip_if_too_many_points_would_change(self):
        self.xyz[10:80, 2] = 0.32
        self.assertFalse(self.mask().any())

    def test_projected_mass_cap_protects_observed_or_tiny_surfaces(self):
        centers = np.r_[self.centers, [[-1, 0, 0], [-2, 0, 0]]]
        self.sigma[4:] = 0.01
        for scale in (0.05, 1, 70):
            geometry = (centers * scale, scale, self.evidence * scale)
            logits, count = limit_veil(self.xyz * scale, self.sigma * scale, self.logits, geometry)
            self.assertEqual(count, 1)
            self.assertLess(logits[0, 0], self.logits[0, 0])
            np.testing.assert_array_equal(logits[:, 1:], self.logits[:, 1:])
            _, changes = limit_veil(self.xyz * scale, self.sigma * scale, logits, geometry)
            self.assertEqual(changes, 0)
        self.assertEqual(limit_veil(self.xyz, self.sigma, self.logits, None)[1], 0)
