"""Geometry and rendering checks for low-parallax reconstruction."""

import sys
import unittest
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from refine_room import model_from, render
from x4.active_region import render_full
from x4.far_field import (
    View,
    color_consensus,
    confidence,
    continuous_distance,
    distant_peers,
    face_rays,
    field_parameters,
    grid_samples,
    motion_vectors,
    robust_depth,
    supported_bearings,
)
from x4.foreground_audit import bounds, foreground_weight, thresholds
from x4.training_runtime import split_ellipsoids


class BackgroundTests(unittest.TestCase):
    def setUp(self):
        self.k = np.array([[220.0, 0, 128], [0, 220.0, 128], [0, 0, 1]])
        self.eye = np.zeros(3)

    def camera(self, time, x):
        return View(f"a_mid/frame_{time:05d}.jpg", time, self.k, np.eye(3), np.array([x, 0.0, 0.0]))

    def test_distinct_training_exposures(self):
        camera = self.camera(1, 0)
        views = [
            self.camera(*pair)
            for pair in [
                (1, 0.37),
                (2, 0.34),
                (2, 0.40),
                (3, 0.15),
                (9, 0.50),
                (12, 0.46),
                (15, 0.0),
            ]
        ]
        result = distant_peers(
            camera,
            views,
            np.array([v.time for v in views]),
            np.stack([v.eye for v in views]),
            np.array([v.rotation[2] for v in views]),
            1.0,
        )
        self.assertEqual([v.time for v in result], [2, 12])

    def test_inverts_translation_and_rejects_near_or_lateral_mismatches(self):
        uv = np.array([[88, 110], [159, 183], [112, 97], [121, 151]], dtype=float)
        peers = np.array(
            [
                [0.25, 0.05, 0.1],
                [-0.29, -0.06, 0],
                [0.18, 0.13, -0.2],
                [-0.2, 0.2, 0.1],
                [0, 0.3, 0],
            ]
        )
        points = (np.column_stack([uv, np.ones(4)]) @ np.linalg.inv(self.k).T) * np.array(
            [45, 2, 60, 100]
        )[:, None]
        mapped = (points[None] - peers[:, None]) @ self.k.T
        observed = mapped[:, :, :2] / mapped[:, :, 2:]
        observed[-1, 0, :] += 26
        observed[:, 2, 0] += 54
        vectors = np.stack(
            [motion_vectors(o, p, self.k) for o, p in zip(observed, peers, strict=True)]
        )
        valid = np.ones(vectors.shape[:2], bool)
        valid[2:, 3] = False
        keep, depth, count = robust_depth(uv, vectors, observed - uv, valid, 1.0)
        np.testing.assert_array_equal(keep, [True, False, False, False])
        self.assertEqual(count[0], 4)
        self.assertAlmostEqual(depth[0], 1 / 45, places=6)

    def test_repeated_orientations_alone_cannot_create_a_cluster(self):
        def tracks(times):
            return [(self.camera(t, t * 0.01), np.array([[128, 128, 0.01, 5.0]])) for t in times]

        self.assertEqual(len(supported_bearings(tracks([1, 1, 2, 2]), self.eye, 1)), 0)
        self.assertEqual(len(supported_bearings(tracks([1, 2, 3, 4]), self.eye, 1)), 4)

    def test_seam_and_single_cell_range(self):
        left = face_rays(0, np.array([1, 0.1]))
        right = face_rays(2, np.array([1, 0.1]))
        np.testing.assert_allclose(left, right)
        cells = [(0, np.array([0.99, 0.1]), 160.0), (2, np.array([0.99, 0.1]), 80.0)]
        rays, pitch = grid_samples(cells, 0.005, 64)
        np.testing.assert_allclose(np.linalg.norm(rays, axis=2), 1.0)
        self.assertGreater(pitch.min(), 0)
        dist = continuous_distance(cells, np.stack([left[None], right[None]]))
        np.testing.assert_allclose(dist, 2 / (1 / 80 + 1 / 160))
        self.assertTrue(np.all(continuous_distance(cells[:1], rays[:1]) == 160))

    def test_consensus_and_unknown_rays(self):
        colors = np.full((2, 2, 7, 3), [55, 70, 73], dtype=np.uint16)
        colors[0, 0, 4:] = [254, 254, 240]
        colors[0, 1, 3:] = 256
        colors[1, 0] = [142, 180, 202]
        median, ok, count = color_consensus(colors, np.array([0.02, 0.22]))
        np.testing.assert_array_equal(ok, [[True, False], [True, False]])
        self.assertEqual(count[0, 0], 4)
        np.testing.assert_array_equal(median[0, 0], [55, 70, 73])
        # No neighbours, no matter how many, can validate an unobserved ray.
        colors[:] = [126, 174, 199]
        colors[0, 1, :] = 256
        colors[1, 0, :3] = [125, 182, 204]
        colors[1, 0, 3:5] = [118, 171, 205]
        chosen, ok, count = color_consensus(colors, np.array([0.01, 0.03]))
        self.assertFalse(ok[0, 1])
        self.assertGreaterEqual(count[ok].min(), 4)
        self.assertIn(chosen[1, 0].tolist(), colors[1, 0].tolist())

    def test_displaced_foreground_requires_strong_interior_support(self):
        levels = confidence(np.array([[8, 8, 8, 8], [8, 7, 6, 3], [7, 7, 2, 3], [1, 0, 0, 0]]))
        self.assertEqual(levels[0], 0)
        self.assertGreater(levels[1], 1.0)
        np.testing.assert_array_equal(levels[2:], 0)

    def test_distant_point_visible_in_optimizer_and_export_camera(self):
        sample = np.array([[0.0, 0.0, 450.0, 215.0, 160.0, 110.0, 27.0, 6.0, 0.0, 0.0, 1.0]])
        model = model_from(field_parameters(sample, (15, 3)))
        proxy = mx.zeros((1, 1, 1, 2))
        view = mx.eye(4)[None, None]
        k = mx.array([[22.0, 0.0, 16.0], [0.0, 22.0, 16.0], [0.0, 0.0, 1.0]])[None, None]
        train = render_full(model, proxy, view, k, 32, 32, 16, 3)
        rgb, depth = render(model, view, k, 32, 32, proxy, True, 3)
        self.assertGreater(rgb[0, 16, 16, 0].item(), 0.46)
        self.assertAlmostEqual(depth[0, 16, 16].item(), 1 / 450, places=5)
        np.testing.assert_allclose(np.asarray(rgb), np.asarray(train["render_colors"]), atol=2e-5)

    def test_long_axis_split_preserves_center_and_thin_axis(self):
        center = np.array([[0.5, 0.5, 3.0], [0.0, 0.0, 30.0]])
        rotations = np.stack([np.eye(3), np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])])
        scales = np.array([[2, 1, 0.02], [1, 4, 0.01]])
        means, log_sigma, logits = split_ellipsoids(
            center, scales, rotations, np.array([1.0, -1.0])
        )
        np.testing.assert_allclose((means[:2] + means[2:]) / 2, center, atol=1.0e-6)
        np.testing.assert_allclose(means[:2, 0], [-0.4, 1.8], atol=1.0e-6)
        np.testing.assert_allclose(means[:2, 2], center[:, 2])
        self.assertTrue((np.exp(log_sigma[:2]) < scales).all())
        self.assertTrue(np.isfinite(logits).all())
        self.assertLess(logits[1], -1.0)


class ForegroundOpacityTests(unittest.TestCase):
    def test_thresholds_bracket_reference_and_missing_pixels(self):
        depth = np.array([[0.2, 0, 3], [3.1, 80, 1800]], np.float32)
        cuts, lo, hi = thresholds(depth)
        target = 0.8 * depth[depth > 0].astype(float)
        self.assertTrue(np.all((cuts[lo] <= target) & (target <= cuts[hi])))
        self.assertLessEqual((cuts[hi] / cuts[lo]).max(), 1.025001)
        with self.assertRaises(ValueError):
            thresholds(np.zeros((2, 3)))
        with self.assertRaises(ValueError):
            bounds(np.array([[0.8], [0.2]]), np.array([0]), np.array([1]))

    def test_transparency_in_front_of_correct_surface_counts(self):
        data = np.array(
            [
                [0, 0, 1, 205, 204, 209, 0.20, 8, 0, 0, 1],
                [0, 0, 2, 255, 255, 255, 0.30, 8, 0, 0, 1],
            ],
            float,
        )
        arrays = field_parameters(data, (15, 3))
        arrays[-1][0] = [-2.1972246, 6]
        model = model_from(arrays)
        proxy = mx.zeros((1, 1, 2, 2))
        k = mx.array([[20, 0, 16.5], [0, 20, 16.5], [0, 0, 1.0]])[None, None]
        depth = np.zeros((32, 32), np.float32)
        depth[16, 16] = 2.0
        result = foreground_weight(model, proxy, mx.eye(4)[None, None], k, (32, 32), depth, 1.0)
        self.assertAlmostEqual(result["early_alpha_low"], 0.1, places=4)
        self.assertAlmostEqual(result["early_alpha_high"], 0.1, places=4)
