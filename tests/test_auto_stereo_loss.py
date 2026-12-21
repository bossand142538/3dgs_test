"""Training-only depth must use valid pixels and share the RGB raster exactly."""

import sys
import unittest
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from refine_room import model_from, render
from x4.active_region import training_render
from x4.stereo_loss import sample_prior, stereo_loss


class StereoTrainingTests(unittest.TestCase):
    def test_crop_samples_absolute_pixel_centers(self):
        depth = np.arange(6 * 8).reshape(6, 8)
        samples = sample_prior(depth, (16, 12), (2, 4, 15, 11))
        expected = np.array([[depth[y // 2, x // 2] for x in range(2, 15, 3)] for y in (4, 7, 10)])
        np.testing.assert_array_equal(samples[0], expected)

    def test_masked_and_missing_depth_never_contribute(self):
        rgba = np.ones((1, 3, 12, 4), np.float32)
        rgba[:, :, 3, 3] = 0
        reference = mx.array([[[1, 1, 0, 1]]])

        def objective(inverse):
            return stereo_loss(dict(inverse=inverse), mx.array(rgba), reference)

        values = np.full((1, 3, 12), 3.0, dtype=np.float32)
        values[:, 0, 9] = 0.5
        loss, grad = mx.value_and_grad(objective)(mx.array(values))
        self.assertGreater(float(loss), 0.0)
        grad = np.array(grad)
        self.assertGreater(grad[0, 0, 0], 0)
        self.assertLess(grad[0, 0, 9], 0)
        self.assertEqual(np.count_nonzero(grad), 2)
        self.assertEqual(float(objective(mx.ones((1, 3, 12)))), 0.0)

    def test_depth_and_color_match_the_uncropped_render(self):
        pose = mx.eye(4)[None, None]
        intrinsic = mx.array([[100.0, 0.0, 64.0], [0.0, 100.0, 48.0], [0.0, 0.0, 1.0]])[None, None]
        arrays = (
            [[0, 0, 1.6], [0.12, 0.1, 1.8]],
            [[1, 0, 0, 0], [1, 0, 0, 0]],
            np.full((2, 3), -2),
            np.zeros((2, 3)),
            np.zeros((2, 15, 3)),
            np.ones(2),
        )
        model = model_from([np.asarray(a)[None] for a in arrays])
        proxy = mx.zeros((1, 1, 2, 2))
        ref, inverse = render(model, pose, intrinsic, 128, 96, proxy, True, 3)
        for active in [(0, 0, 128, 96), (16, 16, 112, 80)]:
            x, y, right, bottom = active
            out = training_render(model, proxy, pose, intrinsic, 128, 96, 16, 3, active, True)
            self.assertGreater(np.max(np.asarray(out["inverse"])), 0.5)
            np.testing.assert_allclose(out["render_colors"], ref[:, y:bottom, x:right], atol=1e-6)
            np.testing.assert_allclose(out["inverse"], inverse[:, y:bottom, x:right], atol=1e-6)
