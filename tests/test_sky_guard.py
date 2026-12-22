"""Only repeated open sky, never foreground, provides negative space evidence."""

import sys
import tempfile
import unittest
from pathlib import Path

import mlx.core as mx
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from x4.sky_guard import confirmed, load, penalty
from x4.stereo_loss import stereo_loss


class SkyGuardTest(unittest.TestCase):
    def test_no_penalty_on_far_surface_or_invalid_mask(self):
        x = mx.array([0.02, 0.04, 0.13, 0.9, 0.05])
        visible = mx.array([1, 1, 1, 0, 1], mx.bool_)
        cost, gradient = mx.value_and_grad(lambda v: penalty(v, visible, 12.0))(x)
        self.assertGreater(float(cost), 0)
        self.assertGreater(float(gradient[2]), 0)
        self.assertEqual(np.count_nonzero(np.asarray(gradient)), 1)
        self.assertEqual(float(penalty(x, ~mx.ones_like(visible), 12.0)), 0)

    def test_stereo_and_mask_have_priority_over_sky(self):
        rgba = np.ones((1, 6, 12, 4), np.float32)
        rgba[0, 0, 3, 3] = 0
        sky = mx.ones((1, 2, 4), mx.bool_)
        depth = mx.array([[[0.0, 0.0, 0.25, 0.0], [0.0, 0.0, 0.0, 0.0]]])
        pred = np.full((1, 6, 12), 0.04, dtype="f4")
        pred[0, 0, ::3] = [3.0, 3.0, 3.0, 0.0]

        def objective(v):
            return stereo_loss({"inverse": v}, mx.array(rgba), (depth, sky, 14.0))

        _, grad = mx.value_and_grad(objective)(mx.array(pred))
        self.assertGreater(float(grad[0, 0, 0]), 0)
        self.assertLess(float(grad[0, 0, 6]), 0)
        self.assertEqual(np.count_nonzero(np.asarray(grad)), 2)

    def test_only_camera_rays_with_colour_agreement_and_valid_mask(self):
        h, w = 44, 52
        k = np.array([[50.0, 0.0, w / 2], [0.0, 50.0, h / 2], [0, 0, 1.0]])
        rgb = np.array([90, 139, 212])
        img = np.full((h, w, 3), rgb[::-1], "u1")
        valid = np.ones((h, w), bool)
        valid[12, 12] = False
        xy = np.array([[12.0, 12.0], [30.0, 23.0], [17.0, 17.0]])
        rays = np.column_stack([xy + 0.5, np.ones(len(xy))]) @ np.linalg.inv(k).T
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        colors = np.tile(rgb, (3, 1))
        colors[2] = [180, 193, 71]
        hit = confirmed(img, valid, k, np.eye(3), np.zeros(3), cKDTree(rays), rays * 81, colors)
        self.assertTrue(hit[23, 30])
        self.assertEqual(hit.sum(), 1)

    def test_manifest_excludes_validation_or_fully_masked_exposures(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "observed.npz"
            np.savez(
                path,
                names=["frame_00001.jpg", "frame_00002.jpg"],
                held=[3, 21],
                packed=np.packbits(np.ones((2, 16), bool), axis=1),
                grid=[4, 4],
                limit=13.0,
            )
            split = {"holdout_capture_indices": [3, 21], "fully_masked_views": []}
            masks, z = load(path, split)
            self.assertEqual(z, 13.0)
            self.assertEqual(masks["frame_00002.jpg"].sum(), 16)
            for override in (
                {"fully_masked_views": ["frame_00001.jpg"]},
                {"holdout_capture_indices": [2, 3, 21]},
            ):
                with self.assertRaises(ValueError):
                    load(path, split | override)
