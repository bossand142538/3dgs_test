"""Never restore masked people or alter pre-existing surfaces through patch fitting."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from refine_room import model_from, render
from x4.patch_fitting import patch_views, supported_updates, tune
from x4.stereo_seeds import capture


class PatchFittingTests(unittest.TestCase):
    def test_held_exposures_and_duplicate_directions_are_excluded(self):
        cameras = [
            SimpleNamespace(
                image_name=f"{lens}/frame_{t:05}.jpg",
                viewmat=np.eye(4),
                K=np.array([[30, 0, 32], [0, 30, 32], [0, 0, 1]]),
            )
            for lens in ("a_mid", "b_mid")
            for t in range(6)
        ]
        held = {c.image_name for c in cameras if capture(c.image_name) == 2}
        views = patch_views(cameras, held, np.array([[0, 0, 3], [0.2, 0, 3]]), (64, 64))
        self.assertEqual([capture(v.image_name) for v in views], [0, 1, 3, 4, 5])

    def test_color_changes_require_visibility_parallax_and_agreement(self):
        mass = np.ones((3, 4))
        mass[1:, 0] = 0
        rays = np.tile(np.eye(3)[:, None, :], (1, 4, 1))
        rays[:, 1] = [0, 0, 1]
        error = np.ones((3, 4, 3)) * 0.12
        error[0, 2] = -0.45
        opacity = np.zeros((3, 4))
        opacity[:, :2] = 0.4
        opacity[1:, 3] = 0.01
        color, attenuation = supported_updates(mass, error, opacity, rays)
        np.testing.assert_array_equal(color[:3], 0)
        np.testing.assert_array_equal(attenuation[:3], 0)
        self.assertTrue((color[3] > 0).all() and (color[3] < 0.14).all())
        self.assertGreater(attenuation[3], 0)

    def test_wrong_count_cannot_change_preexisting_splats(self):
        report = dict(interpolatedFloor=4, interpolatedSurfaces=0, interpolatedBackground=0)
        model = SimpleNamespace(means=np.zeros((1, 8, 3)))
        with self.assertRaisesRegex(ValueError, "point order"):
            tune(model, report, [], set(), None, (128, 128), 3, expected_base=5)

    def test_zero_channel_measures_occlusion_and_preserves_gradients(self):
        pose = mx.eye(4)[None, None]
        k = mx.array([[40.0, 0.0, 32.0], [0.0, 40.0, 32.0], [0.0, 0.0, 1.0]])[None, None]
        p = mx.zeros((1, 1, 2, 2))
        arrays = (
            [[0, 0, 1.0], [0, 0, 1.5]],
            [[1, 0, 0, 0], [1, 0, 0, 0]],
            np.full((2, 3), -2),
            np.zeros((2, 3)),
            np.zeros((2, 15, 3)),
            np.ones(2),
        )
        model = model_from([np.asarray(a)[None] for a in arrays])

        def loss(opacity, probe):
            model.opacity_logits = opacity
            color, extra = render(model, pose, k, 64, 64, p, probe=probe)
            return mx.sum(color**2) + (mx.sum(extra) if probe is not None else 0)

        opacity = mx.ones((1, 2))
        ordinary, g = mx.value_and_grad(lambda a: loss(a, None))(opacity)
        probed, (g2, mass) = mx.value_and_grad(loss, argnums=(0, 1))(opacity, mx.zeros((1, 1, 2)))
        self.assertAlmostEqual(float(ordinary), float(probed), places=4)
        np.testing.assert_allclose(g, g2, rtol=1e-5)
        self.assertGreater(float(mass[0, 0, 0]), float(mass[0, 0, 1]))
        self.assertGreater(float(mass[0, 0, 1]), 0)
