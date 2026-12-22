"""Guard the remove-only stage against geometry, opacity and appearance edits."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from refine_room import model_from, render
from removal_proof import FIELDS, compare
from x4.occlusion_inputs import region_cameras


class PersonFilteringTests(unittest.TestCase):
    def test_held_exposures_and_duplicate_directions_are_excluded(self):
        images = [
            SimpleNamespace(
                name=f"{lens}/frame_{t:05}.jpg",
                projection_center=lambda: np.zeros(3),
                cam_from_world=lambda: SimpleNamespace(
                    rotation=SimpleNamespace(matrix=lambda: np.eye(3))
                ),
            )
            for lens in ("a", "b")
            for t in range(6)
        ]
        frame = SimpleNamespace(
            world=lambda p: np.array([0, 0, 2]), axes=np.eye(3)[[0, 2, 1]], height=1.0
        )
        region = SimpleNamespace(center=np.zeros(2), top=1.0, radii=np.array([0.2, 0.2]))
        views = region_cameras(images, frame, region, 0, {2}, 256)
        self.assertEqual([v.time for v in views], [0, 1, 3, 4, 5])
        x, y = np.mgrid[:32, :32]
        xyz = views[0].rays(32)
        uv, _ = views[0].project(xyz, 32)
        np.testing.assert_allclose(uv, np.stack((y, x), -1), atol=1e-5)

    def setUp(self):
        self.n = 17
        self.ids = np.array([3, 7, 9])
        self.before, self.after = {}, {}
        rng = np.random.default_rng(8)
        for key, shape in zip(FIELDS, ((3,), (4,), (3,), (3,), (15, 3), ()), strict=True):
            values = rng.normal(size=(1, self.n, *shape)).astype("f4")
            self.before[key] = values
            self.after[key] = np.delete(values, self.ids, axis=1)
        for params in (self.before, self.after):
            params.update(active_sh_degree=3, max_sh_degree=3, color_mode="sh")

    def test_bitwise_equivalence_of_every_surviving_attribute(self):
        proof = compare(self.before, self.after, self.ids)
        self.assertEqual(proof["attributesPerSplat"], 59)
        self.assertEqual(proof["retained"], 14)
        self.assertTrue(proof["bitExact"])
        for key in FIELDS:
            changed = self.after[key].copy()
            changed.view("u4").flat[-1] ^= 1
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "changed retained"):
                compare(self.before, dict(self.after, **{key: changed}), self.ids)

    def test_invalid_deletion_or_added_geometry_is_rejected(self):
        for ids in ([9, 7, 3], [3, 7, 7], [-1, 7, 9], [3, 7, 17], [3, 8, 9], [2, 7, 9, 10]):
            with self.assertRaises(ValueError):
                compare(self.before, self.after, ids)
        with self.assertRaises(ValueError):
            compare(self.after, self.before, np.empty(0, dtype=int))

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
