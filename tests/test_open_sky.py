"""Exterior fitting only uses training observations with angular and depth support."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from x4.background import measured_cells
from x4.sky_geometry import directional_sky, fibonacci_sphere, sky_proxies


class ExteriorTests(unittest.TestCase):
    def test_coarse_pass_keeps_one_observed_ray_and_rgb_without_averaging(self):
        xyz = np.array(
            [
                [1, 0.002, 0.001],
                [1, 0.003, 0.002],
                [1, 0.007, 0.003],
                [1, 0.007, 0.004],
                [1, 0.04, 0.02],
                [1, 0.04, 0.03],
                [1, 0.04, 0.03],
            ]
        )
        rgb = np.array(
            [
                [123, 167, 221],
                [137, 160, 230],
                [139, 160, 230],
                [20, 20, 170],
                [110, 160, 229],
                [110, 160, 229],
                [110, 160, 229],
            ],
            "u1",
        )
        keep, n = measured_cells(xyz, rgb, np.array([1, 2, 3, 4, 5, 6, 5]), 1.0)
        self.assertEqual(len(keep), 1)
        self.assertIn(int(keep[0]), (0, 1, 2))
        self.assertEqual(n[0], 3)
        self.assertFalse(len(measured_cells(xyz, rgb, np.arange(7) % 2, 1.0)[0]))

    def test_distinct_exposures_and_robust_sky_color(self):
        pitch = 0.057
        rays = fibonacci_sphere(pitch)[:200]
        np.testing.assert_allclose(np.linalg.norm(rays, axis=1), 1.0)

        def photos(times):
            result = []
            for i, t in enumerate(times):
                rgb = np.tile(
                    [98.0, 180.0, 239.0] if i != 0 else [255.0, 255.0, 255.0], (len(rays), 1)
                )
                result.append(SimpleNamespace(samples=np.c_[rays, rgb, np.full(len(rays), t)]))
            return result

        center = np.array([0.66, -0.25, 1.0])
        self.assertEqual(len(directional_sky(photos([1, 2] * 5), center, 410.0, pitch)), 0)
        shell = directional_sky(photos(range(10)), center, 410.0, pitch)
        self.assertGreater(len(shell), 100)
        # No rays can be added in the unobserved part of the sphere.
        self.assertLessEqual(len(shell), len(rays))
        self.assertTrue(set(map(tuple, shell[:, 8:11])).issubset(set(map(tuple, rays))))
        self.assertTrue((shell[:, 7] >= 3).all())
        np.testing.assert_allclose(np.linalg.norm(shell[:, :3] - center, axis=1), 410.0)
        self.assertTrue(np.allclose(shell[:, 3:6], [98, 180, 239], atol=0.025))

    def test_mixed_patches_or_non_sky_splats_stay_in_place(self):
        color = np.tile([0.35, 0.65, 0.90], (6, 1))
        color[3] = [0.95, 0.6, 0.22]
        xyz = np.zeros((6, 3))
        xyz[1, 0] = 10
        counts = np.array([8, 8, 1, 8, 6, 8])
        vis = np.array([[7.8, 8.6, 9]] * 4 + [[2, 4, 9], [5.6, 6.4, 9]])
        scales = np.log(np.full((6, 3), 0.20))
        scales[-1] = np.log(0.005)
        result = sky_proxies(vis, counts, xyz, scales, color, np.zeros(3), 10.0)
        np.testing.assert_array_equal(result, [True, False, False, False, False, False])
