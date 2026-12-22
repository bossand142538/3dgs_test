"""Use matched cameras and rank pictures by available evidence only."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from inspection_views import Shot, reference_views, transform
from x4.evaluate_cleanup import trajectory_alignment


class ReviewTests(unittest.TestCase):
    def test_similarity_maps_both_position_and_optical_axis(self):
        before = np.array(
            [[0.0, 0.0, 0.0], [2.0, -1.0, 0.0], [0.0, -1.0, 3.0], [1.0, 1.0, 0.5], [1.0, 2.0, 1.0]]
        )
        rotation = Rotation.from_euler("xyz", [0.032, 0.012, 0.96]).as_matrix()
        after = 1.54 * before @ rotation + [0.1, 2.0, -0.9]
        after[0] = 77

        def cameras(xyz):
            result = {}
            for i, eye in enumerate(xyz):
                view = np.eye(4)
                view[:3, 3] = -eye
                result[f"frame_{i:05d}.jpg"] = SimpleNamespace(viewmat=view)
            return result

        alignment = trajectory_alignment(cameras(before), cameras(after), {0})
        self.assertAlmostEqual(alignment[0]["depth_scale"], 1.54)
        self.assertEqual(alignment[0]["training_positions"], 4)
        shot = Shot("review", "close", 2, after[2], rotation, np.eye(3), (512, 512))
        eye, axes, scale = transform(shot, alignment)
        self.assertAlmostEqual(scale, 1.54)
        np.testing.assert_allclose(eye, before[2], atol=1.0e-12)
        np.testing.assert_allclose(axes, np.eye(3), atol=1.0e-12)

    def test_reference_area_has_priority_over_better_scores(self):
        names = [f"b_mid/frame_{t:05d}.jpg" for t in range(5)]
        cameras = {
            n: SimpleNamespace(
                viewmat=np.eye(4),
                K=np.array([[400.0, 0.0, 512.0], [0.0, 400.0, 512.0], [0.0, 0.0, 1.0]]),
            )
            for n in names
        }

        def row(i, n):
            return dict(
                name=n,
                baseline={"psnr": 30.0, "semantic": {"chairs": {"pixels": (i + 1) * 5000}}},
                enhanced={"psnr": 41.0 - i},
            )

        metrics = dict(
            views=[row(i, n) for i, n in enumerate(names)],
            test=dict(times=[1, 2, 3]),
            render_size=1792,
        )
        shots = list(reference_views(metrics, cameras, True))
        self.assertEqual([s.time for s in shots], [3, 2, 1])
        self.assertEqual(shots[0].size, (1792, 1792))
        self.assertAlmostEqual(shots[0].k[0, 2], 896.0)
