"""Check stereo geometry and the conditions that make free-space removal safe."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from room_depth import View, stereo_depth
from surface_evidence import free_space_mask, verify_training_evidence


class SurfaceEvidenceTest(unittest.TestCase):
    def test_training_cache_rejects_another_camera_pose_before_pruning(self):
        shape = (24, 32)
        k = np.array([[50., 0, 32], [0, 50., 24], [0, 0, 1.]])
        cams = [SimpleNamespace(image_name=f"{i}.jpg", K=k, viewmat=np.eye(4)) for i in range(4)]
        info = {"split": "train", "testEvery": 4, "holdout": ["0.jpg"], "size": shape[::-1],
                "maps": [{"view": "1.jpg", "peers": ["2.jpg", "3.jpg"]}]}
        with TemporaryDirectory() as folder:
            depth = Path(folder)
            np.savez(depth / "1.npz", depth=np.ones(shape), K=k * [[0.5], [0.5], [1]],
                     rotation=np.eye(3), translation=np.zeros(3))
            held = verify_training_evidence(cams, (64, 48), 4, depth, info)
            self.assertEqual(held, {"0.jpg"})
            cams[1].viewmat[0, 3] = 1
            with self.assertRaisesRegex(ValueError, "different camera coordinates"):
                verify_training_evidence(cams, (64, 48), 4, depth, info)

    def test_vertical_and_horizontal_stereo_in_either_direction(self):
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            with self.subTest(dx=dx, dy=dy):
                w, h = (160, 96) if dx else (112, 176)
                k = np.array([[80., 0, w/2], [0, 80., h/2], [0, 0, 1]])
                ref = np.random.default_rng(3).integers(0, 256, (h, w, 3), dtype=np.uint8)
                photos = {"reference": ref, "peer": np.roll(ref, (-8*dy, -8*dx), axis=(0, 1))}
                center = np.array([dx, dy, 0.])
                a = View("reference", k, np.eye(3), np.zeros(3), np.zeros(3), [])
                b = View("peer", k, np.eye(3), -center, center, [])
                depth = stereo_depth(a, b, load_image=photos.__getitem__, size=(w, h),
                                     near_match=7, depth_limits=(2, 30))
                self.assertGreater(np.mean(depth > 0), 0.25)
                self.assertAlmostEqual(np.median(depth[depth > 0]), 10., delta=0.1)

    def test_pruning_requires_distinct_free_space_rays(self):
        points = np.array([[0, 0, 4], [0, 0, 10], [0, 0, 12], [0, 0, -3], [100, 0, 3], [0, 0, 8]], np.float32)
        radius = np.array([0.01] * 5 + [2.0], np.float32)
        opacity = np.full(len(points), 0.2, dtype=np.float32)
        k = np.array([[20., 0, 30], [0, 20., 30], [0, 0, 1.]])
        rows = [{"view": f"view{i}.jpg", "peers": ["peer1", "peer2"]} for i in range(3)]
        with TemporaryDirectory() as folder:
            depth = Path(folder)
            for centers, expected in (((-0.5, 0., 0.5), [True] + [False]*5), ((0., 0., 0.), [False]*6)):
                for row, center in zip(rows, centers, strict=True):
                    np.savez(depth / Path(row["view"]).with_suffix(".npz"),
                             depth=np.full((60, 60), 10., np.float32), K=k, rotation=np.eye(3),
                             translation=[-center, 0, 0])
                result = free_space_mask(points, radius, opacity, depth, {"maps": rows})
                np.testing.assert_array_equal(result, expected)
            with self.assertRaises(ValueError):
                free_space_mask(points, radius, opacity, depth, {"maps": rows, "holdout": ["peer1"]})


if __name__ == "__main__":
    unittest.main()
