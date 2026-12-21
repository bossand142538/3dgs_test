"""Safety checks for the optional surface below the X4 rig."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from x4.floor_support import dominant_floor, floor_colors


class FloorTest(unittest.TestCase):
    def test_consistent_horizontal_stereo_support_under_level_path(self):
        rng = np.random.default_rng(3)
        samples = rng.uniform(-1, 1, (600, 3))
        samples[:, 1] = 2.0
        samples[:120, 1] = 0.8
        centers = np.zeros((10, 3))
        stamps = np.repeat(np.arange(10), 60)
        down = np.array([0.0, 1.0, 0.0])
        result = dominant_floor(samples, centers, down, stamps)
        self.assertAlmostEqual(result[2], 2.0)
        self.assertEqual(len(result[3]), 480)
        self.assertIsNone(dominant_floor(samples, centers, down, stamps % 5))
        self.assertIsNone(dominant_floor(samples, centers, -down, stamps))
        self.assertIsNone(dominant_floor(samples[:, [1, 0, 2]], centers, down, stamps))
        centers[:4, 1] = 1.2
        self.assertIsNone(dominant_floor(samples, centers, down, stamps))

    def test_color_requires_distinct_views_without_occlusion_or_masking(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            k = np.array([[32.0, 0, 32], [0, 32.0, 32], [0, 0, 1.0]])

            def camera(name, offset, gray=123, visible=255):
                path = root / name
                path.parent.mkdir(exist_ok=True)
                cv2.imwrite(str(path), np.full((64, 64, 3), gray, np.uint8))
                cv2.imwrite(str(path) + ".png", np.full((64, 64), visible, np.uint8))
                matrix = np.eye(4)
                matrix[0, 3] = -offset
                return SimpleNamespace(
                    image_name=name, image_path=path, viewmat=matrix, K=k
                )

            a = camera("a_down/frame_00001.jpg", 0.0)
            b = camera("b_down/frame_00002.jpg", 0.25)
            point = np.array([[0.0, 0.0, 2.0]])
            inv = np.full((32, 32), 0.5)

            def check(second, depth=inv):
                return floor_colors(point, [a, second], [inv, depth], root, 64, 2.0)[
                    0
                ].item()

            self.assertTrue(check(b))
            self.assertFalse(check(b, inv * 2))
            self.assertFalse(check(camera("b_down/frame_00001.jpg", 0.25)))
            self.assertFalse(check(camera("a_down/frame_00002.jpg", 0.01)))
            self.assertFalse(check(camera("a_down/frame_00003.jpg", 0.25, 10)))
            self.assertFalse(check(camera("a_down/frame_00004.jpg", 0.25, visible=0)))
