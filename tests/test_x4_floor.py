"""Verify floor evidence used to locate occlusions and constrain floaters."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from x4.floor_support import dominant_floor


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
