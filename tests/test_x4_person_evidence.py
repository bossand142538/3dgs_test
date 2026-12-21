"""Check the raw fisheye projection, training split and background veto."""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import cv2
import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from x4.person_evidence import candidates, project, training_pairs


class X4PersonTest(unittest.TestCase):
    def test_project_matches_opencv_and_rejects_back_of_camera(self):
        points = np.array(
            [[0.0, 0.0, 1.0], [-0.76, 0.1, 1.0], [0.6, -2.0, 1.0], [0.3, 0.2, -2.0]]
        )
        img = np.arange(100 * 100 * 4, dtype=np.int32).reshape(100, 100, 4)
        k = np.array([30.0, 30.0, 50.0, 50.0, -0.01, 0.001, 0.002, -0.001])
        pose = np.eye(4)[:3].copy()
        valid, pixels = project(
            mx.array(points), mx.array(pose), mx.array(k), mx.array(img)
        )
        matrix = np.array([[30.0, 0.0, 50.0], [0.0, 30.0, 50.0], [0.0, 0.0, 1.0]])
        reference, _ = cv2.fisheye.projectPoints(
            points[:3, None], np.zeros(3), np.zeros(3), matrix, k[4:]
        )
        x, y = reference.reshape(-1, 2).astype(int).T
        np.testing.assert_array_equal(np.asarray(pixels)[:3], img[y, x])
        np.testing.assert_array_equal(np.asarray(valid), [True, True, True, False])

    def test_veto_if_observed_elsewhere_or_insufficient_baseline_or_consensus(self):
        votes = np.array([20, 20, 20, 7])
        directions = np.array([[15, 0, 0], [15, 0, 0], [20, 0, 0], [6, 0, 0]])
        support = np.array([2, 5, 0, 0])
        np.testing.assert_array_equal(
            candidates(votes, directions, support, 48), [True, False, False, False]
        )

    def test_pairs_exclude_held_out_and_missing_lenses(self):
        names = [
            "a/frame_00001.jpg",
            "b/frame_00001.jpg",
            "a/frame_00002.jpg",
            "a/frame_00003.jpg",
            "b/frame_00003.jpg",
        ]
        raw = SimpleNamespace(
            images={i: SimpleNamespace(name=name) for i, name in enumerate(names)}
        )
        pairs = training_pairs(raw, {1, 2})
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0]["b"].name, names[1])
