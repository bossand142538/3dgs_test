"""X4 training-only peer selection and calibrated SGBM depth checks."""

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from room_depth import View, _reference_grid, stereo_depth
from x4.stereo_seeds import PeerIndex, capture


def view(t, x, y=0, lens="a", k=None):
    center = np.array([x, y, 0.0])
    return View(
        f"{lens}_mid/frame_{t:05d}.jpg",
        np.eye(3) if k is None else k,
        np.eye(3),
        -center,
        center,
        np.empty((0, 3)),
    )


class StereoTest(unittest.TestCase):
    def test_training_peers_are_independent_and_stably_ranked(self):
        train = [
            view(11, 0.10),
            view(11, 0.10, lens="b"),  # same score/time, preserve input order
            view(12, 0.10),  # too close in time to 11
            view(8, -0.095),
            view(6, -0.11),
            view(5, -0.15),
            view(10, 0.10),  # reference capture
            view(33, 0.10),  # outside window
            view(3, 0.01),  # insufficient parallax
        ]
        index = PeerIndex(train)
        peers = index.ranked_peers(view(10, 0), 1.0)
        self.assertEqual([capture(p.name) for p in peers], [8, 11, 6])
        self.assertIs(peers[1], train[0])
        self.assertEqual(index.ranked_peers(view(100, 0), 1.0), [])

    def test_held_out_reference_uses_only_training_frames(self):
        train = [view(2, 0.1), view(5, 0.1), view(9, 0.1)]
        held_out = view(7, 0)
        peers = PeerIndex(train).ranked_peers(held_out, 1.0)
        self.assertEqual([capture(p.name) for p in peers], [2, 9, 5])

    def test_pinhole_grid_matches_zero_distortion_and_varies_with_intrinsics(self):
        size = (134, 86)
        k = np.array([[93.0, 0, 64.5], [0, 94.0, 45.5], [0, 0, 1.0]])
        pixels, rays = _reference_grid(size, tuple(k.ravel()))
        expected = cv2.undistortPoints(pixels, k, np.zeros(4)).reshape(86, 134, 2)
        np.testing.assert_array_equal(rays, expected)
        self.assertIs(rays, _reference_grid(size, tuple(k.ravel()))[1])
        self.assertFalse(rays.flags.writeable)
        k[0, 2] += 0.5
        self.assertIsNot(rays, _reference_grid(size, tuple(k.ravel()))[1])

    def test_stereo_recovers_same_plane_for_both_axes(self):
        size = (192, 144)
        k = np.array([[120.0, 0, 95.5], [0, 120.0, 71.5], [0, 0, 1.0]])
        ref = view(3, 0, k=k)
        photo = np.random.default_rng(123).integers(0, 256, (144, 192, 3), dtype=np.uint8)
        for axis, x, y in ((1, 0.2, 0), (0, 0, 0.2)):
            with self.subTest(axis=axis):
                peer = view(5, x, y, k=k)
                pair = {ref.name: photo, peer.name: np.roll(photo, -8, axis=axis)}
                depth = stereo_depth(ref, peer, load_image=pair.__getitem__, size=size)
                self.assertEqual(depth.shape, (144, 192))
                self.assertGreater(np.count_nonzero(depth), 3000)
                self.assertAlmostEqual(np.median(depth[depth > 0]), 3.0, places=3)


if __name__ == "__main__":
    unittest.main()
