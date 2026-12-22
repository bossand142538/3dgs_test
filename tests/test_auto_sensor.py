"""Calibrated sensor-coordinate scoring for fresh runs of the same source."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import pycolmap

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from sensor_comparison import SensorComparison, coordinates


class SensorTests(unittest.TestCase):
    def test_sensor_projection_keeps_half_pixel_correspondence(self):
        camera = pycolmap.Camera(model="PINHOLE", width=192, height=128, params=[112, 112, 96, 64])
        k = np.array([[56, 0, 48], [0, 56, 32], [0, 0, 1]], np.float64)
        y, x = np.mgrid[:64, :96]
        pixels = np.stack([x, y], axis=-1)
        np.testing.assert_allclose(coordinates(camera, k, (96, 64)), pixels, atol=1e-6)
        low = k * np.array([[0.5], [0.5], [1]])
        mapped = coordinates(camera, k, (48, 32), camera, low)
        np.testing.assert_allclose(mapped, pixels[::2, ::2] + 0.5, atol=1e-6)

    def test_two_radial_lenses_project_to_the_same_physical_sensor(self):
        def lens(f, k):
            return pycolmap.Camera(
                model="SIMPLE_RADIAL", width=160, height=120, params=[f, 80, 60, k]
            )

        current, earlier = lens(80, 0.08), lens(78, 0.07)
        k = current.calibration_matrix()
        uv = coordinates(earlier, k, (160, 120), current, k)

        def sensor(lens, xy):
            pixels = xy.reshape(-1, 2) + 0.5
            return lens.img_from_cam(
                np.column_stack((pixels, np.ones(len(pixels)))) @ np.linalg.inv(k).T
            )

        y, x = np.mgrid[:120, :160]
        np.testing.assert_allclose(
            sensor(earlier, uv), sensor(current, np.stack([x, y], -1)), atol=2e-5
        )

    def test_scores_only_shared_pixels_and_rejects_different_exposures(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            pair = SensorComparison.__new__(SensorComparison)
            pair.observations = None
            pair.roots = {"baseline": root / "a", "enhanced": root / "b"}
            pair.size = (32, 16)
            pair.color = {}
            pair.depth = {}
            name = "frame_00123.jpg"
            y, x = np.mgrid[:16, :32]
            for index, (label, path) in enumerate(pair.roots.items()):
                (path / "frames").mkdir(parents=True)
                (path / "colmap/masks").mkdir(parents=True)
                cv2.imwrite(str(path / "frames" / name), np.full((16, 32, 3), 127, "u1"))
                mask = np.ones((16, 32), "u1") * 255
                mask[:, index] = 0
                cv2.imwrite(str(path / "colmap/masks" / (name + ".png")), mask)
                pair.color[label] = pair.depth[label] = np.stack([x, y], -1).astype("f4")
            target, keep = pair.target(name)
            self.assertFalse(target[:, :2, 3].any())
            self.assertTrue(target[:, 2:, 3].all())
            np.testing.assert_array_equal(keep, target[..., 3] > 0)
            pair.observations = root / "b/observations"
            (pair.observations / "images").mkdir(parents=True)
            cv2.imwrite(str(pair.observations / "images" / name), np.full((16, 32, 3), 203, "u1"))
            high, high_keep = pair.target(name)
            np.testing.assert_array_equal(high[..., :3], 203)
            np.testing.assert_array_equal(high_keep, keep)
            (root / "b/frames" / name).write_bytes(b"other source")
            with self.assertRaisesRegex(ValueError, "exposure"):
                pair.target(name)
