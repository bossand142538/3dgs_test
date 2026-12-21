"""Regression checks for paired lens data, masked refinement and model thumbnails."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from export_scene import camera_shot
from refine_surfaces import prefetch_rgba
from x4.process import verify_frames, verify_lenses


class X4PipelineTests(unittest.TestCase):
    def test_matching_lens_counts_can_still_have_different_timestamps(self):
        lens = dict(width=3840, height=3840, start_time="0", nb_frames="90", avg_frame_rate="30/1")
        verify_lenses([lens, lens])
        verify_lenses([lens, dict(width=3840, height=3840)])
        for key, value in dict(start_time="1", nb_frames="91", avg_frame_rate="29/1").items():
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                verify_lenses([lens, lens | {key: value}])

    def test_two_lenses_must_have_matching_contiguous_samples(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for lens in "ab":
                (root / lens).mkdir()
                for i in (1, 2, 4):
                    (root / lens / f"{i:04}.jpg").touch()
            with self.assertRaises(ValueError):
                verify_frames(root)
            (root / "a/0003.jpg").touch()
            with self.assertRaises(ValueError):
                verify_frames(root)
            (root / "b/0003.jpg").touch()
            self.assertEqual(verify_frames(root), 4)

    def test_prefetched_images_keep_sample_order_and_report_decode_errors(self):
        def read(camera, w, h):
            if camera == 3:
                raise FileNotFoundError("missing frame")
            return np.full((h, w, 4), camera, np.uint8)

        order = [1, 2, 1, 0, 0, 2]
        it = prefetch_rgba(range(4), order + [3], (4, 2), read)
        for expected in order:
            camera, pixels = next(it)
            self.assertEqual(camera, expected)
            self.assertEqual(pixels.shape, (2, 4, 4))
            np.testing.assert_array_equal(pixels, expected)
        with self.assertRaisesRegex(FileNotFoundError, "missing frame"):
            next(it)

    def test_gallery_thumbnail_can_be_exported_without_source_photo(self):
        camera = SimpleNamespace(width=64, height=64, calibration_matrix=lambda: np.eye(3))
        image = SimpleNamespace(
            name="b_mid/frame_00007.jpg",
            cam_from_world=lambda: SimpleNamespace(rotation=SimpleNamespace(matrix=lambda: np.eye(3))),
            projection_center=lambda: np.zeros(3),
        )
        with TemporaryDirectory() as folder:
            path = Path(folder)
            shot = camera_shot(
                image, camera, path / "absent", path, np.ones(3), 1, 3, True,
                thumbnail=Image.new("RGB", (32, 32), "green"),
            )
            self.assertEqual(shot["time"], 2)
            with Image.open(path / shot["image"]) as rendered:
                self.assertEqual(rendered.size, (32, 32))
                self.assertGreater(rendered.getpixel((0, 0))[1], 120)
