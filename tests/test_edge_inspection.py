import sys
import base64
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from edge_inspection import frame_clock, photo_patches, write_inspection
from x4.occlusion_inputs import Crop


class SourceCheck(unittest.TestCase):
    def test_only_visible_neighbourhoods_preserve_actual_colours(self):
        pixels = np.array([[9, 8], [19, 24]])
        photo = np.random.default_rng(118).integers(0, 256, (32, 33, 3), dtype="u1")
        valid = np.ones(photo.shape[:2], bool)
        valid[6, 10] = False
        encoded = photo_patches(photo, valid, pixels)
        result = cv2.imdecode(np.frombuffer(base64.b64decode(encoded), "u1"), -1)
        np.testing.assert_array_equal(result[6, 10], 0)
        np.testing.assert_array_equal(result[30, 0], 0)
        shown = result[:, :, 3] > 0
        np.testing.assert_array_equal(result[shown, :3], photo[shown])
        with self.assertRaises(ValueError):
            photo_patches(photo, valid, np.array([[10, 6]]))

    def test_never_guess_an_exposure(self):
        sample = dict(clock="decoded", sourceFrames=[3, 9], indices=[2, 7], times=[0.0, 0.21])
        self.assertEqual(frame_clock(sample), {2: (3, 0.0), 7: (9, 0.21)})
        self.assertEqual(frame_clock(dict(sample, paired=True)), {1: (3, 0.0), 2: (9, 0.21)})
        self.assertEqual(frame_clock(dict(sample, clock="nominal")), {})

    def test_links_use_correct_time_group_and_sensor(self):
        side = 31
        views = {
            2: {
                i: Crop(f"r2-{i:06}", i, 2, np.zeros(3), np.eye(3), 1, 10, "a/frame.jpg")
                for i in [1, 3, 4, 5]
            }
        }
        grid = np.mgrid[:side, :side][::-1].transpose(1, 2, 0) * 2.1

        def read(pose, with_source):
            self.assertTrue(with_source)
            self.assertNotEqual(pose.time, 4)
            return (
                np.full((side, side, 3), pose.time, "u1"),
                np.ones((side, side), bool),
                grid,
                (77, 77),
            )

        sample = dict(
            clock="decoded", sourceFrames=[4, 7, 10, 13, 16], paired=True, times=list(range(5))
        )
        rows = np.array([[0, 0, 1, 3, 3, 3, 3, 15, 15, 3, 5, 1, 16, 15, 15, 14]], float)
        proof = dict(evidenceSHA256="abc", verifiedSeeds=1)
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "inspection.html"
            write_inspection(
                file, proof, sample, views, np.array([2]), rows, np.array([78]), side, read
            )
            payload = file.read_text().split('id="data">')[1].split("</script>")[0]
        evidence = json.loads(payload)
        self.assertEqual(evidence["points"], [78])
        self.assertEqual([s["frame"] for s in evidence["sources"]], [4, 10, 16])
        links = np.frombuffer(base64.b64decode(evidence["links"]), "<f4").reshape(-1, 6)
        np.testing.assert_allclose(
            links,
            [[1, 15, 15, 31.5, 31.5, 0], [2, 16, 15, 33.6, 31.5, 1], [0, 15, 14, 31.5, 29.4, 1]],
        )
