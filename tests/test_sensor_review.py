import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from sensor_review import SensorReview
from x4.evaluate_cleanup import partition_results


class SensorReviewTests(unittest.TestCase):
    def test_sensor_pictures_mask_both_sides_and_show_only_report_times(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            pixels = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
            valid = np.array([[True, False, True], [True, True, False]])
            original = pixels.copy()
            scenes = [pixels, pixels + 1, pixels + 3]
            writer = SensorReview(root)
            rows = [
                dict(
                    name=f"frame_{idx:05d}.jpg",
                    baseline=dict(psnr=20.0, ssim=0.77),
                    enhanced=dict(psnr=22.0, ssim=0.81),
                )
                for idx in (3, 5)
            ]
            for row in rows:
                writer(row, scenes, valid)
            results = partition_results(rows, [3, 5])
            (root / "metrics.json").write_text(json.dumps(results))
            writer.finish()
            panels = json.loads((root / "review/views.json").read_text())
            self.assertEqual([p["capture"] for p in panels], [3])
            self.assertEqual(results["test"]["depth_views"], 0)
            self.assertNotIn("too_near_percent", results["test"]["baseline"])
            for key, pic in zip(("photo", "previous", "current"), scenes, strict=True):
                with Image.open(root / "review" / panels[0][key]) as image:
                    result = np.asarray(image)
                np.testing.assert_array_equal(result[valid], pic[valid])
                self.assertTrue(np.all(result[~valid] == 119))
            np.testing.assert_array_equal(pixels, original)
            page = (root / "review/index.html").read_text()
            self.assertIn("frame_00003.jpg", page)
            self.assertNotIn("frame_00005.jpg", page)
            self.assertNotIn("/*SAMPLES*/", page)

    def test_refuse_missing_evidence(self):
        with tempfile.TemporaryDirectory() as temp:
            write = SensorReview(Path(temp))
            pixels = np.ones((2, 3, 3), np.uint8)
            with self.assertRaises(ValueError):
                write({}, [pixels] * 3, np.zeros((2, 3), bool))
            with self.assertRaises(ValueError):
                write({}, [pixels], np.ones((2, 3), bool))

    def test_path_is_derived_from_centres_and_never_changes_a_pose(self):
        from types import SimpleNamespace
        from sensor_review import camera_path

        cameras = {}
        for i, (x, z) in enumerate([(1, 1), (1, 3), (2, 3)]):
            m = np.eye(4)
            m[:3, 3] = [-x, 0, -z]
            cameras[f"frame_{i + 1:05d}.jpg"] = SimpleNamespace(viewmat=m)
        original = [c.viewmat.copy() for c in cameras.values()]
        path = camera_path(cameras)
        self.assertEqual([p[0] for p in path], [1, 2, 3])
        self.assertLess(path[1][2], path[0][2])
        self.assertGreater(path[2][1], path[1][1])
        for before, camera in zip(original, cameras.values(), strict=True):
            np.testing.assert_array_equal(before, camera.viewmat)
        self.assertIsNone(camera_path({}))
