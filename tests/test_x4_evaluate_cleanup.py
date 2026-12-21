"""Check X4 audit independence, depth alignment and pixel accounting."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from x4.evaluate_cleanup import depth_errors, evaluation_views, summarize, trajectory_scale
from x4.stereo_seeds import load_depth


class CleanupEvaluationTest(unittest.TestCase):
    def test_compare_runs_fits_scale_to_training_centers_only(self):
        def cameras(positions):
            result = {}
            for i, position in enumerate(positions):
                view = np.eye(4)
                view[:3, 3] = -position
                result[f"a_mid/frame_{i:05d}.jpg"] = SimpleNamespace(viewmat=view)
            return result

        points = np.array([[0., 0., 0.], [1., 0., 1.], [0., 1., 1.], [1., 1., 1.]])
        before = cameras(points)
        transformed = points[:, [1, 2, 0]] * 2.5 + 10
        transformed[3] += 90
        result = trajectory_scale(before, cameras(transformed), {3})
        self.assertAlmostEqual(result["depth_scale"], 2.5)
        self.assertAlmostEqual(result["relative_error"], 0.)
        self.assertEqual(result["training_positions"], 3)
        with self.assertRaisesRegex(ValueError, "align"):
            trajectory_scale(before, cameras(transformed), set())
        with self.assertRaisesRegex(ValueError, "stationary"):
            trajectory_scale(before, cameras(points * 0.), set())

    def test_audit_may_measure_an_unscored_view_but_needs_training_peers(self):
        rgb, other = "a_mid/frame_00007.jpg", "b_left/frame_00007.jpg"
        first, second = "a_mid/frame_00006.jpg", "a_mid/frame_00008.jpg"
        repeat = "b_mid/frame_00006.jpg"
        cameras = dict.fromkeys([rgb, other, first, second, repeat])
        split = {"holdout_capture_indices": [7], "withheld": [rgb, other], "scored": [rgb]}
        row = {"name": other, "peers": [first, second]}
        audit = {"split": "audit", "holdout_times": [7], "maps": [row]}
        self.assertEqual(evaluation_views(cameras, split, audit), ({rgb}, {other}))
        for invalid in (
            {"split": "train"},
            {"holdout_times": [6]},
            {"maps": [row, row]},
            {"maps": [dict(row, name=first)]},
            {"maps": [dict(row, peers=[first, repeat])]},
            {"maps": [dict(row, peers=[first, second, rgb])]},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                evaluation_views(cameras, split, audit | invalid)

    def test_depth_cache_checks_pose_and_pixel_centres_after_scaling(self):
        k = np.array([[10., 0, 8], [0, 10., 8], [0, 0, 1.]])
        camera = SimpleNamespace(image_name="frame_00007.jpg", K=k, viewmat=np.eye(4))
        expected = np.array([[5., 0, 3.5], [0, 5., 3.5], [0, 0, 1.]])
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            np.savez(folder / "frame_00007.npz", depth=np.ones((8, 8)), K=expected,
                     rotation=np.eye(3), translation=np.zeros(3))
            np.testing.assert_array_equal(load_depth(folder, camera, [8, 8], 16), 1.)
            with self.assertRaisesRegex(ValueError, "coordinates"):
                load_depth(folder, camera, [8, 8], 8)
            camera.viewmat[2, 3] += 1
            with self.assertRaisesRegex(ValueError, "coordinates"):
                load_depth(folder, camera, [8, 8], 16)

    def test_missing_rays_and_unmeasured_pixels_do_not_hide_errors(self):
        measured = np.array([[0., 1., 1., 1., 1.]])
        inverse = np.array([[2., 2., 1.25, 1., 0.]])
        stats, flags = depth_errors(inverse, measured)
        np.testing.assert_array_equal(flags, [[False, True, False, False, False]])
        self.assertEqual(stats["too_near_percent"], 25.)
        self.assertEqual(stats["missing_pixels"], 1)
        self.assertEqual(stats["too_far_or_missing_pixels"], 1)
        self.assertAlmostEqual(stats["median_relative_error"], .2)
        perfect, _ = depth_errors(np.ones((2, 6)), np.ones((1, 6)))
        rows = [
            {"depth_pixels": 4, "model": stats},
            {"depth_pixels": 6, "model": perfect},
            {"model": {"psnr": 25., "ssim": .75}},
        ]
        report = summarize(rows, "model")
        self.assertEqual(report["too_near_percent"], 10.)
        self.assertEqual(report["missing_percent"], 10.)
        self.assertEqual(report["ssim"], .75)
