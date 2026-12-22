import json
from pathlib import Path
import sys
import tempfile
import unittest

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from display_sampling import choose_strength, selection_views, verify_report
from pixel_fidelity import score_regions, summarize_regions
from x4.active_region import display_opacities, display_variance


class DisplaySamplingTest(unittest.TestCase):
    def test_variance_preserves_angular_footprint_until_native_resolution(self):
        spec = {"focalArea": 960 * 920, "strength": 0.5}
        k = np.diag([480, 460, 1])
        self.assertAlmostEqual(display_variance(k, spec), 0.0375)
        self.assertAlmostEqual(display_variance(k * 4, spec), 0.15)
        self.assertEqual(display_variance(k, None), 0.3)

    def test_conic_compensation_matches_full_covariance_ratio(self):
        cov = np.array([[[0.5, 0.25], [0.25, 0.3]], [[0.001, 0], [0, 0.002]], [[4, 1], [1, 2]]])
        conic = np.linalg.inv(cov + 0.3 * np.eye(2))
        conic = mx.array(conic[:, [0, 0, 1], [0, 1, 1]], mx.float32)
        opacity = mx.array([0.7, 0.2, 0.9])
        self.assertIs(display_opacities(opacity, conic, 0.3), opacity)
        for variance in (0, 0.075, 0.15, 0.3):
            expected = np.asarray(opacity) * np.sqrt(
                np.linalg.det(cov + variance * np.eye(2)) / np.linalg.det(cov + 0.3 * np.eye(2))
            )
            result = display_opacities(opacity, conic, variance)
            np.testing.assert_allclose(np.asarray(result), expected, atol=2e-6)
        with self.assertRaises(ValueError):
            display_opacities(opacity, conic, 0.4)

    def test_measurement_ignores_masked_pixels_and_flat_views(self):
        rgb = np.ones((128, 128, 3), "f4")
        valid = np.ones(rgb.shape[:2], bool)
        valid[:, :60] = False
        other = rgb.copy()
        other[:, :60] = 0
        result = score_regions(rgb, other, valid)
        summary = summarize_regions([{"a": {"semantic": result}}], "a")["wholeFrame"]
        self.assertEqual(summary["gradient_rmse"], 0.0)
        self.assertEqual(summary["false_edge_percent"], 0.0)
        self.assertIsNone(summary["aligned_edge_fraction"])

    def test_exclude_report_times_and_reject_spurious_detail(self):
        split = dict(
            holdout_capture_indices=[1, 4, 8, 12],
            withheld=[f"{prefix}/frame_{t:05}.jpg" for t in (1, 4, 8, 12) for prefix in ("a", "b")],
            fully_masked_views=["b/frame_00004.jpg"],
        )
        names = selection_views(split)
        self.assertEqual(
            set(names), {"a/frame_00004.jpg", "a/frame_00012.jpg", "b/frame_00012.jpg"}
        )
        scores = {
            str(s): dict(psnr=p, gradient_rmse=0.02, false_edge_percent=f)
            for s, p, f in [(0.0, 31, 0.5), (0.5, 32, 0.52), (1.0, 33, 0.68)]
        }
        settings = dict(strength=0.5, focalArea=5000)
        grids = [dict(scores=scores)]
        self.assertEqual(choose_strength(grids), 0.5)
        self.assertEqual(choose_strength([]), 0.0)
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            record = dict(settings=settings, grids=grids, views=names)
            file = work / "display.json"
            file.write_text(json.dumps(record))
            verify_report(work, split, settings)
            names[0] = "a/frame_00001.jpg"
            file.write_text(json.dumps(record))
            with self.assertRaises(ValueError):
                verify_report(work, split, settings)
