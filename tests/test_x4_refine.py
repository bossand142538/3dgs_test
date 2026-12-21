"""Regression tests for X4 cleanup on overlapping virtual cameras."""

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from surface_evidence import free_space_votes
from x4.process import prefer_cleanup
from x4.refine_x4 import soften_foreground, training_evidence


class X4RefineTest(unittest.TestCase):
    def test_duplicated_views_and_surface_support(self):
        p = np.array([[0, 0, 4]], dtype="f4")
        sigma = np.array([0.01], dtype="f4")
        k = np.array([[20.0, 0, 30], [0, 20.0, 30], [0, 0, 1.0]])
        with TemporaryDirectory() as folder:
            path = Path(folder)
            rows = []
            for i, (t, x, z) in enumerate(
                (
                    (2, 0.0, 10),
                    (1, -0.5, 10),
                    (2, 0.0, 10),
                    (3, 0.5, 10),
                    (4, 0.0, 0),
                    (5, 0.5, 4),
                )
            ):
                rows.append({"view": f"v{i}.jpg", "peers": [], "capture": t})
                np.savez(
                    path / f"v{i}.npz",
                    depth=np.full((60, 60), z, dtype="f4"),
                    K=k,
                    rotation=np.eye(3),
                    translation=[-x, 0.0, 0.0],
                )
            for length, votes, seen in ((3, 2, 2), (4, 3, 3), (5, 3, 3), (6, 0, 4)):
                f, v = free_space_votes(p, sigma, path, {"maps": rows[:length]})
                self.assertEqual((f.item(), v.item()), (votes, seen))

    def test_only_soften_repeated_contradictions_and_preserve_source(self):
        logits = np.array([[0, 0, 0, 0, 2, 2, -15]], dtype="f4")
        front = np.array([0, 3, 4, 3, 5, 6, 0])
        result, n = soften_foreground(logits, front, np.array([0, 4, 5, 6, 5, 6, 0]))
        self.assertEqual(n, 3)
        np.testing.assert_array_equal(logits, [[0, 0, 0, 0, 2, 2, -15]])
        np.testing.assert_array_equal(result[0, [0, 3, 4, 6]], [0, 0, 2, -15])
        np.testing.assert_allclose(
            1 / (1 + np.exp(-result[0, [1, 2]])), [0.25, 0.125], rtol=2e-7
        )
        self.assertTrue(np.isfinite(result).all())
        self.assertLess(result[0, 5], 2)

    def test_reject_audit_heldout_peers_and_duplicate_times(self):
        names = [
            "a_mid/frame_00001.jpg",
            "a_mid/frame_00002.jpg",
            "b_mid/frame_00002.jpg",
            "a_mid/frame_00003.jpg",
            "a_mid/frame_00004.jpg",
        ]
        k = np.array([[4.0, 0, 2], [0, 4.0, 2], [0, 0, 1.0]])
        cameras = {
            n: SimpleNamespace(image_name=n, K=k, viewmat=np.eye(4)) for n in names
        }
        split = {
            "holdout_capture_indices": [4],
            "withheld": [names[4]],
            "fully_masked_views": [],
        }
        valid = {
            "split": "train",
            "depth_saved": True,
            "holdout_times": [4],
            "size": [4, 4],
            "maps": [{"name": names[0], "peers": [names[1], names[3]]}],
        }
        with TemporaryDirectory() as folder:
            path = Path(folder)
            (path / "a_mid").mkdir()
            stored = k.copy()
            stored[:2, 2] -= 0.5
            np.savez(
                path / "a_mid/frame_00001.npz",
                depth=np.ones((4, 4)),
                K=stored,
                rotation=np.eye(3),
                translation=np.zeros(3),
            )

            def check(info):
                (path / "metrics.json").write_text(json.dumps(info))
                return training_evidence(cameras, split, path, 4)

            self.assertEqual(check(valid)["maps"][0]["capture"], 1)
            for override in (
                {"split": "audit"},
                {"holdout_times": []},
                {"depth_saved": False},
                {"maps": valid["maps"] * 2},
                {"maps": [{"name": names[0], "peers": [names[1], names[2]]}]},
                {"maps": [{"name": names[0], "peers": [names[1], names[4]]}]},
            ):
                with self.subTest(override=override), self.assertRaises(ValueError):
                    check(valid | override)

    def test_selection_requires_geometry_gain_without_large_regressions(self):
        original = {
            "psnr": 25.0,
            "ssim": 0.7,
            "too_near_percent": 6.0,
            "too_far_or_missing_percent": 1.0,
        }
        improved = original | {"too_near_percent": 4.0}
        scores = {"baseline": original, "enhanced": improved, "depth_views": 8, "depth_captures": 3}
        self.assertTrue(prefer_cleanup(scores))
        self.assertFalse(prefer_cleanup(scores | {"depth_captures": 1}))
        self.assertFalse(prefer_cleanup(scores | {"depth_views": 0, "enhanced": {}}))
        for worse in (
            {"psnr": 24.0},
            {"ssim": 0.68},
            {"too_near_percent": 6.0},
            {"too_far_or_missing_percent": 3.0},
        ):
            self.assertFalse(prefer_cleanup(scores | {"enhanced": improved | worse}))
