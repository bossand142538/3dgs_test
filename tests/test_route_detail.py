"""Cross-check the camera convention, archive provenance and optional far field."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts/colab"), str(ROOT / "scripts")]
from large_job import digest, put_json
from route_detail import pose, recorded_processing
from route_examples import compare_metrics, selected
from route_finish import alternate
from route_rescore import check_holdout, relative_path, score_summary


class ArchiveTests(unittest.TestCase):
    def test_camera_center_up_and_look(self):
        c = np.array([3.25, -1.25, 6.75])
        shot = {"position": c, "target": c + [0, 0, -4], "up": [0, 1, 0]}
        view = pose(shot)
        self.assertEqual(view.shape, (4, 4))
        np.testing.assert_allclose(view @ np.r_[c, 1], [0, 0, 0, 1])
        np.testing.assert_allclose(view @ np.r_[shot["target"], 1], [0, 0, 4, 1])
        np.testing.assert_allclose(view @ [0, 1, 0, 0], [0, -1, 0, 0])
        self.assertAlmostEqual(np.linalg.det(view[:3, :3]), 1)
        for bad in [{"target": c}, {"up": [0, 0, 1]}, {"target": [np.nan, 2, 3]}]:
            with self.assertRaises(ValueError):
                pose(shot | bad)

    def test_archive_clocks_do_not_claim_end_to_end_work(self):
        old = {
            "train_views": 120,
            "withheld": ["a", "b"],
            "coarse_training_seconds": 11,
            "native_training_seconds": 44,
            "training_seconds": 55,
            "scored_views": 1,
        }
        prep = {
            "input_kind": "x4",
            "registered_captures": 2,
            "original_stage_seconds": {
                "decode": 4,
                "sharp_selection": 1,
                "decode_and_sharp_selection": 5,
            },
        }
        paired = {"archive": {"scored_views": 2}, "size": 960}
        result = recorded_processing(prep, old, paired)
        self.assertEqual(result["counts"]["scoredViews"], 2)
        self.assertEqual(result["counts"]["trainViews"], 120)
        self.assertEqual(result["recordedTrainingSeconds"], 55)
        self.assertTrue(result["archive"])
        self.assertEqual(result["evaluationSize"], 960)
        self.assertNotIn("elapsedSeconds", result)
        self.assertEqual(sum(s["seconds"] for s in result["stages"]), 60)
        for bad in [{"withheld": ["a"]}, {"training_seconds": 54}]:
            with self.assertRaises(ValueError):
                recorded_processing(prep, old | bad, paired)

    def test_named_example_must_be_held_out_and_scored_in_same_scene(self):
        name = "a_mid/frame_0007.jpg"
        row = {"name": name, "capture": 7, "final_psnr": 20.0, "final_ssim": 0.64}
        quality = {"scene_sha256": "x", "evaluations": [row]}
        split = {
            "scene_sha256": "x",
            "scored": [name],
            "withheld": [name],
            "holdout_capture_indices": [7],
        }
        self.assertEqual(selected(quality, split, [name]), [row])
        check_holdout(split, split)
        for bad in [
            {"scored": []},
            {"withheld": []},
            {"holdout_capture_indices": [8]},
            {"scene_sha256": "y"},
        ]:
            with self.assertRaises(ValueError):
                selected(quality, split | bad, [name])
        for names in [[], [name, name], ["../a_mid/frame_0007.jpg"]]:
            with self.assertRaises(ValueError):
                selected(quality, split, names)
        for bad in [{"withheld": []}, {"holdout_capture_indices": [8]}]:
            with self.assertRaises(ValueError):
                check_holdout(split | bad, split)
        compare_metrics(20.001, 0.64001, row)
        for psnr, ssim in [(20.10, 0.64), (20, 0.644)]:
            with self.assertRaises(ValueError):
                compare_metrics(psnr, ssim, row)

    def test_summary_exposes_flat_render_and_rejects_duplicates(self):
        row = {
            "name": "a",
            "final_psnr": 17,
            "final_ssim": 0.55,
            "reference_rms_contrast": 0.12,
            "render_rms_contrast": 0.01,
            "constant_color_psnr": 19,
        }
        summary = score_summary([row])
        self.assertEqual(summary["flat_views"], 1)
        self.assertEqual(summary["below_mean_color"], 1)
        for rows in [[], [row, row], [row | {"final_psnr": float("nan")}]]:
            with self.assertRaises(ValueError):
                score_summary(rows)

    def test_no_cross_clip_or_unchecked_alternate(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "detail"
            folder.mkdir()
            self.assertIsNone(alternate(folder, {}))
            html = folder / "viewer.html"
            html.write_bytes(b"checked")
            manifest = {
                "id": "001",
                "source_sha256": "video",
                "current_sha256": "new",
                "processing": {"archive": True, "counts": {"scoredViews": 80}},
                "files": {"viewer.html": {"size": 7, "sha256": digest(html)}},
            }
            put_json(folder / "verified.json", manifest)
            current = {
                "id": "001",
                "source_sha256": "video",
                "files": {"scene.ply": {"sha256": "new"}},
                "processing": {"counts": {"scoredViews": 80}},
            }
            self.assertEqual(alternate(folder, current, offline=True), manifest)
            for bad in [
                {"id": "000"},
                {"source_sha256": "other"},
                {"files": {"scene.ply": {"sha256": "wrong"}}},
                {"processing": {"counts": {"scoredViews": 24}}},
            ]:
                with self.assertRaises(ValueError):
                    alternate(folder, current | bad, offline=True)
            html.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                alternate(folder, current, offline=True)
            for key in [str(root / "detail/viewer.html"), "../viewer.html"]:
                with self.assertRaises(ValueError):
                    relative_path(root, key)


if __name__ == "__main__":
    unittest.main()
