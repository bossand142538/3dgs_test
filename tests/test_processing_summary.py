"""Image counts and timers for the same Mac, notebook and portable viewer UX."""

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from processing_summary import colab_processing, mac_processing, update_viewer


class ProcessingSummaryTest(unittest.TestCase):
    def test_viewer_near_control_is_calibrated_and_optional(self):
        quality = {"camera_geometry": {"near_plane": 0.05, "optical_depth_min": 0.32}}
        info = colab_processing({"input_kind": "x4"}, quality)
        self.assertEqual(info["viewerNearLimit"], 0.2)
        for prep in ({"input_kind": "perspective"}, {}):
            self.assertNotIn("viewerNearLimit", colab_processing(prep, quality))
        quality["camera_geometry"]["near_plane"] = float("nan")
        self.assertNotIn("viewerNearLimit", colab_processing({"input_kind": "x4"}, quality))

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def record(self, name, **values):
        path = self.root / (name + ".json")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(values))

    def test_newest_mac_pass_and_overlapping_clocks(self):
        self.record("sampling", paired=True, sampled=118)
        self.record(
            "timings",
            sampled=104,
            registered=104,
            totalSeconds=233,
            prepareSeconds=84,
            trainingSeconds=120,
            subprocessSecondsIncludingOverlap={
                "map": 61.56,
                "stereo": 30,
                "private/path": 1,
            },
        )
        self.record("training/split", train_views=128)
        self.record(
            "detail/split",
            train_views=960,
            withheld=["private/path"] * 80,
            total_registered_views=1040,
            holdout_capture_indices=list(range(8)),
        )
        self.record("selection", test={"rgb_views": 12})
        info = mac_processing(self.root)
        self.assertEqual(info["camera"], "x4")
        self.assertEqual(info["counts"]["trainViews"], 960)
        self.assertEqual(info["counts"]["withheldViews"], 80)
        self.assertEqual(info["counts"]["withheldCaptures"], 8)
        self.assertEqual(info["counts"]["testViews"], 12)
        self.assertEqual(info["counts"]["candidateCaptures"], 118)
        self.assertNotIn("private", json.dumps(info))
        self.assertTrue(info["overlap"])
        self.assertEqual(info["elapsedSeconds"], 233)
        self.assertEqual(info["details"][0], {"id": "map", "seconds": 61.56})

    def test_colab_worker_without_wall_time_and_no_duplicate_decode(self):
        prep = {
            "stage_seconds": {
                "decode_and_sharp_selection": 5,
                "decode": 4,
                "sharp_selection": 1,
            }
        }
        quality = {
            "load_seconds": 0,
            "training_seconds": 5,
            "export_seconds": 1,
            "render_seconds": 3,
        }
        report = colab_processing(prep, quality)
        self.assertNotIn("elapsedSeconds", report)
        self.assertEqual(
            [s["id"] for s in report["stages"]],
            ["decode", "sharp_selection", "load", "train_loop", "export", "render"],
        )
        self.assertEqual(mac_processing(self.root)["counts"], {})

    def test_aggregate_and_separate_clocks_are_never_conflated(self):
        prep = {
            "input_kind": "x4",
            "projected_views": 10,
            "stage_seconds": {"mapping": 6},
        }
        result = {"preview": {"frames": 18}, "training_seconds": 4, "train_views": 9}
        timing = {"stage_seconds": {"prepare": 8, "train": 10}, "elapsed_seconds": 19}
        legacy = colab_processing(prep, result, timing)
        self.assertTrue(legacy["combinedPreview"])
        self.assertEqual(legacy["elapsedSeconds"], 19)
        self.assertEqual(legacy["counts"]["totalViews"], 10)
        self.assertEqual(
            [s["id"] for s in legacy["details"]], ["mapping", "train_loop"]
        )
        timing["stage_seconds"] = {"mapping": 6, "train": 4, "render": 2}
        current = colab_processing(prep, result, timing)
        self.assertFalse(current.get("combinedPreview"))
        self.assertEqual(current["details"], [])
        self.assertFalse(current["overlap"])

    def test_shell_refresh_preserves_both_model_formats_and_escapes_script_text(self):
        marker = '<script type="application/json" id="embedded-scene">'
        suffix = '</script>\n<script type="text/plain">license</script>'
        target = self.root / "viewer.html"
        template = self.root / "viewer-template.html"
        template.write_text("new" + marker + "__COLAB_SCENE_JSON__" + suffix)
        for model in (
            '"model":"MjM="}',
            '"modelBytes":2}</script><script class="splat-chunk">MjM=',
        ):
            tail = ',"assets":{"photo":"aGVsbG8="},' + model + suffix
            target.write_text("old" + marker + '{"scene":{"title":"บ้าน"}' + tail)
            processing = {"device": "</script>", "counts": {"trainViews": 3}}
            update_viewer(target, processing, template=template)
            update_viewer(target, processing)
            page = target.read_text()
            self.assertTrue(page.startswith("new" + marker))
            self.assertTrue(page.endswith(tail))
            self.assertIn(r"\u003c/script>", page)
            scene, _ = json.JSONDecoder().raw_decode(page.split('"scene":')[1])
            self.assertEqual(scene, {"title": "บ้าน", "processing": processing})

    def test_failed_shell_update_leaves_original_intact(self):
        target = self.root / "unknown.html"
        target.write_text("other viewer")
        with self.assertRaises(ValueError):
            update_viewer(target, {"counts": {}})
        self.assertEqual(target.read_text(), "other viewer")


if __name__ == "__main__":
    unittest.main()
