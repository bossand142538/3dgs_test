"""Numerical and offline publishing checks for the private and portable route study."""

import json
import math
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "scripts/colab")]
from large_job import put_json
from route_report import (
    activity_summary,
    archive_record,
    compare_saved_cameras,
    deltas_by_capture,
    distinct_views,
    mask_benchmark,
    midpoint_selection,
    pair,
    pooled_scores,
    projection_sample,
    render,
    repeated_solver,
    round_values,
)


class RouteReportTests(unittest.TestCase):
    def test_projection_requires_a_real_margin_over_cpu(self):
        sample = {
            "captures": [1, 2, 3, 4],
            "trials_seconds": {"cpu": [1.01, 0.99], "cuda": [0.95, 0.97]},
            "cpu_seconds": 1.0,
            "cuda_seconds": 0.96,
        }
        trace = {
            "parity": {"exact": True},
            "mode": "auto",
            "selected": "opencv_cpu",
            "timed_sample": sample,
        }
        self.assertEqual(projection_sample(trace), {"cpu": 1.0, "cuda": 0.96})
        trace["selected"] = "cuda_triton"
        with self.assertRaisesRegex(ValueError, "threshold"):
            projection_sample(trace)
        sample["cuda_seconds"] = 0.95
        with self.assertRaisesRegex(ValueError, "timing"):
            projection_sample(trace)
        sample["trials_seconds"]["cuda"] = [0.95, 0.95]
        self.assertEqual(projection_sample(trace)["cuda"], 0.95)

    def test_overlap_is_counted_once_and_holdouts_never_train_in_another_window(self):
        prep = {
            "registered_timestamps": {"7": 3.5, "8": 4},
            "source_frames": {"7": 105, "8": 120},
        }
        held = [
            f"{l}_{d}/frame_00007.jpg"
            for l in "ab"
            for d in ("mid", "up", "down", "left", "right")
        ]
        split = {
            "holdout_capture_indices": [7],
            "withheld": held,
            "scored": held[:2],
            "fully_masked_views": [],
            "train_views": 10,
            "total_registered_views": 20,
        }
        second = {**split, "scored": held[1:3]}
        self.assertEqual(
            distinct_views([(prep, split), (prep, second)]),
            {"captures": 2, "train_views": 10, "withheld_views": 10, "scored_views": 3},
        )
        bad = {**prep, "source_frames": {"7": 106, "8": 120}}
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            distinct_views([(prep, split), (bad, second)])
        wrong = {**split, "withheld": held[1:]}
        with self.assertRaisesRegex(ValueError, "direction"):
            distinct_views([(prep, wrong)])
        leaked = {
            **split,
            "holdout_capture_indices": [],
            "withheld": [],
            "scored": [],
            "train_views": 20,
        }
        with self.assertRaisesRegex(ValueError, "Shared"):
            distinct_views([(prep, split), (prep, leaked)])

    def test_saved_trajectory_has_one_shared_scale_and_orientation(self):
        import numpy as np

        centers = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0]] * 2, dtype=float)
        centers[3:, 2] = 0.02
        rotation = np.array([[0.0, -1, 0], [1.0, 0, 0], [0.0, 0, 1]])
        frames = np.tile(np.eye(3), (6, 1, 1))
        poses = {
            "keys": np.array([f"{s}_{i}" for s in "ab" for i in range(3)]),
            "native_c": centers,
            "production_c": 4 * centers @ rotation + [8, 3, 1],
            "native_r": frames,
            "production_r": frames @ rotation,
        }
        same = compare_saved_cameras(poses, range(3))
        self.assertLess(same["center_p95_fraction_of_span"], 1e-9)
        self.assertLess(same["rotation_p95_deg"], 1e-5)
        self.assertLess(same["relative_rotation_p95_deg"], 1e-5)
        poses["production_r"][2] = np.eye(3)
        changed = compare_saved_cameras(poses, range(3))
        self.assertGreater(changed["rotation_p95_deg"], 60)
        self.assertGreater(changed["relative_rotation_p95_deg"], 60)
        with self.assertRaisesRegex(ValueError, "Missing or reordered"):
            compare_saved_cameras(poses, range(4))
        poses["production_r"][2, 2, 2] *= -1
        with self.assertRaisesRegex(ValueError, "Invalid camera"):
            compare_saved_cameras(poses, range(3))

    def test_pose_repeats_require_every_run_and_report_worst_drift(self):
        reference = {
            "method": "native",
            "seconds": 100,
            "frames": 189,
            "points": 1000,
            "observations": 10000,
            "error_px": 0.61,
        }

        def repeat(seconds, angle):
            checks = {
                "coverage": True,
                "points": True,
                "observations": True,
                "reprojection": True,
                "centers": True,
                "rotations": angle <= 0.3,
            }
            return dict(
                reference,
                method="consensus",
                seconds=seconds,
                components=[
                    {
                        "positioning": {
                            "method": "consensus",
                            "trials": [{}] * 5,
                            "seconds": 6,
                        }
                    }
                ],
                comparison={
                    "rotation_p95_deg": angle,
                    "center_p95_fraction_of_span": 0.001,
                    "checks": checks,
                    "passed": all(checks.values()),
                },
            )

        trials = [reference, repeat(39, 0.5), repeat(61, 0.02)]
        profile = {
            "database_sha256": "a" * 64,
            "trials": trials,
            "variants": {"consensus": {"repeats": 2, "speedup": 2, "passed": False}},
        }
        result = repeated_solver(profile, "166", "001", "consensus")
        self.assertEqual(result["candidate"]["seconds"], 50)
        self.assertEqual(result["comparison"]["rotation_p95_deg"], 0.5)
        self.assertFalse(result["passed"])
        profile["variants"]["consensus"]["passed"] = True
        with self.assertRaisesRegex(ValueError, "verdict"):
            repeated_solver(profile, "166", "001", "consensus")
        trials[1] = repeat(39, 0.01)
        self.assertTrue(repeated_solver(profile, "166", "001", "consensus")["passed"])
        for change in (
            {"complete": False},
            {"trials": trials[:2]},
            {"database_sha256": ""},
        ):
            with self.assertRaisesRegex(ValueError, "complete matched trials"):
                repeated_solver(dict(profile, **change), "166", "001", "consensus")

    def test_timeline_does_not_double_count_preparation_or_two_simultaneous_clips(self):
        def row(index, a, b, c, d):
            return {
                "index": index,
                "ready": {"started": a, "finished": b},
                "trained": {"started": c, "finished": d},
            }

        record = activity_summary(
            {
                "043": [row(0, 11, 21, 31, 41), row(0, 11, 21, 41, 51)],
                "166": [row(0, 16, 36, 51, 53)],
            }
        )
        self.assertEqual(len(record["jobs"]), 5)
        self.assertEqual(record["jobs"][0]["start"], 0)
        self.assertEqual((record["ready"], record["trained"]), (25, 22))
        self.assertEqual(record["occupied"], 42)
        self.assertEqual(record["overlap"], 5)
        with self.assertRaises(ValueError):
            activity_summary({"043": [row(0, 21, 11, 31, 41)]})

    def test_midpoint_selection_uses_both_extremes_and_ssim_ranks(self):
        full = [
            {"name": str(i), "final_ssim": i / 100, "final_psnr": 20} for i in range(80)
        ]
        mac = {v["name"]: v.copy() for v in full}
        mac["25"]["final_psnr"] += 5
        mac["43"]["final_psnr"] -= 1
        chosen = midpoint_selection(mac, full[::-1])
        self.assertEqual(chosen["midpoint"], ["8", "40"])
        self.assertEqual(chosen["extremes"], ["25", "43"])
        self.assertEqual(chosen["ranks"]["25"], 26)
        with self.assertRaises(ValueError):
            midpoint_selection(mac, full[:-1])

    def test_count_directions_of_one_camera_instant_together(self):
        def view(name, capture, psnr):
            return {
                "name": name,
                "capture": capture,
                "final_psnr": psnr,
                "final_ssim": psnr / 40,
            }

        a = [view("a", 7, 20), view("b", 7, 16), view("c", 3, 18)]
        b = [view("c", 3, 17), view("b", 7, 15), view("a", 7, 25)]
        clock = {"7": 3.5, "3": 1.5}
        rows = deltas_by_capture(a, b, clock)
        self.assertEqual([r["views"] for r in rows], [1, 2])
        self.assertEqual([r["time"] for r in rows], [1.5, 3.5])
        self.assertEqual([r["psnr_delta_db"] for r in rows], [-1, 2])
        self.assertAlmostEqual(rows[1]["ssim_delta"], 0.05)
        for bad in (b[:-1], [b[0], b[0], b[1]], [dict(b[0], capture=7), *b[1:]]):
            with self.assertRaises(ValueError):
                deltas_by_capture(a, bad, clock)

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.study = Path(tmp.name)

    def test_pool_mse_before_taking_log(self):
        rows = [
            {"valid_pixel_fraction": 0.25, "final_psnr": 10.0, "final_ssim": 0.1},
            {"valid_pixel_fraction": 0.75, "final_psnr": 30.0, "final_ssim": 0.9},
        ]
        data = pooled_scores(rows, 10)
        self.assertEqual(data["valid_pixels"], 100)
        self.assertAlmostEqual(data["pooled_psnr_db"], -10 * math.log10(0.02575))
        self.assertAlmostEqual(data["pixel_weighted_ssim"], 0.7)
        for invalid in [
            [],
            [dict(rows[0], valid_pixel_fraction=0)],
            [dict(rows[1], valid_pixel_fraction=1.2)],
        ]:
            with self.assertRaises(ValueError):
                pooled_scores(invalid, 10)
        with self.assertRaises(ValueError):
            round_values({"data": [math.inf]})

    def test_trial_order_and_all_masks_are_required(self):
        trials = [
            {"mode": mode, "masks": 20, "identical": 20, "elapsed": seconds}
            for mode, seconds in zip(
                ["off", "on", "on", "off"], [12, 5, 6, 10], strict=True
            )
        ]
        data = {"exact": True, "images": 10, "trials": trials}
        self.assertEqual(mask_benchmark(data)["speedup"], 2.0)
        with self.assertRaises(ValueError):
            mask_benchmark({**data, "trials": trials[1:]})
        trials[1]["identical"] -= 1
        with self.assertRaises(ValueError):
            mask_benchmark(data)

    def test_reject_unrelated_mac_and_gpu_trials(self):
        record = {
            "source": {"source": "a_043.insv", "section": 0, "source_sha256": "x"},
            "same_order": False,
        }
        with self.assertRaisesRegex(ValueError, "order"):
            pair(self.study, record)
        record["same_order"] = True
        put_json(self.study / "results/043/source.json", {"source_sha256": "other"})
        with self.assertRaisesRegex(ValueError, "same video"):
            pair(self.study, record)

    def test_historical_scores_must_match_both_plys_and_reserved_views(self):
        metrics = {"final_psnr": 20.3, "final_ssim": 0.66}
        row = {
            "id": "000",
            "index": 0,
            "core_range": [1, 2],
            "source_sha256": "x",
            "files": {"scene.ply": {"sha256": "new"}},
            "metrics": metrics,
        }
        view = {
            "name": "a_mid/frame_0007.jpg",
            "valid_pixel_fraction": 0.94,
            **metrics,
            "reference_rms_contrast": 0.083,
            "render_rms_contrast": 0.07,
            "constant_color_psnr": 15.0,
        }
        quality = {
            "size": 960,
            "scene_sha256": "s",
            "holdout_capture_indices": [7],
            "evaluations": [view],
        }
        original = {
            "train_views": 12,
            "training_seconds": 20,
            "device": "L4",
            "steps": 32000,
            "eval_size": 1920,
            "holdout_capture_indices": [7],
            "sky_qualification": {"reserved_used_for_sky_acceptance": True},
        }
        section = {
            "core": [1, 2],
            "ply": {"path": "models/000/scene.ply", "sha256": "old"},
        }
        put_json(
            self.study / "package/latest-final-delivery.json",
            {"source": "x", "sections": [section]},
        )
        put_json(self.study / "previous/model-000-quality.json", original)
        self.assertIsNone(archive_record(self.study, row, quality, partial=True))
        score = {
            "evaluations": [view],
            "metrics": metrics,
            "scored_views": 1,
            "flat_views": 0,
            "below_mean_color": 0,
        }
        report = {
            "same_reserved_images": True,
            "size": 960,
            "archive_sha256": "old",
            "current_sha256": "new",
            "scene_sha256": "s",
            "archive": score,
            "current": score,
        }
        name = self.study / "previous/rescore-000.json"
        put_json(name, report)
        values = archive_record(self.study, row, quality, partial=False)
        self.assertTrue(values["sky_selection_used_reserved_views"])
        self.assertEqual(values["metrics"], metrics)
        for changed in [
            {"archive_sha256": "wrong"},
            {"current_sha256": "wrong"},
            {"same_reserved_images": False},
            {
                "archive": {
                    **score,
                    "evaluations": [{**view, "valid_pixel_fraction": 0.93}],
                }
            },
        ]:
            put_json(name, {**report, **changed})
            with self.assertRaises(ValueError):
                archive_record(self.study, row, quality, partial=False)

    def test_portable_page_escapes_metadata_and_limits_external_links(self):
        path = self.study / "comparison.html"
        record = {"schema": 1, "value": "</script><untrusted>"}
        render(record, path)
        html = path.read_text()
        self.assertNotIn(record["value"], html)
        self.assertIn(r"\u003c/script>", html)
        self.assertNotIn("__MEASUREMENTS__", html)
        self.assertNotIn('src="https://', html)
        self.assertNotIn("file://", html)
        for url in [
            "http://drive.google.com/file/d/abc",
            "https://drive.google.com.example.org/file/d/abc",
            "javascript:void(0)",
        ]:
            with self.assertRaises(ValueError):
                render(record, path, links={"movie": url})
        self.assertEqual(path.read_text(), html)

    def test_portable_release_rollups_when_present(self):
        path = ROOT / "docs/benchmarks/x4-routes.json"
        if not path.is_file():
            self.skipTest("Final route data still being collected")
        data = json.loads(path.read_text())
        self.assertFalse(data["partial"])
        self.assertEqual({d["clip"] for d in data["routes"]}, {"043", "166"})
        # Measured counts, after removing the time shared by adjacent models.
        counts = {
            "043": (2568, 23700, 1980, 1192),
            "166": (3599, 33220, 2770, 1667),
        }
        for route in data["routes"]:
            self.assertTrue(route["complete"])
            self.assertEqual(len(route["sections"]), route["source"]["count"])
            summary = route["summary"]
            distinct = summary["distinct"]
            self.assertEqual(
                tuple(
                    distinct[k]
                    for k in (
                        "captures",
                        "train_views",
                        "withheld_views",
                        "scored_views",
                    )
                ),
                counts[route["clip"]],
            )
            self.assertEqual(summary["registered_captures"], distinct["captures"])
            self.assertGreater(summary["wall_seconds"], summary["active_seconds"])
            self.assertEqual(
                summary["total_views"],
                summary["train_views"] + summary["withheld_views"],
            )
            self.assertEqual(
                route["summary"]["scored_views"], 80 * route["source"]["count"]
            )
            if route["clip"] == "166":
                self.assertEqual(
                    sum(v["mapping_device"] == "cpu+cuda" for v in route["sections"]),
                    22,
                )
                self.assertEqual(
                    sum(bool(v["cuda_stereo_pairs"]) for v in route["sections"]), 22
                )
            else:
                self.assertEqual(summary["archive"]["sections"], 17)
                for row in route["sections"]:
                    for key in ("final_psnr", "final_ssim"):
                        self.assertGreater(
                            row["archive"]["metrics"][key], row["metrics"][key]
                        )
        self.assertEqual(len(data["paired"]), 6)
        prep = data["preparation_trial"]
        self.assertEqual((prep["baseline"], prep["auto"]), (461.005, 416.974))
        self.assertEqual(
            (prep["identical_images"], prep["identical_masks"]), (1890, 1890)
        )
        self.assertEqual(prep["cuda_pairs"], 753)
        self.assertLess(prep["comparison"]["rotation_p95_deg"], 0.013)
        self.assertEqual(
            {v["window"] for v in data["saved_alignment"]}, {"000", "001", "021"}
        )
        for measured in data["saved_alignment"]:
            self.assertLess(measured["rotation_p95_deg"], 0.3)
        self.assertEqual(
            {s["mode"]: s["passed"] for s in data["solvers"] if s["window"] == "021"},
            {"ba": True, "consensus": False},
        )
        self.assertEqual(
            {(v["clip"], v["section"]) for v in data["paired"] if v["section"]},
            {("043", 8), ("166", 11)},
        )
        for key in ["/Users/", "/content/", "https://", "data:image", "GPU-"]:
            self.assertNotIn(key, path.read_text())


if __name__ == "__main__":
    unittest.main()
