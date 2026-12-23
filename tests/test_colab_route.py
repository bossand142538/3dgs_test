"""Exercise the restart, transfer, holdout and clock contracts with small local files."""

import copy
import json
import shutil
import subprocess
import sys
import unittest
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts/colab"), str(ROOT / "scripts")]
from large_job import digest, put_json
from route_finish import finish, intervals, movie, occupied_seconds, summarize
from route_prepare import end_hash, extract_block, source_digest, stat_key, windows
from route_rescore import check_holdout, relative_path
from route_train import section_clock, train_section
from studio_worker import make_plan, run_route
from train_data import View, flight


def section(label, window, indices, score):
    return {
        "id": label,
        "index": window,
        "source_sha256": "hash",
        "core_indices": indices,
        "core_range": [indices[0], indices[-1]],
        "preview_range": [0, 1],
        "gaussians": 120,
        "metrics": {"final_psnr": score, "final_ssim": 0.75},
        "ready": {"started": 1, "finished": 7},
        "trained": {"started": 6, "finished": 12},
        "published": 42,
        "processing": {
            "counts": {
                "scoredViews": 5,
                "withheldViews": 10,
                "trainViews": 20,
                "totalViews": 30,
            },
            "stages": [
                {"id": "mapping", "seconds": 4},
                {"id": "train", "seconds": 6},
                {"id": "save_model", "seconds": 0.45},
            ],
        },
    }


class RouteTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)
        self.work = self.path / "scratch"
        self.drive = self.path / "drive"
        self.work.mkdir()
        self.drive.mkdir()
        self.source = {
            "source": "VID_043.insv",
            "source_sha256": "hash",
            "duration_seconds": 1.0,
            "fps": 2,
            "windows": [[0, 1, 2, 1, 2]],
            "count": 1,
        }

    def test_clock_grid_covers_both_native_rates(self):
        for frames, count, captures in [(38479, 17, 2568), (53920, 23, 3599)]:
            stream = {"avg_frame_rate": "30000/1001", "nb_frames": str(frames)}
            rows = windows(stream)
            self.assertEqual(len(rows), count)
            self.assertEqual(rows[-1][2], captures)
            self.assertEqual(
                [j for _, a, b, _, _ in rows for j in range(a, b + 1)],
                list(range(1, captures + 1)),
            )
            for i, a, b, lo, hi in rows:
                self.assertEqual(lo, max(1, a - 16))
                self.assertEqual(hi, min(captures, b + 16))
                if i:
                    self.assertEqual(
                        len(
                            set(range(lo, hi + 1))
                            & set(range(rows[i - 1][3], rows[i - 1][4] + 1))
                        ),
                        32,
                    )
        with self.assertRaises(ValueError):
            windows({"avg_frame_rate": "0", "nb_frames": "0"})

    def test_registered_frame_clock_removes_duplicate_preview_intervals(self):
        views = []
        for i in range(8):
            m = np.eye(4)
            m[0, 3] = -i
            views.append(View(i, f"a_mid/frame_{i + 1:05d}.jpg", m, np.eye(3)))
        times = {str(i + 1): 0.03 + i * 0.5 for i in range(8)}
        left = flight(views, 2, timestamps=times, time_range=[0, 2])[0]
        right = flight(views, 2, timestamps=times, time_range=[2, 4])[0]
        whole = flight(views, 2, timestamps=times, time_range=[0, 4])[0]
        self.assertEqual(len(whole), 96)
        np.testing.assert_allclose(np.concatenate([left, right]), whole)
        self.assertGreater(-right[0, 0, 3], -left[-1, 0, 3])

    def test_reuse_requires_same_file_state(self):
        src = self.path / "recording.insv"
        src.write_bytes(b"0000" + b"x" * (2**20))
        fingerprint = end_hash(src)
        original = digest(src)
        put_json(self.work / "source-stat.json", stat_key(src))
        put_json(
            self.work / "source.json",
            {
                "source": src.name,
                "source_sha256": original,
                "tail_sha256": fingerprint,
                "input_bytes": src.stat().st_size,
            },
        )
        with patch(
            "route_prepare.digest", side_effect=AssertionError("redundant scan")
        ):
            self.assertEqual(source_digest(src, self.work, fingerprint), original)
        src.write_bytes(b"1111" + b"x" * (2**20))
        self.assertEqual(end_hash(src), fingerprint)
        self.assertNotEqual(source_digest(src, self.work, fingerprint), original)

    def test_disallow_wrong_window_and_escaping_paths(self):
        archive = self.path / "temp.zip"
        for path in ("blocks/001/oops", "blocks/000/../../../oops", "/blocks/000/oops"):
            with zipfile.ZipFile(archive, "w") as output:
                output.writestr(path, b"data")
            with self.assertRaises(ValueError):
                extract_block(archive, self.work, "000")
        self.assertFalse((self.path / "oops").exists())
        with self.assertRaises(ValueError):
            relative_path(self.work, "../oops")

    def test_rescoring_requires_consistent_exclusions(self):
        a = {"holdout_capture_indices": [7, 20], "withheld": ["a", "b", "c"]}
        b = {"holdout_capture_indices": [7, 20], "scored": ["a", "c"]}
        check_holdout(a, b)
        with self.assertRaises(ValueError):
            check_holdout(a, dict(b, scored=["a", "d"]))
        with self.assertRaises(ValueError):
            check_holdout(a, dict(b, holdout_capture_indices=[7, 12]))

    def test_timing_includes_real_overhead_and_does_not_sum_parallel_work(self):
        prep = {
            "stage_seconds": {
                "decode_and_sharp_selection": 4,
                "decode": 2,
                "sharp_selection": 2,
            },
            "prepare_elapsed": 4,
            "reused_calibration": False,
        }
        result = {
            "training_seconds": 3.5,
            "render_seconds": 1.5,
            "evaluate_seconds": 0.5,
        }
        clock = section_clock(
            prep, result, {"started": 12, "finished": 18}, {"viewer": 1.2}, 1.2
        )
        self.assertEqual(clock["stage_seconds"]["process_overhead"], 0.5)
        self.assertNotIn("decode_and_sharp_selection", clock["stage_seconds"])
        self.assertEqual(clock["elapsed_seconds"], 11.2)
        self.assertEqual(
            occupied_seconds([(4, 7), (1, 5), (2, 3), (4, 7), (10, 13)]), 9
        )
        with self.assertRaises(ValueError):
            occupied_seconds([(10, 3)])
        self.assertEqual(
            occupied_seconds(intervals(section("000", 0, [1, 2], 26))), 11.45
        )

    def test_counts_disjoint_core_and_multiple_components_per_window(self):
        a = section("000", 0, [1], 25)
        b = section("000-1", 0, [2], 20)
        a["processing"]["counts"]["scoredViews"] = 10
        summary = summarize(self.source, [a, b])
        self.assertEqual(summary["registered_captures"], 2)
        self.assertEqual(summary["train_views"], 40)
        self.assertEqual(summary["stage_seconds"]["mapping"], 4)
        self.assertEqual(summary["stage_seconds"]["train"], 12)
        self.assertAlmostEqual(summary["metrics"]["final_psnr"], 70 / 3)
        self.assertEqual(summarize(self.source, [a])["missing_indices"], [2])
        for bad in [
            dict(b, core_indices=[1]),
            dict(b, index=1),
            dict(b, source_sha256="other"),
            dict(b, id="../../outside"),
            dict(b, metrics={"final_psnr": float("nan")}),
        ]:
            with self.assertRaises(ValueError):
                summarize(self.source, [a, bad])
        other = copy.deepcopy(b)
        other["processing"]["counts"]["scoredViews"] = 11
        with self.assertRaises(ValueError):
            summarize(self.source, [a, other])

    def test_model_cannot_resume_with_different_recipe_or_test_views(self):
        folder = self.work / "000"
        args = SimpleNamespace(size=960, steps=100, distant=False)
        put_json(folder / "trained.json", {"started": 1, "finished": 2})
        report = {
            "size": 960,
            "steps": 100,
            "gaussian_count": 5,
            "train_views": 10,
            "scene_sha256": "same",
            "evaluations": [{"name": "view", "capture": 7}],
            "scored_views": 1,
            "metrics": {"final_ssim": 0.8},
        }
        split = {
            "scene_sha256": "same",
            "scored": ["view"],
            "withheld": ["view"],
            "holdout_capture_indices": [7],
        }
        put_json(folder / "result/quality.json", report)
        put_json(folder / "result/split.json", split)
        self.assertEqual(train_section(folder, args, 2)[0], report)
        args.distant = True
        with self.assertRaises(ValueError):
            train_section(folder, args, 2)
        args.distant = False
        put_json(folder / "result/split.json", dict(split, scored=["other"]))
        with self.assertRaises(ValueError):
            train_section(folder, args, 2)

    def test_worker_reserves_all_captures_and_propagates_subprocess_failure(self):
        stream = {"avg_frame_rate": "30000/1001", "duration": "121.30"}
        info = {"streams": [stream, stream]}
        plan = make_plan(info, "route")
        self.assertEqual((plan.limit, plan.fps, plan.view_size), (243, 2, 960))
        for override in ({"start": 1}, {"duration": 12}, {"fps": 0.5}):
            with self.assertRaises(ValueError):
                make_plan(info, "route", **override)
        with self.assertRaises(ValueError):
            make_plan({"streams": [stream]}, "route")
        workers = [
            SimpleNamespace(args=["prepare"], returncode=5, poll=lambda: 5),
            SimpleNamespace(pid=277, wait=lambda timeout: 0),
        ]
        with (
            patch("studio_worker.subprocess.Popen", side_effect=workers) as start,
            patch("studio_worker.os.killpg") as stop,
        ):
            with self.assertRaises(subprocess.CalledProcessError):
                run_route(self.path / "source.insv", self.work, self.drive, plan, 0)
            self.assertIn("--reserved", start.call_args_list[0].args[0])
            self.assertEqual(stop.call_args.args[0], 277)
            self.assertTrue(
                all(call.kwargs["start_new_session"] for call in start.call_args_list)
            )

    @unittest.skipUnless(
        shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires ffmpeg"
    )
    def test_checked_movie_report_and_integrity_failure(self):
        clip = self.work / "test.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=s=128x96:r=24:d=0.5",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                clip,
            ],
            check=True,
        )
        row = section("000", 0, [1, 2], 25)
        for root in (self.drive, self.work):
            put_json(root / "source.json", self.source)
        put_json(self.work / "ready/000.json", {"ids": ["000"]})
        target = self.drive / "sections/000"
        put_json(target / "quality.json", {"preview": {"frames": 24}})
        meta = movie([(clip, 12), (clip, 12)], target / "preview.mp4")
        self.assertEqual(int(meta["nb_read_packets"]), 24)
        row["files"] = {
            file.name: {"size": file.stat().st_size, "sha256": digest(file)}
            for file in target.iterdir()
        }
        put_json(target / "verified.json", row)
        out = finish(
            self.work,
            self.drive,
            started=0,
            setup_seconds=1,
            input_seconds=2,
            verify=True,
        )
        self.assertEqual(
            json.loads((self.drive / "status.json").read_text())["state"], "complete"
        )
        self.assertTrue((self.drive / "index.html").is_file())
        self.assertEqual(int(out["summary"]["movie"]["nb_read_packets"]), 24)
        bad = target / "preview.mp4"
        bad.write_bytes(bytes(bad.stat().st_size))
        with self.assertRaisesRegex(ValueError, "Integrity check"):
            finish(self.work, self.drive, verify=True)


if __name__ == "__main__":
    unittest.main()
