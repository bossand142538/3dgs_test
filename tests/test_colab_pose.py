"""Verify pose solver policy, measured device logs and independent numerical tests."""

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts/colab"), str(ROOT / "scripts")]
from gpu_pose_policy import choose, measured
from gpu_prepare_solver import audit_global
from gpu_train_path import boxes
from processing_summary import colab_processing


class PoseTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
    def test_cuda_math_with_cpu_double_precision(self):
        subprocess.run(
            [sys.executable, str(ROOT / "tests/colab_pose_smoke.py")],
            cwd=ROOT,
            check=True,
            timeout=120,
        )

    def test_path_boxes_cover_interiors_and_endpoints(self):
        rng = np.random.default_rng(8001)
        segments = rng.standard_normal((49, 2, 3)).astype(np.float32)
        for n in (1, 4, 8, 100):
            bounds = boxes(segments, n)
            for i, (a, b) in enumerate(segments):
                bound = bounds[i // n]
                samples = a + (b - a) * np.linspace(0, 1, 31)[:, None]
                self.assertTrue(np.all(bound[:3] <= samples))
                self.assertTrue(np.all(bound[3:] >= samples))
        with self.assertRaises(ValueError):
            boxes(segments[:0])
        with self.assertRaises(ValueError):
            boxes(np.full((1, 2, 3), np.inf))

    @patch.dict(os.environ, {}, clear=True)
    def test_prefer_measured_quality_to_speed(self):
        def trial(speed, passed):
            return {"speedup": speed, "passed": True, "comparison": {"passed": passed}}

        probe = {
            "hardware": "test CUDA",
            "pycolmap": "4.2.1",
            "trials": [{"method": "native", "frames": 170}],
            "variants": {
                "joint": trial(3.1, False),
                "cuda": trial(1.5, True),
                "ba": trial(1.55, True),
                "mixed": trial(1.01, True),
            },
        }
        self.assertEqual(measured(probe, "test CUDA", "4.2.1", 180), "ba")
        self.assertIsNone(
            measured(dict(probe, complete=False), "test CUDA", "4.2.1", 180)
        )
        self.assertIsNone(measured(probe, "other", "4.2.1", 180))
        self.assertIsNone(measured(probe, "test CUDA", "4.2.2", 180))
        self.assertIsNone(measured(probe, "test CUDA", "4.2.1", 54))
        with tempfile.TemporaryDirectory() as tmp:
            profile = Path(tmp) / "sample.json"
            profile.write_text(json.dumps(probe))
            os.environ["SPLAT_POSE_PROFILE"] = str(profile)
            self.assertEqual(choose("test CUDA, driver 1", "4.2.1", 180), "ba")
            os.environ["SPLAT_POSE_BACKEND"] = "native"
            self.assertEqual(choose("test CUDA", "4.2.1", 180), "native")

    @patch.dict(os.environ, {}, clear=True)
    def test_small_calibrated_windows_and_untested_hardware(self):
        card = "NVIDIA A100-SXM4-40GB"
        self.assertEqual(choose(card, "4.2.1", 104), "joint")
        self.assertEqual(choose(card, "4.2.1", 172), "ba")
        self.assertEqual(choose(card, "4.2.1", 189), "ba")
        self.assertEqual(choose(card, "4.2.1", 42), "native")
        self.assertEqual(choose(card, "4.3.0", 104), "native")
        self.assertEqual(choose("NVIDIA L4", "4.2.1", 104), "native")
        self.assertEqual(choose(None, "4.2.1", 104), "native")
        os.environ["SPLAT_POSE_BACKEND"] = "cuda"
        self.assertEqual(choose(card, "4.2.1", 260), "native")
        self.assertEqual(choose(card, "4.2.1", 180), "cuda")
        os.environ["SPLAT_POSE_BACKEND"] = "unknown"
        with self.assertRaises(ValueError):
            choose(card, "4.2.1", 180)

    @unittest.skipUnless(importlib.util.find_spec("pycolmap"), "requires PyCOLMAP")
    def test_repeats_do_not_mask_an_unreliable_solution(self):
        from gpu_pose_probe import trial_verdict

        tests = [
            {"method": "native", "seconds": 100},
            {"method": "consensus", "seconds": 20, "comparison": {"passed": False}},
            {"method": "consensus", "seconds": 30, "comparison": {"passed": True}},
        ]
        result = trial_verdict(tests, "consensus")
        self.assertFalse(result["passed"])
        self.assertEqual(result["repeats"], 2)
        self.assertEqual(result["speedup"], 4.0)
        tests[1]["comparison"]["passed"] = True
        self.assertTrue(trial_verdict(tests, "consensus")["passed"])
        tests[1]["seconds"] = 200
        self.assertFalse(trial_verdict(tests, "consensus")["passed"])

    @unittest.skipUnless(importlib.util.find_spec("pycolmap"), "requires PyCOLMAP")
    def test_native_model_reuse_checks_geometry_and_checksums(self):
        import pycolmap as pc
        from gpu_pose_probe import details, model_files, read_native_model

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            ref = pc.Reconstruction()
            ref.write(root)
            summary = details(ref)
            with self.assertRaisesRegex(ValueError, "save-native"):
                read_native_model(root, summary)
            summary["model_sha256"] = model_files(root)
            _, actual = read_native_model(root, summary)
            self.assertEqual(actual, summary["model_sha256"])
            with self.assertRaisesRegex(ValueError, "statistics"):
                read_native_model(root, {**summary, "frames": 19})
            (root / "images.bin").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Changed native"):
                read_native_model(root, summary)

    @unittest.skipUnless(importlib.util.find_spec("pycolmap"), "requires PyCOLMAP")
    def test_paired_solves_receive_independent_identical_databases(self):
        import pycolmap as pc
        from gpu_pose_probe import database_digest, trial_database

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = root / "original.db"
            with pc.Database.open(original):
                pass
            expected = database_digest(original)
            for i in range(2):
                target = root / str(i)
                target.mkdir()
                db = trial_database(original, target, expected)
                self.assertEqual(database_digest(db), expected)
                with pc.Database.open(db):
                    pass
                db.write_bytes(b"solver changed its own copy")
                self.assertEqual(database_digest(original), expected)
                with self.assertRaises(FileExistsError):
                    trial_database(original, target, expected)
            original.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "changed before"):
                trial_database(original, root, expected)

    @unittest.skipUnless(importlib.util.find_spec("pycolmap"), "requires PyCOLMAP")
    def test_reused_solve_requires_same_closed_database(self):
        from gpu_pose_probe import database_digest, validate_reference

        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "database.db"
            db.write_bytes(b"matches")
            trial = {"method": "native", "frames": 104}
            report = {
                "hardware": "A100",
                "pycolmap": "4.2.1",
                "threads": 8,
                "database_sha256": database_digest(db),
                "trials": [trial],
            }
            self.assertEqual(validate_reference(report, report), trial)
            for bad in [
                {"hardware": "L4"},
                {"database_sha256": None},
                {"trials": [trial, trial]},
            ]:
                with self.assertRaises(ValueError):
                    validate_reference({**report, **bad}, report)
            db.write_bytes(b"different")
            with self.assertRaisesRegex(ValueError, "database"):
                validate_reference(
                    report, {**report, "database_sha256": database_digest(db)}
                )
            db.with_name("database.db-wal").write_bytes(b"pending")
            with self.assertRaisesRegex(ValueError, "SQLite"):
                database_digest(db)

    def test_only_measured_devices_and_substeps_in_viewer(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "solver.log"
            log.write_text(
                "I20261223 12:12:23 812 global_mapper.cc:584] Global positioning done in 0.234 seconds\n"
            )
            report = audit_global(log)
        self.assertEqual(report["stage_seconds"], {"pose_position": 0.234})
        profile = {
            "sift": {"feature_matching": {"backend": "cuda"}},
            "mapping_runs": [
                {
                    "audit": report,
                    "pose": {
                        "bundle": [{"solves": [{"device": "cuda:0"}]}],
                        "components": [{"adjust_seconds": 0.124}],
                    },
                }
            ],
        }
        prep = {
            "stage_seconds": {"feature_matching": 0.2, "mapping": 1, "stereo": 2},
            "mapping_device": "cpu+cuda",
            "gpu_profile": profile,
            "stereo_matcher": {"device": "cuda", "gpu_pairs": 29},
        }
        view = colab_processing(prep, {})
        self.assertEqual(
            [s["device"] for s in view["stages"]], ["CUDA", "CUDA + CPU", "CUDA + CPU"]
        )
        self.assertEqual(
            view["details"][-1],
            {"id": "pose_adjustment", "seconds": 0.124, "device": "CUDA + CPU"},
        )
        # A cached camera preparation retains its provenance. It should be clear
        # that the current training did not pay the cost of the old pose solve.
        prep.update(reused_calibration=True, stage_seconds={"load_prepared": 0.01})
        view = colab_processing(prep, {})
        self.assertFalse(view["details"])
        self.assertNotIn("device", view["stages"][0])


if __name__ == "__main__":
    unittest.main()
