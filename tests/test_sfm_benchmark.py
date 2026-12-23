"""Matched X4 input, validation and GPU parity invariants."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from benchmark_sfm import held_out
from sfm_report import matched_timings
from x4.lens_projection import make_maps
from x4.metal_projection import check, pipeline, plan
from x4.pose_solver import solve
from x4.rig_pairs import storage_pairs


class ComparisonTests(unittest.TestCase):
    def test_preview_totals_join_by_repeat_and_method(self):
        data = {
            "preparation": {"seconds": 4},
            "runs": [
                {"method": "a", "repeat": 2, "seconds": 8},
                {"method": "b", "repeat": 3, "seconds": 11},
                {"method": "a", "repeat": 3, "seconds": 2},
            ],
            "photos": {"photos-3": []},
            "training": [
                {
                    "a": {"seconds": {"stereo_seeds": 2, "train_x4": 30}},
                    "b": {"seconds": {"stereo_seeds": 1, "train_x4": 10}},
                }
            ],
            "median": {"a": {}, "b": {}},
        }
        matched_timings(data)
        self.assertEqual(data["median"]["a"], {"trainSeconds": 30})
        data["projection"] = [
            {"backend": "cpu", "seconds": 50},
            {"backend": "metal", "seconds": 3},
            {"backend": "metal", "seconds": 5},
        ]
        matched_timings(data)
        self.assertEqual(data["median"]["a"]["estimatedPreviewSeconds"], 42)
        self.assertEqual(data["median"]["b"]["estimatedPreviewSeconds"], 30)

    def test_split_has_no_training_edges_in_either_direction(self):
        names = [f"frame_{i:05}.jpg" for i in range(1, 105)]
        used = storage_pairs(names)
        pair = ("a/" + names[4], "a/" + names[0])
        used.add(pair)
        pairs = held_out(names, used)
        self.assertEqual(len(pairs), 1083)
        self.assertFalse(used.intersection(pairs))
        self.assertFalse(used.intersection((b, a) for a, b in pairs))

    def test_hybrid_recovers_when_global_produces_no_model(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp) / "trial"

            def invoke(args, **kwargs):
                if args[1] == "mapper":
                    (dest / "fallback/images.bin").touch()

            with (
                patch("x4.pose_solver.subprocess.run", side_effect=invoke),
                patch("x4.pose_solver.pc.Reconstruction"),
            ):
                selected, times = solve("colmap", "db", "images", dest, "hybrid", 12)
                self.assertEqual(selected, dest / "fallback")
                self.assertEqual(set(times), {"global", "fallback"})
                with self.assertRaises(FileExistsError):
                    solve("colmap", "db", "images", dest, "hybrid", 12)
                with self.assertRaises(ValueError):
                    solve("colmap", "db", "images", Path(tmp) / "second", "global", 12)

    def test_metal_exact_for_odd_grids_nonzero_masks_and_borders(self):
        try:
            import mlx.core as mx
        except ImportError:
            self.skipTest("MLX absent")
        if not mx.metal.is_available():
            self.skipTest("Apple GPU absent")
        rng = np.random.default_rng(9)
        maps = make_maps([488, 480, 800, 803, 0.01, 0.003, 0.001, 0.0001], 63, sensor_side=128)
        render = plan(maps, 128)
        photo = rng.integers(0, 256, (128, 128, 3), dtype=np.uint8)
        moving = rng.integers(0, 2, (800, 800), dtype=np.uint8)
        with self.assertRaises(ValueError):
            render(photo, moving[:200])
        with self.assertRaises(ValueError):
            render(photo[:, :127], moving)
        check(render(photo, moving), maps, photo, moving)
        completed = {}
        pipeline(range(8), lambda i: (photo, moving), render, completed.__setitem__, maps)
        self.assertEqual(set(completed), set(range(8)))
        for result in completed.values():
            check(result, maps, photo, moving)
        with self.assertRaisesRegex(ValueError, "pixel check"):
            check((np.zeros_like(result[0]), result[1]), maps, photo, moving)
