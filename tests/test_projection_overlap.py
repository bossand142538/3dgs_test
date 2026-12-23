"""Preprojecting X4 images cannot change pixels, masks, or selected geometry."""

import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/colab"))
import gpu_prepare_projection as projection


class ProjectionOverlapTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cache = self.root / "cache"
        self.lenses = [[500, 500, 800, 800, 0.01, 0, 0, 0]] * 2
        self.ids = [7, 8, 9]
        rng = np.random.default_rng(444)
        for lens in "ab":
            for kind in ("moving", "raw"):
                (self.root / kind / lens).mkdir(parents=True)
            for i in self.ids:
                rgb = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
                mask = np.zeros((800, 800), dtype=np.uint8)
                mask[300:580, 150:520] = 255
                self.assertTrue(
                    cv2.imwrite(str(self.root / "raw" / lens / f"{i:04d}.jpg"), rgb)
                )
                self.assertTrue(
                    cv2.imwrite(str(self.root / "moving" / lens / f"{i:04d}.png"), mask)
                )
        self.trace, self.report = {}, []

    def job(self):
        return projection.overlap(
            self.root,
            self.cache,
            self.ids,
            self.lenses,
            64,
            48,
            mode="cpu",
            report=self.report,
            trace=self.trace,
        )

    @patch.object(projection, "project_tracks")
    def test_two_components_share_preparation_but_only_receive_registered_images(
        self, tracks
    ):
        tracks.return_value = (45, 20)
        seen = []
        with self.job() as project:
            for i, ids in enumerate(({7, 9}, {8, 9})):
                out = self.root / str(i)
                seen.append(out)
                result = project(self.root, out, "model", ids, self.lenses, 64, 48)
                tracks.assert_called_with(out, "model", ids, 48)
                self.assertEqual(result, (45, 20))
                other = self.root / f"direct{i}"
                projection.render_images(
                    self.root, other, ids, self.lenses, 64, 48, mode="cpu", report=[]
                )

                def contents(folder):
                    return {
                        p.relative_to(folder): p.read_bytes()
                        for p in folder.glob("*/*/*")
                    }

                self.assertEqual(len(contents(out)), 40)
                self.assertEqual(contents(out), contents(other))
        self.assertEqual(len(self.report), 2)
        self.assertEqual(self.trace["captures"], 3)
        self.assertAlmostEqual(
            self.trace["overlapped_seconds"] + self.trace["wait_seconds"],
            self.trace["image_seconds"],
            delta=0.0011,
        )
        self.assertFalse(list(seen[0].glob("images/*/*00008*")))

    def test_cleanup_waits_for_worker_even_if_matching_raises(self):
        done = Event()

        def complete(*a, **kw):
            self.assertTrue(self.root.exists())
            done.set()

        with (
            patch.object(projection, "render_images", side_effect=complete),
            self.assertRaisesRegex(RuntimeError, "matching"),
            self.job(),
        ):
            raise RuntimeError("matching failed")
        self.assertTrue(done.is_set())

    def test_missing_frame_never_looks_like_published_result(self):
        with (
            patch.object(
                projection, "render_images", side_effect=OSError("broken image")
            ),
            self.assertRaisesRegex(OSError, "broken image"),
            self.job() as project,
        ):
            project(self.root, self.root / "bad", "model", {7}, self.lenses, 64, 48)
        self.assertFalse((self.root / "bad").exists())

    @patch.dict(os.environ, SPLAT_EARLY_PROJECTION="auto")
    @patch.object(projection, "memory_headroom", return_value=12 * 2**30)
    @patch.object(projection.shutil, "disk_usage")
    def test_auto_requires_measured_profile_and_memory(self, disk, headroom):
        disk.return_value.free = 4 * 2**30
        opts = {
            "work": self.root,
            "hardware": "NVIDIA A100-SXM4-40GB, GPU-abc, 555, 40960 MiB",
            "threads": 10,
            "mode": "auto",
            "captures": 104,
            "side": 704,
        }
        self.assertTrue(projection.concurrent_enabled(**opts))
        for change in [
            {"hardware": None},
            {"hardware": "NVIDIA L4"},
            {"hardware": opts["hardware"] + "\nNVIDIA L4"},
            {"threads": 6},
            {"side": 960},
            {"captures": 40},
            {"captures": 189},
            {"mode": "cpu"},
        ]:
            with self.subTest(**change):
                self.assertFalse(projection.concurrent_enabled(**(opts | change)))
        disk.return_value.free -= 1
        self.assertFalse(projection.concurrent_enabled(**opts))
        disk.side_effect = OSError("no volume info")
        self.assertFalse(projection.concurrent_enabled(**opts))
        headroom.return_value -= 1
        disk.reset_mock()
        self.assertFalse(projection.concurrent_enabled(**opts))
        disk.assert_not_called()

    def test_manual_override_and_typo(self):
        for mode, expected in [("off", False), ("on", True), ("auto", False)]:
            with patch.dict(os.environ, SPLAT_EARLY_PROJECTION=mode):
                self.assertEqual(
                    projection.concurrent_enabled(self.root, "Untested", 2, "cpu"),
                    expected,
                )
        with (
            patch.dict(os.environ, SPLAT_EARLY_PROJECTION="yes"),
            self.assertRaises(ValueError),
        ):
            projection.concurrent_enabled(self.root, "Untested", 2, "cpu")


if __name__ == "__main__":
    unittest.main()
