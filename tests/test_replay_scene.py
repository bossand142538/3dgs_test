"""The replay verifier must compare to independent original frame indices."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from removal_proof import FIELDS, NAME
from replay_scene import compare_initialization, physical_exposures


class ReplaySceneTest(unittest.TestCase):
    def test_seed_comparison_checks_every_float_and_ignores_diagnostic_roundoff(self):
        a, b = self.work, self.root / "repeat"
        b.mkdir()
        params = {key: np.zeros((1, 3, 1), "f4") for key in FIELDS}
        params.update(active_sh_degree=3, max_sh_degree=3, color_mode=np.array("sh"))
        for i, folder in enumerate((a, b)):
            summary = json.dumps(dict(input=2, added=1, total=3, fraction=0.5 + i * 1.0e-8))
            (folder / "summary.json").write_text(summary)
            np.savez(folder / NAME, **params, summary_json=summary)
        self.assertEqual(compare_initialization(a, b), 3)
        for key in FIELDS:
            with self.subTest(field=key), self.assertRaisesRegex(ValueError, key):
                changed = params[key].copy()
                changed[0, 1, 0] = -0.0
                np.savez(b / NAME, **{**params, key: changed})
                compare_initialization(a, b)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.work = self.root / "work"
        self.work.mkdir()
        self.sample = dict(
            clock="decoded",
            selected=2,
            sourceFrames=[2, 17],
            indices=[1, 4],
            times=[0.1, 1.6],
            startTime=0.0,
        )
        (self.work / "timings.json").write_text(json.dumps(dict(mode="ultra")))

    def fake_decoder(self, command, check):
        self.assertTrue(check)
        filters = [command[i + 1] for i, arg in enumerate(command) if arg == "-vf"]
        self.assertEqual(len(filters), 2 if self.sample.get("paired") else 1)
        for f in filters:
            self.assertIn("eq(n,1)", f)
            self.assertIn("eq(n,16)", f)
        for path in command:
            if isinstance(path, Path) and path.name.endswith(".jpg"):
                parent = path.parent
                (parent / "clock").write_text("1 1 1/10\n16 16 1/10\n")
                for index in [1, 2]:
                    (parent / f"{index:06d}.jpg").write_bytes(f"{parent.name}-{index}".encode())

    def run_check(self):
        (self.work / "sampling.json").write_text(json.dumps(self.sample))
        with (
            patch("replay_scene.subprocess.run", side_effect=self.fake_decoder),
            patch("replay_scene.record_times", return_value=[]),
            tempfile.TemporaryDirectory(dir=self.root) as folder,
        ):
            return physical_exposures(self.work, self.root / "source.mp4", Path(folder))

    def test_perspective_selected_names_and_mismatch(self):
        frames = self.work / "frames"
        frames.mkdir()
        (frames / "frame_00001.jpg").write_bytes(b"perspective-1")
        (frames / "frame_00004.jpg").write_bytes(b"perspective-2")
        self.assertEqual(self.run_check(), 2)
        (frames / "frame_00004.jpg").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "exposure"):
            self.run_check()
        self.assertEqual((frames / "frame_00004.jpg").read_bytes(), b"changed")

    def test_dual_lens_uses_paired_counters_and_rejects_clock_shift(self):
        self.sample["paired"] = True
        for label in "ab":
            frames = self.work / "raw" / label
            frames.mkdir(parents=True)
            for i in [1, 2]:
                (frames / f"{i:04d}.jpg").write_bytes(f"{label}-{i}".encode())
        self.assertEqual(self.run_check(), 4)
        self.sample["times"][1] += 0.002
        with self.assertRaisesRegex(ValueError, "time mismatch"):
            self.run_check()
        self.sample["clock"] = "nominal"
        with self.assertRaisesRegex(ValueError, "timestamps"):
            self.run_check()
