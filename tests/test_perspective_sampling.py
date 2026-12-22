"""Adaptive camera sampling must keep original times and explicit frame settings."""

import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from perspective_sampling import capture, prefer_denser, spacing


def sample(count, delta, skip=1):
    return {
        "sampled": count * skip,
        "selected": count,
        "clock": "decoded",
        "indices": [i * skip + 1 for i in range(count)],
        "times": [20 * i / (count - 1) for i in range(count)],
        "motion": [0] + [delta] * (count * skip - 1),
    }


class SamplingTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.work = Path(directory.name)
        self.first = sample(80, 10, skip=2)
        self.second = sample(150, 5)
        self.probe = {
            "streams": [{"avg_frame_rate": "30/1", "nb_frames": "600"}],
            "format": {"duration": 20},
        }
        self.calls = []

    def run_decoder(self, log, interpreter, unbuffered, script, source, dest, *args):
        self.calls.append((log, args))
        folder = dest / "frames"
        folder.mkdir()
        report = self.first if len(self.calls) == 1 else self.second
        if not report:
            raise subprocess.CalledProcessError(1, "ffmpeg")
        (folder / "image").write_text(str(report["selected"]))
        (dest / "sampling.json").write_text(json.dumps(report))

    def select(self, mode="preview", **kwargs):
        data, fps = capture("source", self.work, mode, self.probe, self.run_decoder, **kwargs)
        self.assertEqual(data, json.loads((self.work / "sampling.json").read_text()))
        self.assertEqual((self.work / "frames/image").read_text(), str(data["selected"]))
        self.assertFalse(list(self.work.glob("motion-*")))
        return data, fps

    def test_motion_accumulates_over_skipped_frames(self):
        self.assertAlmostEqual(spacing(self.first), 20 / 224)
        self.assertAlmostEqual(spacing(self.second), 5 / 224)
        for x in ({"clock": "estimated"}, {"indices": [2] * 80}, {"motion": [float("nan")] * 160}):
            self.assertIsNone(spacing(dict(self.first, **x)))
        self.assertIsNone(spacing(sample(47, 18)))

    def test_motion_requires_a_denser_and_more_continuous_real_sequence(self):
        self.assertTrue(prefer_denser(self.first, self.second, 4))
        for rejected in (
            sample(70, 2),
            sample(99, 11, skip=2),
            dict(self.second, clock="estimated"),
            dict(self.second, times=list(range(150, 0, -1))),
            dict(self.second, times=[t / 2 for t in self.second["times"]]),
            dict(self.second, times=[t + 3 for t in self.second["times"]]),
        ):
            self.assertFalse(prefer_denser(self.first, rejected, 4))

    def test_preview_uses_faster_cadence_before_camera_reconstruction(self):
        data, fps = self.select()
        self.assertEqual((data["selected"], fps), (150, 8))
        self.assertEqual(data["motionSampling"]["initialSelected"], 80)
        self.assertEqual(data["motionSampling"]["edge"], 1920)
        self.assertEqual([cmd[0] for cmd in self.calls], ["extract.log", "extract-motion.log"])
        self.assertEqual(self.calls[1][1][-4:], ("--edge", "1920", "--max-frames", "448"))

    def test_ordinary_motion_and_an_isolated_bad_frame_do_not_trigger_extra_decoding(self):
        self.first = sample(80, 1)
        self.first["motion"][44] = 100
        self.assertEqual(self.select(), (self.first, 4))
        self.assertEqual(len(self.calls), 1)

    def test_retry_failure_keeps_original_images_and_sample_clock(self):
        self.second = None
        self.assertEqual(self.select("surface"), (self.first, 5))
        self.assertEqual(len(self.calls), 2)

    def test_worse_spacing_keeps_initial_sampling(self):
        self.second = sample(110, 12, skip=2)
        self.assertEqual(self.select(), (self.first, 4))
        self.assertEqual(len(self.calls), 2)

    def test_explicit_rate_even_when_equal_to_default(self):
        self.assertEqual(self.select(frame_rate=4), (self.first, 4))
        self.assertEqual(len(self.calls), 1)

    def test_fixed_capture_count_is_never_overridden(self):
        self.select(frame_count=80)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.calls[0][1][-2:], ("--max-frames", "80"))

    def test_detailed_uses_original_capture_settings(self):
        self.assertEqual(self.select("detail"), (self.first, 8))
        self.assertEqual(len(self.calls), 1)

    def test_no_denser_rate_available_in_source(self):
        self.probe["streams"][0]["avg_frame_rate"] = "3/1"
        self.first = sample(64, 18)
        self.assertEqual(self.select(), (self.first, 3))
        self.assertEqual(len(self.calls), 1)
