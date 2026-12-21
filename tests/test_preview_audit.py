"""Test independent movie validation with actual decoded frames and synthetic boxes."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from preview_audit import inspect, samples


class PreviewAuditTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.movie = self.out / "film.avi"
        stream = cv2.VideoWriter(str(self.movie), cv2.VideoWriter_fourcc(*"MJPG"), 24, (128, 80))
        self.assertTrue(stream.isOpened())
        for i in range(9):
            frame = np.full((80, 128, 3), i * 23, "u1")
            stream.write(frame)
        stream.release()

    @staticmethod
    def empty(batch):
        return np.zeros((len(batch), 8400, 6), "f4")

    def test_letterbox_retains_complete_landscape_or_portrait(self):
        for h, w in [(72, 128), (128, 72)]:
            im = np.full((h, w, 3), [1, 2, 3], "u1")
            inputs, layout = samples(im, True)
            self.assertEqual(layout[0], (0, 0, 128))
            np.testing.assert_array_equal(inputs[0, 0, 0], [3, 2, 1])
            np.testing.assert_array_equal(inputs[0, h * 5 - 1, w * 5 - 1], [3, 2, 1])
            np.testing.assert_array_equal(inputs[0, -1, -1], [114, 114, 114])
            self.assertGreater(len(layout), 1)

    def test_every_frame_and_tiled_endpoints(self):
        report = inspect(self.movie, 9, self.out, self.empty)
        self.assertEqual((report["inspected"], report["tiled"]), (9, 3))
        self.assertEqual(report["flagged"], 0)
        self.assertEqual(report["withBody"], 0)

    def test_truncation_and_frame_overrun_are_not_accepted(self):
        for length in (7, 11):
            with self.assertRaises(ValueError):
                inspect(self.movie, length, self.out, self.empty)

    def test_uncorroborated_detection_remains_in_report(self):
        def hit(batch):
            scores = self.empty(batch)
            scores[0, 30, :] = [1, 1, 1, 2, 0.95, 0.92]
            return scores

        def corroborate(args, **kw):
            return "\n".join('{"bodies":0,"poses":0,"rectangles":0}' for _ in args[1:])

        with (
            patch("preview_audit.subprocess.run"),
            patch("preview_audit.subprocess.check_output", side_effect=corroborate),
        ):
            report = inspect(self.movie, 9, self.out, hit)
        self.assertEqual(report["flagged"], 3)
        self.assertEqual(report["withBody"], 0)
        self.assertEqual([r["frame"] for r in report["observations"]], [1, 5, 9])
