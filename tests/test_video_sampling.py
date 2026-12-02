"""Exercise the actual FFmpeg selection used by both Studio upload paths."""
from pathlib import Path
import subprocess
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from video_sampling import sampling_plan


class VideoSamplingTest(unittest.TestCase):
    def test_sparse_dense_and_missing_frame_counts(self):
        for total, requested, known in [(30, 8, True), (30, 80, True), (300, 240, True),
                                        (90, 19, False), (30, 80, False)]:
            with self.subTest(total=total, requested=requested, known=known):
                stream = {"avg_frame_rate": "30/1"}
                if known:
                    stream["nb_frames"] = str(total)
                duration = total / 30
                selection, limit, _ = sampling_plan(stream, duration, requested)
                output = subprocess.check_output([
                    "ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                    f"testsrc2=size=32x32:rate=30:duration={duration}", "-vf", selection,
                    "-fps_mode", "vfr", "-frames:v", str(limit), "-f", "framehash", "-",
                ], text=True)
                pts = [int(row.split(",")[2]) for row in output.splitlines() if not row.startswith("#")]
                self.assertEqual(len(pts), min(total, requested))
                self.assertEqual(len(pts), len(set(pts)))
                self.assertEqual(pts[0], 0)
                if known:
                    self.assertEqual(pts[-1], total - 1)
