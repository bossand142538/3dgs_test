"""Different pose coverage may shift the alternating selection/test split."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from common_test_views import common_test_views
from compare_jobs import compare_jobs
from x4.evaluate_cleanup import partition_results


def split(ids):
    return {
        "holdout_capture_indices": ids,
        "withheld": [f"frame_{idx:05d}.jpg" for idx in ids],
        "fully_masked_views": [],
    }


class CommonTestViews(unittest.TestCase):
    def setUp(self):
        self.clock = dict(
            clock="decoded", startTime=0.0, indices=list(range(1, 9)),
            sourceFrames=list(range(1, 17, 2)), times=[i / 8 for i in range(8)],
        )
        self.before = split([1, 2, 3, 5, 7, 8])
        self.after = split([1, 3, 4, 5, 7, 8])

    def test_partition_before_intersection_and_preserve_original_times(self):
        names, evidence = common_test_views(self.before, self.after, self.clock, self.clock)
        self.assertEqual(names, {"frame_00001.jpg", "frame_00007.jpg"})
        self.assertEqual(evidence["times"], [1, 7])
        self.assertEqual(evidence["sourceFrames"], [1, 13])
        self.assertEqual(evidence["seconds"], [0, .75])
        rows = [
            dict(name=n, baseline=dict(psnr=22, ssim=.8), enhanced=dict(psnr=23, ssim=.9))
            for n in names
        ]
        parts = partition_results(rows, evidence["times"], test_only=True)
        self.assertEqual(parts["test"]["times"], [1, 7])
        self.assertEqual(parts["test"]["rgb_views"], 2)
        self.assertEqual(parts["selection"]["times"], [])

    def test_exclude_fully_masked_and_no_replacement_from_selection(self):
        prev = self.before | {"fully_masked_views": ["frame_00001.jpg"]}
        names, evidence = common_test_views(prev, self.after, self.clock, self.clock)
        self.assertEqual(evidence["times"], [7])
        self.assertEqual(names, {"frame_00007.jpg"})
        with self.assertRaisesRegex(ValueError, "No shared"):
            common_test_views(prev, split([1, 7]), self.clock, self.clock)

    def test_fail_closed_without_identical_raw_frame_times(self):
        for update in [
            dict(clock="nominal"), dict(startTime=3),
            dict(indices=[1] * 8), dict(sourceFrames=[5] * 8),
            dict(sourceFrames=list(range(2, 18, 2))),
            dict(times=[i / 7 for i in range(8)]), dict(times=[float("nan")] * 8),
        ]:
            with self.subTest(update=update), self.assertRaises(ValueError):
                common_test_views(self.before, self.after, self.clock | update, self.clock)
        with self.assertRaises(ValueError):
            common_test_views(split([1, 2, 2]), self.after, self.clock, self.clock)

    def test_opt_in_does_not_enable_depth_or_change_default_benchmark(self):
        for args in ({}, dict(rgb_only=True, opacity_audit=True),
                     dict(rgb_only=True, labels=Path("labels"))):
            with self.assertRaises(ValueError):
                compare_jobs(Path("a"), Path("b"), Path("out"), common_test=True, **args)
