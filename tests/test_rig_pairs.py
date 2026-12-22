"""Cross-lens matching scales with the anchor count, keeping short recordings intact."""

import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from x4.rig_pairs import anchors, storage_pairs, rank_pairs, nearby_grid, STEPS
from x4.rig_support import helper_frames


class RigPairs(unittest.TestCase):
    @staticmethod
    def names(n):
        return [f"frame_{i + 1:05d}.jpg" for i in range(n)]

    def test_preserve_entire_original_grid_and_temporal_links_for_short_clips(self):
        for count in (3, 17, 70, 209, 240):
            names = self.names(count)
            original = set()
            for i, a in enumerate(names):
                for k in STEPS:
                    if i + k < len(names):
                        for side in "ab":
                            original.add((side + "/" + a, side + "/" + names[i + k]))
                if i % 5 == 0:
                    for j in range(0, count, 7):
                        if abs(j - i) > 5:
                            original.add(("a/" + a, "b/" + names[j]))
            self.assertEqual(storage_pairs(names), original)

    def test_long_rig_keeps_adjacent_links_and_bounds_work(self):
        names = self.names(5400)
        pairs = storage_pairs(names)
        self.assertLess(len(pairs), 25 * len(names))
        for a, b in zip(names, names[1:]):
            for lens in ("a/", "b/"):
                self.assertIn((lens + a, lens + b), pairs)
        for count in (500, 3000, 50000):
            x, y = anchors(count)
            self.assertLessEqual(max(len(x), len(y)), 1200)
            self.assertLessEqual(len(nearby_grid(x, y)), 16 * len(x))

    def test_retrieval_is_bidirectional_and_never_crosses_simultaneous_lenses(self):
        a, b = anchors(400)
        x = np.zeros((len(a) + len(b), 3), "f4")
        x[1, 0] = x[len(a) + 42, 0] = 1
        x[10, 1] = x[len(a) + 7, 1] = 1
        pairs = rank_pairs(x, np.zeros_like(x), a, b, top=1)
        self.assertIn((1, 42), pairs)
        self.assertNotIn((10, 7), pairs)
        self.assertLessEqual(len(pairs), len(x))
        self.assertTrue(all(abs(a[i] - b[j]) > 5 for i, j in pairs))

    def test_intermediate_exposures_only_at_breaks_with_actual_timestamps(self):
        sample = dict(
            clock="decoded", sourceFrames=list(range(1, 201, 10)), times=[j / 3 for j in range(20)]
        )
        all_times = set(range(1, 21))
        self.assertEqual(helper_frames(sample, all_times), [])
        selected = helper_frames(sample, all_times - {6, 7, 8})
        self.assertEqual(selected, sorted(set(selected)))
        self.assertTrue(set(sample["sourceFrames"]).isdisjoint(selected))
        self.assertTrue(all(30 < k < 92 for k in selected))
        self.assertEqual(len(helper_frames(sample, all_times - {6, 7, 8}, cap=4)), 4)
        self.assertEqual(helper_frames(dict(sample, clock="nominal"), all_times - {8}), [])
        with self.assertRaises(ValueError):
            helper_frames(dict(sample, times=[1] * 20), all_times - {10})


class PoseSupport(unittest.TestCase):
    def test_order_matches_clock_and_does_not_duplicate_original_links(self):
        from x4.rig_support import extra_pairs

        pairs = extra_pairs([1, 10, 20, 3, 5, 8], 3)
        self.assertIn(("a/frame_00001.jpg", "a/frame_00004.jpg"), pairs)
        self.assertIn(("b/frame_00006.jpg", "b/frame_00002.jpg"), pairs)
        self.assertTrue(
            all(max(int(Path(item).stem.split("_")[-1]) for item in pair) > 3 for pair in pairs)
        )
        with self.assertRaises(ValueError):
            extra_pairs([1, 10, 20, 10], 3)

    def test_pose_support_requires_coverage_and_quality_together(self):
        from x4.rig_validation import acceptable

        before = dict(
            captures=50,
            points=10000,
            minSupport=51,
            error=0.82,
            longestGap=8,
            relativePeakSpeed=5.9,
            peakDegreesPerSecond=270.0,
        )
        after = dict(
            captures=57,
            points=12300,
            minSupport=32,
            error=0.8,
            longestGap=1,
            relativePeakSpeed=2.0,
            peakDegreesPerSecond=275.0,
        )
        difference = dict(shared=50, p90Steps=0.2, p90Degrees=0.4)
        self.assertTrue(acceptable(before, after, difference))
        for change in (
            dict(error=0.99),
            dict(error=float("nan")),
            dict(points=7000),
            dict(captures=50),
            dict(relativePeakSpeed=42.0),
            dict(minSupport=4),
            dict(longestGap=10),
            dict(peakDegreesPerSecond=520.0),
        ):
            self.assertFalse(acceptable(before, dict(after, **change), difference))
        for change in (dict(shared=49), dict(p90Steps=12), dict(p90Degrees=9)):
            self.assertFalse(acceptable(before, after, dict(difference, **change)))

    def test_extra_pairs_replay_requires_two_lenses_and_fixed_source_time(self):
        import tempfile
        from x4.rig_support import proof

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for lens in "ab":
                (root / lens).mkdir()
                (root / (lens + ".pts")).write_text("0 0 1/30\n2 2 1/30\n3 3 1/30\n")
                for idx in range(1, 4):
                    (root / lens / f"{idx:04d}.jpg").write_bytes(bytes([idx]))
            record = proof(root, [1, 3, 4], 3840, True)
            self.assertEqual(record["sourceFrames"], [1, 3, 4])
            self.assertTrue(record["paired"])
            self.assertNotEqual(record["framesSHA256"]["a"][0], record["framesSHA256"]["b"][1])
            with self.assertRaises(ValueError):
                proof(root, [1, 2, 4], 3840, True)
            (root / "b.pts").write_text("0 0 1/30\n2 2 1/30\n3 4 1/30\n")
            with self.assertRaises(ValueError):
                proof(root, [1, 3, 4], 3840, True)

    def test_partial_or_complete_stereo_pairs(self):
        from types import SimpleNamespace as Record
        from x4.rig_validation import paired_frames

        a = Record(name="a/frame_00002.jpg", frame_id=20, has_pose=True)
        b = Record(name="b/frame_00002.jpg", frame_id=20, has_pose=True)
        trial = Record(images={1: a, 2: b}, num_reg_frames=lambda: 1)
        self.assertEqual(paired_frames(trial), {2: 20})
        b.has_pose = False
        with self.assertRaises(ValueError):
            paired_frames(trial)
        b.has_pose = True
        b.frame_id = 25
        with self.assertRaises(ValueError):
            paired_frames(trial)

    def test_unseen_edges_exclude_original_and_supplementary_pairs(self):
        from types import SimpleNamespace as Record
        from x4.rig_validation import probe
        from x4.rig_support import extra_pairs

        def model(indices):
            images = {
                str(i) + lens: Record(name=f"{lens}/frame_{i:05d}.jpg", frame_id=i, has_pose=True)
                for i in indices
                for lens in "ab"
            }
            return Record(images=images, num_reg_frames=lambda: len(indices))

        seq = set(range(1, 41))
        old = seq - set(range(10, 21))
        common, additional = probe(model(old), model(seq))
        used = storage_pairs(RigPairs.names(40))
        used.update(extra_pairs(list(range(1, 401, 10)) + list(range(99, 190, 10)), 40))
        self.assertTrue(common and additional)
        self.assertTrue(set(common).isdisjoint(additional))
        for a, b in common + additional:
            self.assertNotIn((a, b), used)
            self.assertNotIn((b, a), used)
            together = all(int(Path(item).stem.split("_")[-1]) in old for item in (a, b))
            self.assertEqual((a, b) in common, together)

    def test_validation_rejects_missing_and_unreliable_measurements(self):
        from x4.rig_validation import validated

        check = dict(
            original=dict(pairs=40, agreement=0.93),
            candidate=dict(pairs=40, agreement=0.94),
            added=dict(pairs=8, agreement=0.78),
        )
        self.assertTrue(validated(check))
        self.assertFalse(validated(dict(check, added=dict(pairs=0, agreement=None))))
        self.assertFalse(validated(dict(check, added=dict(pairs=3, agreement=0.1))))
        self.assertFalse(validated(dict(check, candidate=dict(pairs=40, agreement=0.87))))
        self.assertFalse(validated(dict(check, candidate=dict(pairs=39, agreement=1.0))))

    def test_retry_filters_at_the_final_support_threshold(self):
        from x4.rig_validation import minimum_support, acceptable

        for old, expected in ((1, 18), (30, 18), (35, 21), (51, 31), (200, 40)):
            base = dict(
                captures=35,
                points=1200,
                error=0.7,
                minSupport=old,
                longestGap=5,
                relativePeakSpeed=3.0,
                peakDegreesPerSecond=90.0,
            )
            change = dict(shared=35, p90Steps=0.1, p90Degrees=0.1)
            trial = dict(base, captures=39, longestGap=1, minSupport=expected)
            self.assertEqual(minimum_support(base), expected)
            self.assertTrue(acceptable(base, trial, change))
            self.assertFalse(acceptable(base, dict(trial, minSupport=expected - 1), change))
            self.assertFalse(acceptable(base, trial, dict(change, shared=34)))

    def test_only_retry_geometric_failures_and_never_refit_after_validation(self):
        import unittest.mock as mock
        from x4 import rig_support as rs

        base = dict(
            captures=30,
            points=3000,
            error=0.86,
            minSupport=40,
            longestGap=8,
            relativePeakSpeed=2.0,
            peakDegreesPerSecond=176.0,
        )
        clean = dict(base, captures=36, longestGap=2)
        flawed = dict(clean, relativePeakSpeed=47.0)
        report = dict(before=base)
        diff = dict(shared=30, p90Steps=0.14, p90Degrees=0.8)
        sample = dict(times=list(range(40)), selected=40)
        validation = dict(
            original=dict(pairs=18, agreement=0.92),
            candidate=dict(pairs=18, agreement=0.91),
            added=dict(pairs=6, agreement=0.94),
        )
        with (
            mock.patch.object(rs, "solve", side_effect=[("failed", None), ("ok", "path")]) as solve,
            mock.patch.object(rs, "quality", side_effect=[flawed, clean]),
            mock.patch.object(rs, "deviation", return_value=diff),
            mock.patch.object(rs, "independent", return_value=validation) as check,
        ):
            result = rs.propose(None, "base", sample, None, None, report)
            self.assertEqual(result, ("ok", "path"))
            self.assertEqual(solve.call_count, 2)
            self.assertEqual(check.call_count, 1)
            self.assertEqual(check.call_args.args[2], "ok")
            self.assertEqual(len(report["attempts"]), 2)
        with (
            mock.patch.object(rs, "solve", return_value=("reject", None)) as solve,
            mock.patch.object(rs, "quality", return_value=clean),
            mock.patch.object(rs, "deviation", return_value=diff),
            mock.patch.object(
                rs,
                "independent",
                return_value=dict(validation, added=dict(pairs=0, agreement=None)),
            ),
        ):
            self.assertIsNone(rs.propose(None, "base", sample, None, None, dict(before=base)))
            solve.assert_called_once()
