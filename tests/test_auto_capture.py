"""Keyframe budgets, time association, masked registration, and multi-view evidence."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import cv2
import numpy as np
import pycolmap

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from auto_frames import keyframes
from distant_people import corroborate, extend, locate_neighbor
from distant_tracks import intersect
from mask_video import protect_clipped_foreground, undistort_map
from person_detector import GRID, detections, regions, tiles
from perspective import accept_triangulation, match_pairs, rank, reliable
from scene_pipeline import schedule, size_for
from source_clock import capture_times, timing_record
from temporal_masks import tracked_regions, with_neighbors
from video_sampling import holdout_positions
from x4.pair_sampling import choose_pairs
from x4.rectified_masks import charts


class SamplingTests(unittest.TestCase):
    def test_abrupt_motion_does_not_drop_budget_or_ends(self):
        motion = np.zeros(100)
        motion[28:30] = 30
        selected = keyframes(np.ones(100), motion, 84)
        self.assertEqual(len(selected), 84)
        self.assertTrue(np.all(np.diff(selected) > 0))
        self.assertEqual((selected[0], selected[-1]), (0, 99))

    def test_sharpness_changes_training_only(self):
        scores = np.ones(140)
        motion = np.full(140, 3.0)
        reference = keyframes(scores, motion, 14, use_quality=False)
        scores[reference[2] + 2] = 10
        scores[reference[6] + 2] = 10
        selected = keyframes(scores, motion, 14)
        self.assertEqual(selected[2], reference[2] + 2)
        for i in holdout_positions(14):
            self.assertEqual(selected[i], reference[i])

    def test_fixed_count_keeps_all_when_under_budget(self):
        np.testing.assert_array_equal(keyframes([1, 3, 4], [0, 1, 1], 5), [0, 1, 2])
        with self.assertRaises(ValueError):
            keyframes([1, 3, 4], [0, 1], 4)

    def test_pairs_are_synchronous_and_evaluation_uses_nominal_times(self):
        scores = np.ones((207, 2))
        scores[1::2] = 2
        picks = choose_pairs(scores, 104, 2)
        self.assertEqual(len(set(picks)), 104)
        self.assertEqual(picks[1], 3)
        self.assertEqual(picks[0], 0)
        self.assertEqual(picks[-1], 206)
        for slot in holdout_positions(104):
            self.assertEqual(picks[slot], slot * 2)
        with self.assertRaises(ValueError):
            choose_pairs([[1, 2], [np.nan, 1]], 2)

    def test_original_timebase_and_lens_mismatch(self):
        with TemporaryDirectory() as tmp:
            p, q = Path(tmp) / "a", Path(tmp) / "b"
            a = "0 27 1/1000\n5 227 1/1000\n13 560 1/1000\n"
            p.write_text(a)
            q.write_text(a)
            r = timing_record([(p, 3), (q, 3)], [0, 2])
            self.assertEqual(r["sourceFrames"], [1, 14])
            self.assertAlmostEqual(r["times"][1], 0.533)
            self.assertEqual(capture_times(dict(r, paired=True)), {1: 0.0, 2: 0.533})
            self.assertEqual(capture_times(dict(r, indices=[1, 3])), {1: 0.0, 3: 0.533})
            q.write_text(a.replace("227", "228"))
            with self.assertRaises(ValueError):
                timing_record([(p, 3), (q, 3)], [0, 2])
            q.write_text(a.replace("227", "20"))
            with self.assertRaises(ValueError):
                timing_record([(q, 3)], [0, 2])

    def test_perspective_resolution_and_short_job(self):
        vertical = SimpleNamespace(width=1080, height=1920)
        horizontal = SimpleNamespace(width=3840, height=2160)
        self.assertEqual(size_for(vertical, 1600), (900, 1600))
        self.assertEqual(size_for(horizontal, 1600), (1600, 900))
        normal = schedule(horizontal, False, "detail", None, 420)
        self.assertEqual(normal.stereo, (640, 360))
        self.assertEqual(normal.detail, (1600, 900))
        self.assertTrue(normal.near_pairs)
        rig = schedule(SimpleNamespace(width=1152, height=1152), True, "detail", None, 105)
        self.assertEqual(rig.detail, (1152, 1152))
        self.assertFalse(rig.near_pairs)
        preview = schedule(vertical, False, "preview", None, 20)
        self.assertEqual(preview.detail_steps, 0)
        self.assertGreater(preview.refinement_steps, 0)

    def test_registration_requires_pose_continuity(self):
        stats = dict(
            coverage=0.98,
            temporalCoverage=1,
            peakRelativeMotion=3,
            largestGap=2,
            reprojectionPixels=0.5,
            points=3501,
        )
        jump = dict(stats, peakRelativeMotion=25)
        self.assertTrue(reliable(stats))
        self.assertFalse(reliable(jump))
        self.assertFalse(reliable(dict(stats, minimumLandmarks=0)))
        self.assertTrue(reliable(dict(stats, minimumLandmarks=16)))
        self.assertGreater(rank(stats), rank(jump))
        pairs = match_pairs(list(range(121)))
        self.assertIn((0, 120), pairs)
        self.assertIn((18, 19), pairs)
        self.assertTrue(all(a < b for a, b in pairs))
        self.assertEqual(len(pairs), len(set(pairs)))

    def test_fast_refit_preserves_structure_and_view_coverage(self):
        coarse = dict(coverage=1, points=2000)
        good = dict(
            coverage=1,
            temporalCoverage=1,
            peakRelativeMotion=2,
            largestGap=1,
            reprojectionPixels=0.45,
            points=7300,
            meanTrackLength=3.7,
        )
        self.assertTrue(accept_triangulation(coarse, good))
        self.assertFalse(accept_triangulation(coarse, None))
        for field, value in (
            ("points", 1999),
            ("coverage", 0.99),
            ("largestGap", 9),
            ("peakRelativeMotion", 12),
            ("meanTrackLength", 2.9),
            ("meanTrackLength", float("nan")),
            ("reprojectionPixels", 0.93),
        ):
            with self.subTest(field=field, value=value):
                self.assertFalse(accept_triangulation(coarse, dict(good, **{field: value})))


class MaskTests(unittest.TestCase):
    def test_distortion_maps_pixel_centers(self):
        c = pycolmap.Camera(model="PINHOLE", width=80, height=48, params=[56, 56, 40, 24])
        y, x = np.mgrid[:48, :80]
        np.testing.assert_allclose(undistort_map(c, c), np.stack([x, y], -1), atol=1e-5)
        lens = pycolmap.Camera(model="SIMPLE_RADIAL", width=80, height=48, params=[56, 40, 24, 0.05])
        warped = undistort_map(lens, c)
        self.assertLess(warped[0, 0, 0], -0.1)
        self.assertGreater(warped[-1, -1, 0], 79.1)

    def test_rectified_rays_round_trip(self):
        maps = list(charts([452, 452, 800, 800, 0.01, 0, 0, 0], mask_side=160, side=192))
        self.assertEqual(len(maps), 3)
        for (fwd, frac), reverse in maps:
            x, y = cv2.convertMaps(fwd, frac, cv2.CV_32FC1)
            xx, yy = reverse.transpose(2, 0, 1)
            valid = (xx > 4) & (xx < 187) & (yy > 4) & (yy < 187)
            u, v = xx[valid], yy[valid]
            ix, iy = np.nonzero(valid)[::-1]
            good = x[v, u] >= 0
            self.assertGreater(good.sum(), 550)
            np.testing.assert_allclose((x[v, u][good] + 0.5) / 10 - 0.5, ix[good], atol=0.6)
            np.testing.assert_allclose((y[v, u][good] + 0.5) / 10 - 0.5, iy[good], atol=0.6)

    def test_partial_silhouette_extended_only_at_border(self):
        data = np.zeros((200, 320), "u1")
        data[184:, :46] = 255
        data[110:120, 140:190] = 255
        guarded = protect_clipped_foreground(data)
        self.assertEqual(guarded[166, 9], 255)
        self.assertEqual(guarded[105, 155], 0)
        self.assertTrue(np.all(guarded >= data))

    def test_bidirectional_motion_and_time_gaps(self):
        source = np.random.default_rng(14).integers(0, 256, (210, 310), dtype="u1")
        moved = np.roll(source, (4, 9), axis=(0, 1))
        mask = np.zeros_like(source)
        mask[70:99, 80:113] = 255
        result = tracked_regions(source, moved, mask)
        np.testing.assert_array_equal(result, np.roll(mask, (4, 9), axis=(0, 1)))
        self.assertFalse(
            with_neighbors([source, moved], [mask, np.zeros_like(mask)], 1, [0, 9], 3).any()
        )
        with self.assertRaises(ValueError):
            tracked_regions(source, moved[:80], mask)

    def test_low_confidence_requires_repeated_observations(self):
        image = np.random.default_rng(4).integers(0, 256, (130, 210), dtype="u1")
        row = (70, 55, 11, 18, 0.3)
        shifted = np.roll(image, 6, axis=1)
        shifted_row = (76, 55, 11, 18, 0.3)
        hit, quality = locate_neighbor(image, shifted, row)
        self.assertAlmostEqual(hit[0], 76, delta=0.6)
        self.assertGreater(quality, 0.99)
        yes, extra = corroborate([image, shifted], [[row], [shifted_row]], [1, 2])
        self.assertEqual([len(g) for g in yes], [1, 1])
        no, extra = corroborate([image, shifted], [[row], []], [1, 2])
        self.assertFalse(any(no) or any(extra))

    def test_negative_edge_never_wraps_around_the_image(self):
        data = np.zeros((180, 280), "u1")
        row = {"size": [140, 90], "confirmed": [[-2, -2, 14, 13, 0.7]], "tracked": []}
        extend(data, row)
        self.assertEqual(data[0, 0], 255)
        self.assertEqual(data[-1, -1], 0)
        self.assertEqual(data[100, 100], 0)

    def test_yolox_head_decodes_origin_and_suppresses_tile_duplicates(self):
        head = np.zeros((2, len(GRID), 6), np.float32)
        head[:, 0, :] = [3, 5, np.log(2), np.log(4), 0.8, 0.8]
        boxes = detections(head, [(50, 20, 640)] * 2)
        self.assertEqual(len(boxes), 1)
        np.testing.assert_allclose(boxes[0], [66, 44, 16, 32, 0.64], rtol=1e-5)
        self.assertEqual(detections(np.zeros_like(head), [(0, 0, 640)] * 2), [])
        for w, h, rig in [(400, 400, True), (640, 360, False), (360, 640, False)]:
            layout = regions(w, h, rig)
            self.assertTrue(all(x >= 0 and y >= 0 and x + r <= w and y + r <= h for x, y, r in layout))
            self.assertEqual(tiles(np.zeros((h, w, 3), "u1"), layout).shape, (len(layout), 640, 640, 3))

    def test_distant_triangulation_needs_independent_observers(self):
        times = np.arange(10)
        eyes = np.column_stack([np.linspace(-1, 1, 10), np.zeros((10, 2))])
        xyz = np.array([0.15, 0.27, 6.4])
        directions = xyz - eyes
        depths = np.linalg.norm(directions, axis=1, keepdims=True)
        rays = directions / depths
        sizes = np.array([0.3, 0.4]) / depths
        tracks = intersect(eyes, rays, sizes, times)
        self.assertEqual(len(tracks), 1)
        np.testing.assert_allclose(tracks[0].center, xyz, atol=1e-6)
        self.assertFalse(intersect(eyes, rays, sizes, times % 3))
        self.assertFalse(intersect(eyes, np.tile([0.0, 0.0, 1.0], (10, 1)), sizes, times))


if __name__ == "__main__":
    unittest.main()
