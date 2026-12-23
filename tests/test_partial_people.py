"""A cropped human needs measured evidence in the frame under consideration."""

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from partial_people import additions, broad_boxes, review_plan, silhouettes
from silhouette_review import review_masks


class CroppedPersonTests(unittest.TestCase):
    def setUp(self):
        self.box = (0.35, 0, 0.31, 0.36)
        self.hits = {0: [self.box], 1: [self.box]}
        self.times = [0, 0.25, 0.50, 0.75, 3.80]
        self.masks = [np.zeros((100, 180), "u1") for _ in self.times]
        for m in self.masks[:2]:
            m[:33, 65:105] = 255
        self.person = np.zeros((50, 90), "f4")
        self.person[:16, 36:55] = 0.95
        self.other = np.zeros_like(self.person)

    def test_screen_small_central_weak_and_letterbox_detections(self):
        boxes = [
            (10, 0, 5, 10, 0.95),
            (25, 25, 40, 50, 0.95),
            (25, -2, 42, 32, 0.32),
            (22, 109, 36, 90, 0.97),
            (24, -2, 42, 32, 0.93),
        ]
        result = broad_boxes(boxes, 100, 100)
        self.assertEqual(len(result), 1)
        np.testing.assert_allclose(result[0], (0.24, 0, 0.42, 0.3))

    def test_only_overlapping_confirmations_schedule_nearby_images(self):
        self.assertEqual(review_plan(self.times, {0: [self.box]}, self.masks), {})
        self.assertEqual(
            review_plan(self.times, {0: [self.box], 1: [(0.75, 0, 0.2, 0.4)]}, self.masks),
            {},
        )
        plan = review_plan(self.times, self.hits, self.masks)
        self.assertEqual(plan, {i: {1} for i in range(4)})

    def test_invalid_or_discontinuous_clock_does_not_link_detections(self):
        for times in (None, [1], [1, 2, 3, 4, 5], [0, 0, 1, 2, 3], [0, 0.1, 0.2, 0.3, np.inf]):
            self.assertEqual(review_plan(times, self.hits, self.masks), {})

    def test_direction_and_nonhuman_evidence_veto(self):
        self.assertFalse(silhouettes(self.person, self.other, {3}))
        self.assertFalse(silhouettes(self.person, np.ones_like(self.other), {1}))
        self.assertFalse(silhouettes(self.person * 0.3, self.other, {1}))
        for k, side in enumerate((1, 0, 3, 2)):
            self.assertEqual(
                len(silhouettes(np.rot90(self.person, k), np.rot90(self.other, k), {side})), 1
            )

    def test_invalid_evidence_rejected(self):
        for x in (self.other[:-1], self.person + 1, self.person * np.nan):
            with self.assertRaises(ValueError):
                silhouettes(self.person, x, {1})

    def test_boxes_do_not_supply_pixels(self):
        self.assertEqual(additions(self.times, self.masks, self.hits, {}), {})
        blob = silhouettes(self.person, self.other, {1})
        self.assertEqual(additions(self.times, self.masks, self.hits, {2: blob}), {})
        self.assertEqual(additions(self.times, self.masks, {}, {3: blob, 4: blob}), {})
        original = np.stack(self.masks)
        changes = additions(self.times, self.masks, {}, {2: blob, 3: blob})
        self.assertEqual(set(changes), {2, 3})
        self.assertTrue(changes[2][3, 80])
        self.assertFalse(changes[2][40, 50])
        np.testing.assert_array_equal(original, np.stack(self.masks))

    @patch("person_detector.detector", return_value=(lambda _: [], "test"))
    @patch("preview_audit.samples", return_value=([], []))
    @patch("person_detector.detections", return_value=[(63, 0, 56, 36, 0.91)])
    @patch("person_edges.semantic_masks")
    def test_recover_an_incomplete_sequence_without_changing_interior(self, semantic, *_):
        semantic.side_effect = lambda rows: (
            (i, (180, 100), self.person, self.other) for i, _ in rows
        )
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            photos = [folder / f"{i}.jpg" for i in range(len(self.times))]
            for file in photos:
                cv2.imwrite(str(file), self.masks[0])
            before = np.stack(self.masks)
            summary = review_masks(folder, photos, self.masks, self.times)
            self.assertEqual(summary["edgeReview"]["checked"], 4)
            self.assertGreaterEqual(summary["edgeReview"]["extended"], 2)
            self.assertFalse(np.any(before & ~np.stack(self.masks)))
            self.assertTrue(self.masks[2][8, 80])
            self.assertFalse(self.masks[4].any())
            self.assertEqual(summary, json.loads((folder / "silhouette-review.json").read_text()))

    @patch("person_detector.detector", return_value=(lambda _: [], "test"))
    @patch("preview_audit.samples", return_value=([], []))
    @patch("person_detector.detections", return_value=[(63, 0, 56, 36, 0.91)])
    @patch("person_edges.semantic_masks")
    def test_online_review_keeps_pose_masks_and_produces_independent_training_masks(self, semantic, *_):
        semantic.side_effect = lambda rows: (
            (i, (180, 100), self.person, self.other) for i, _ in rows
        )
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            photos = [folder / f"{i}.jpg" for i in range(len(self.times))]
            for file in photos:
                cv2.imwrite(str(file), self.masks[0])
            original = np.stack(self.masks)
            updated = {}
            result = review_masks(folder, photos, self.masks, self.times, updated)
            np.testing.assert_array_equal(original, np.stack(self.masks))
            self.assertEqual(result["edgeReview"]["extended"], len(updated))
            self.assertTrue(updated[2][3, 81])
            self.assertFalse(updated[2][58, 81])
            self.assertNotIn(4, updated)

    def test_new_exclusions_are_additive_and_leave_feature_inputs_untouched(self):
        from mask_video import training_validity

        with TemporaryDirectory() as directory:
            folder = Path(directory)
            target = folder / "feature-masks/frame_00001.jpg.png"
            target.parent.mkdir()
            old = 255 - self.masks[0]
            cv2.imwrite(str(target), old)
            np.testing.assert_array_equal(training_validity(folder, "frame_00001.jpg"), old)
            extra = folder / "partial-masks" / target.name
            extra.parent.mkdir()
            clip = np.zeros_like(old)
            clip[-15:, :17] = 255
            cv2.imwrite(str(extra), clip)
            valid = training_validity(folder, "frame_00001.jpg")
            np.testing.assert_array_equal(valid, old & ~clip)
            np.testing.assert_array_equal(cv2.imread(str(target), 0), old)
            cv2.imwrite(str(extra), clip[:-1])
            with self.assertRaises(ValueError):
                training_validity(folder, "frame_00001.jpg")

    def test_sparse_semantic_evidence_uses_real_sample_times_without_filling_gap(self):
        entries = silhouettes(self.person, self.other, {1})
        times = [0.0, 0.2, 0.4]
        masks = self.masks[2:]
        extra = additions(times, masks, {}, {0: entries, 2: entries})
        self.assertEqual(set(extra), {0, 2})
        self.assertNotIn(1, extra)
        self.assertFalse(additions([0, 1, 2], masks, {}, {0: entries, 2: entries}))
