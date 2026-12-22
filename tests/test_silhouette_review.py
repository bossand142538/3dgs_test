"""Broad exclusions need two independent checks before the source can be used."""

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from silhouette_review import review_components, review_masks


class SilhouetteTests(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((100, 140), "u1")
        self.mask[30:70, 35:65] = 255
        self.mask[8:10, 118:120] = 255
        self.none = np.zeros(self.mask.shape, "f4")
        self.object = np.ones_like(self.none)

    def test_keep_every_small_component_and_never_edit_input(self):
        original = self.mask.copy()
        released, report = review_components(self.mask, self.none, self.object)
        self.assertEqual(np.count_nonzero(released), 4)
        self.assertTrue(report[0]["released"])
        np.testing.assert_array_equal(self.mask, original)

    def test_person_near_boundary_or_lack_of_evidence_prevents_release(self):
        person = self.none.copy()
        person[27, 37] = 0.11
        for human, other in ((person, self.object), (self.none, self.none)):
            result, evidence = review_components(self.mask, human, other)
            np.testing.assert_array_equal(result, self.mask)
            self.assertFalse(evidence[0]["released"])

    def test_truncated_objects_need_stronger_evidence(self):
        self.mask[:40, 35:65] = 255
        self.object[:15] = 0
        result, evidence = review_components(self.mask, self.none, self.object)
        np.testing.assert_array_equal(result, self.mask)
        self.assertTrue(evidence[0]["border"])

    def test_reject_nonfinite_wrong_size_or_invalid_probabilities(self):
        for invalid in (self.none[:-3], self.object * np.nan, self.object * -1, 2 * self.object):
            with self.assertRaises(ValueError):
                review_components(self.mask, self.none, invalid)

    @patch("person_detector.detector", return_value=(lambda _: [], "test"))
    @patch("preview_audit.samples", return_value=([], []))
    @patch("person_detector.detections")
    @patch("person_edges.semantic_masks")
    def test_detection_veto_and_local_evidence(self, semantic, detect, *_):
        detect.side_effect = [[1], []]
        semantic.return_value = [(1, (140, 100), self.none, self.object)]
        with TemporaryDirectory() as folder:
            root = Path(folder)
            photos = [root / f"{i}.jpg" for i in range(3)]
            for path in photos:
                cv2.imwrite(str(path), self.mask)
            masks = [self.mask.copy(), self.mask.copy(), np.zeros_like(self.mask)]
            result = review_masks(root, photos, masks)
            self.assertEqual(result["protected"], 1)
            self.assertEqual(result["releasedViews"], 1)
            self.assertEqual(result["checked"], 1)
            self.assertEqual(result, json.loads((root / "silhouette-review.json").read_text()))
            np.testing.assert_array_equal(masks[0], self.mask)
            self.assertEqual(np.count_nonzero(masks[1]), 4)
            semantic.assert_called_once_with([(1, photos[1])])

    @patch("person_detector.detector", return_value=(lambda _: [], "test"))
    @patch("preview_audit.samples", return_value=([], []))
    @patch("person_detector.detections", return_value=[])
    @patch("person_edges.semantic_masks")
    def test_partial_failure_preserves_all_masks(self, semantic, *_):
        def read():
            yield 0, (140, 100), self.none, self.object
            raise OSError("detector unavailable")

        semantic.return_value = read()
        with TemporaryDirectory() as folder:
            root = Path(folder)
            photos = [root / f"{i}.jpg" for i in range(2)]
            for path in photos:
                cv2.imwrite(str(path), self.mask)
            masks = [self.mask.copy(), self.mask.copy()]
            result = review_masks(root, photos, masks)
            self.assertEqual(result["releasedViews"], 0)
            self.assertIn("skipped", result)
            for mask in masks:
                np.testing.assert_array_equal(mask, self.mask)
