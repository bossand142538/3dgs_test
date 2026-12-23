"""An accelerator failure must never reorder, skip or reopen person masks."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import person_edges


def backend(available):
    mps = SimpleNamespace(is_available=lambda: available)
    return {"torch": SimpleNamespace(backends=SimpleNamespace(mps=mps))}


class EdgeBatches(unittest.TestCase):
    def setUp(self):
        self.paths = [(n, Path(f"{n}.jpg")) for n in range(11)]

    def test_cpu_retry_starts_at_the_first_unpublished_frame(self):
        for problem in (RuntimeError, FloatingPointError, NotImplementedError):
            def fail_after_first(paths, device, size):
                if device == "cpu":
                    self.assertEqual(size, 1)
                    self.assertEqual(paths, self.paths[4:])
                    yield from ([p] for p in paths)
                else:
                    self.assertEqual(size, 4)
                    yield paths[:4]
                    raise problem("unsupported")

            with self.subTest(problem=problem), patch.dict(sys.modules, backend(True)), patch.object(
                person_edges, "_semantic_batches", fail_after_first
            ):
                report = {}
                rows = list(person_edges.training_edge_masks(self.paths, report))
                self.assertEqual(rows, self.paths)
                stats = report["edgeInference"]
                self.assertEqual(stats["fallback"], problem.__name__)
                self.assertEqual((stats["mpsViews"], stats["cpuViews"]), (4, 7))

    def test_no_accelerator_and_short_final_batch(self):
        for available in (True, False):
            def infer(paths, device, size):
                self.assertEqual(device, "mps" if available else "cpu")
                for start in range(0, len(paths), size):
                    yield paths[start:start+size]

            with patch.dict(sys.modules, backend(available)), patch.object(
                person_edges, "_semantic_batches", infer
            ):
                report = {}
                rows = list(person_edges.training_edge_masks(self.paths, report))
                self.assertEqual(rows, self.paths)
                stats = report["edgeInference"]
                self.assertEqual(stats["mpsViews"], len(rows) if available else 0)
                self.assertNotIn("fallback", stats)

    def test_bad_source_is_not_an_accelerator_failure(self):
        with patch.dict(sys.modules, backend(True)), patch.object(
            person_edges, "_semantic_batches", side_effect=FileNotFoundError
        ), self.assertRaises(FileNotFoundError):
            list(person_edges.training_edge_masks(self.paths, {}))

    @patch("person_detector.detector", return_value=(lambda image: [], "mock"))
    @patch("preview_audit.samples", return_value=([], []))
    @patch("person_detector.detections", return_value=[])
    @patch("partial_people.review_plan")
    @patch("person_edges.semantic_masks")
    @patch("person_edges.training_edge_masks")
    def test_acceleration_cannot_release_pixels_or_affect_short_jobs(
        self, edge, cpu, plan, *_
    ):
        import numpy as np
        import cv2
        from tempfile import TemporaryDirectory
        from silhouette_review import review_masks

        zeros = np.zeros((48, 64), "u1")
        scores = np.zeros((12, 16), "f4")

        def predictions(rows, *args):
            return ((i, (64, 48), scores, scores) for i, _ in rows)

        cpu.side_effect = predictions
        edge.side_effect = predictions
        with TemporaryDirectory() as temp:
            root = Path(temp)
            photos = [root / f"frame_{i:05d}.jpg" for i in range(33)]
            for p in photos:
                self.assertTrue(cv2.imwrite(str(p), zeros))
            for count, training_only, accelerated in [(33, {}, True), (32, {}, False),
                                                       (33, None, False)]:
                masks = [zeros.copy() for _ in range(count)]
                masks[7][12:30, 8:30] = 255
                plan.return_value = {i: {0} for i in range(count)}
                edge.reset_mock()
                cpu.reset_mock()
                review_masks(root, photos[:count], masks, list(range(count)), training_only)
                if accelerated:
                    cpu.assert_called_once_with([(7, photos[7])])
                    edge.assert_called_once()
                    self.assertEqual(
                        [i for i, _ in edge.call_args.args[0]], [i for i in range(count) if i != 7]
                    )
                else:
                    edge.assert_not_called()
                    cpu.assert_called_once_with(list(enumerate(photos[:count])))
