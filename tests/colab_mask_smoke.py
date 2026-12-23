"""CPU fixture for testing order and PNG identity without downloading network weights."""

import hashlib
import importlib.util
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/colab"))


@unittest.skipUnless(
    importlib.util.find_spec("torchvision") and importlib.util.find_spec("torch"),
    "requires PyTorch and torchvision",
)
class MaskPipelineTests(unittest.TestCase):
    def setUp(self):
        import prepare_masks

        self.mask = prepare_masks
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.files = []
        rng = np.random.default_rng(72)
        for lens in "ab":
            folder = self.work / "sfm/images" / lens
            folder.mkdir(parents=True)
            (self.work / "sfm/masks" / lens).mkdir(parents=True)
            for i in range(4):
                f = folder / f"frame_{i:05d}.jpg"
                self.assertTrue(
                    cv2.imwrite(
                        str(f), rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
                    )
                )
                self.files.append(f)

    def test_png_identity_and_order_across_partial_batch(self):
        def make(pipeline):
            calls = []

            def infer(x):
                calls.append(hashlib.sha256(x).hexdigest())
                return x[..., 0].astype(np.float32) / 255.0

            self.mask.run_batches(self.work, self.files, False, 3, infer, pipeline)
            files = sorted(self.work.rglob("*.png"))
            outputs = {
                p.relative_to(self.work): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in files
            }
            self.assertEqual(len(outputs), len(self.files) * 2)
            self.assertEqual(len(calls), 3)
            for p in files:
                p.unlink()
            return calls, outputs

        self.assertEqual(make(False), make(True))

    def test_worker_errors_never_skip_unreadable_input_or_output(self):
        def infer(x):
            return np.zeros(x.shape[:3], np.float32)

        def run():
            self.mask.run_batches(self.work, self.files, True, 6, infer, True)

        with (
            patch.object(self.mask.cv2, "imwrite", return_value=False),
            self.assertRaisesRegex(OSError, "Could not write mask"),
        ):
            run()
        self.files[-1].write_bytes(b"damaged")
        with self.assertRaisesRegex(OSError, "Cannot decode"):
            run()
        self.assertTrue(
            cv2.imwrite(str(self.files[-1]), np.zeros((60, 64, 3), dtype=np.uint8))
        )
        with self.assertRaisesRegex(ValueError, "Inconsistent frame shapes"):
            run()

    @patch.dict(os.environ, SPLAT_MASK_PIPELINE="auto")
    def test_requires_measured_device_and_headroom(self):
        with (
            patch.object(
                os, "sched_getaffinity", return_value=set(range(8)), create=True
            ),
            patch.object(
                self.mask.torch.cuda,
                "get_device_name",
                return_value="NVIDIA A100-SXM4-40GB",
            ) as name,
        ):
            self.assertTrue(self.mask.pipeline_enabled("cuda", 376, False))
            self.assertFalse(self.mask.pipeline_enabled("cuda", 376, True))
            self.assertFalse(self.mask.pipeline_enabled("cpu", 376, False))
            self.assertFalse(self.mask.pipeline_enabled("cuda", 20, False))
            name.return_value = "NVIDIA L4"
            self.assertFalse(self.mask.pipeline_enabled("cuda", 376, False))
            for key, chosen in [("on", True), ("off", False)]:
                os.environ["SPLAT_MASK_PIPELINE"] = key
                self.assertEqual(self.mask.pipeline_enabled("cuda", 376, False), chosen)
            os.environ["SPLAT_MASK_PIPELINE"] = "enabled"
            with self.assertRaises(ValueError):
                self.mask.pipeline_enabled("cuda", 376, False)


if __name__ == "__main__":
    unittest.main()
