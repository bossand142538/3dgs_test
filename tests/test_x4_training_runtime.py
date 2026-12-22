"""Parity checks for X4's threaded target cache and Metal training path."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import mlx.core as mx
from mlx.optimizers import Adam
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from x4.train_x4 import TargetImages, image_rgba
from x4.active_region import training_batch
from scanner_points_training_utils import FrameBatchSampler
from x4.training_runtime import MetalAdam, MetalStrategy
from scanner_points_training_utils import (
    ScannerDefaultStrategyConfig,
    ScannerDefaultStrategyRuntime,
)


class X4TrainingRuntimeTest(unittest.TestCase):
    def test_streaming_preserves_shuffled_steps_and_full_evaluation(self):
        rng = np.random.default_rng(9172)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            cameras = []
            for i in range(7):
                path = root / f"capture{i}.jpg"
                Image.fromarray(rng.integers(0, 256, (121, 174, 3), "uint8")).save(path)
                mask = np.zeros((121, 174), dtype="u1")
                mask[20:57, 30 + i : 98 + i] = 255
                Image.fromarray(mask).save(root / (path.name + ".png"))
                cameras.append(
                    SimpleNamespace(
                        image_name=path.name,
                        image_path=path,
                        viewmat=np.eye(4),
                        K=np.eye(3),
                        index=i,
                    )
                )
            mapped = TargetImages(cameras, 144, 112, root, root)
            streamed = TargetImages(cameras, 144, 112, root, root, cache_bytes=0)
            self.assertIsNone(streamed.file)
            self.assertIsNone(streamed.cache)
            for a, b in zip(mapped, streamed, strict=True):
                np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
            a, b = [FrameBatchSampler(7, 1, "shuffle", 199) for _ in range(2)]
            for before, after in zip(mapped.batches(a, 19), streamed.batches(b, 19), strict=True):
                self.assertEqual(before, after)
                x = training_batch(cameras, mapped, before)
                y = training_batch(cameras, streamed, after)
                self.assertEqual(x[3], y[3])
                self.assertNotEqual(y[3], (0, 0, 144, 112))
                for i in range(3):
                    np.testing.assert_array_equal(np.asarray(x[i]), np.asarray(y[i]))
            self.assertEqual(a.summary(cameras), b.summary(cameras))
            self.assertIsNone(streamed.current)
            self.assertEqual(int(b.usage_counts.sum()), 19)
            if mapped.file:
                mapped.file.close()

    def test_cache_keeps_frame_order_and_valid_pixels(self):
        rng = np.random.default_rng(44)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            cameras = []
            for i in range(12):
                path = root / f"{i}.jpg"
                Image.fromarray(rng.integers(0, 256, (23, 21, 3), "uint8")).save(path)
                mask = rng.integers(0, 256, (23, 21), "uint8")
                Image.fromarray(mask).save(root / (path.name + ".png"))
                cameras.append(SimpleNamespace(image_name=path.name, image_path=path))
            cache = TargetImages(cameras, 17, 17, root, root)
            for i, camera in enumerate(cameras):
                data = cache.cache[i] if cache.cache is not None else cache._read(i)
                np.testing.assert_array_equal(data, image_rgba(camera, 17, 17, root))
            if cache.file:
                cache.file.close()

    def test_accumulated_gradients_match_pinned_strategy(self):
        rng = np.random.default_rng(86)
        config = ScannerDefaultStrategyConfig()
        original = ScannerDefaultStrategyRuntime(config, 257)
        fast = MetalStrategy(config, 257)
        for _ in range(8):
            grad = rng.standard_normal((1, 1, 257, 2), dtype="f4")
            radii = rng.integers(0, 4, grad.shape, "i4")
            for strategy in (original, fast):
                strategy.update_state(mx.array(grad.copy()), mx.array(radii), 640, 720, 1)
        fast.summary()
        np.testing.assert_array_equal(original.count, fast.count)
        np.testing.assert_allclose(original.grad2d, fast.grad2d, rtol=1e-6)
        self.assertEqual(
            original.last_grad2d_stats["total_observations"],
            fast.last_grad2d_stats["total_observations"],
        )

    def test_adam_matches_mlx_and_preserves_moments(self):
        rng = np.random.default_rng(42)
        original, fast = Adam(0.002), MetalAdam(0.002)
        a = b = mx.zeros((1, 333, 15, 3))
        for i in range(6):
            grad = mx.array(rng.standard_normal(a.shape, dtype="f4"))
            original.learning_rate = fast.learning_rate = 0.002 / (i + 1)
            a = original.apply_gradients({"x": grad}, {"x": a})["x"]
            b = fast.apply_gradients({"x": grad}, {"x": b})["x"]
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=1e-7)
        for name in ("m", "v"):
            np.testing.assert_allclose(
                np.asarray(original.state["x"][name]), np.asarray(fast.state["x"][name]), atol=1e-7
            )
