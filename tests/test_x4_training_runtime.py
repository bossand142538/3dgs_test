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
from x4.training_runtime import MetalAdam, MetalStrategy
from scanner_points_training_utils import ScannerDefaultStrategyConfig, ScannerDefaultStrategyRuntime


class X4TrainingRuntimeTest(unittest.TestCase):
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
                np.testing.assert_array_equal(cache.cache[i], image_rgba(camera, 17, 17, root))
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
        self.assertEqual(original.last_grad2d_stats["total_observations"],
                         fast.last_grad2d_stats["total_observations"])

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
            np.testing.assert_allclose(np.asarray(original.state["x"][name]),
                                       np.asarray(fast.state["x"][name]), atol=1e-7)
