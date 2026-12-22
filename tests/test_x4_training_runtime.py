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
from x4.train_x4 import TargetImages, image_rgb, image_rgba, read_mask
from x4.active_region import training_batch
from scanner_points_training_utils import FrameBatchSampler
from x4.training_runtime import MetalAdam, MetalStrategy
from scanner_points_training_utils import (
    ScannerDefaultStrategyConfig,
    ScannerDefaultStrategyRuntime,
)


class X4TrainingRuntimeTest(unittest.TestCase):
    def test_native_and_resized_targets_match_reference_decoding(self):
        rng = np.random.default_rng(417)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            # The sensor grid and the calibration mask can have different dimensions.
            levels = np.array([[0, 127, 128], [129, 255, 3]], dtype=np.uint8)
            for format_, planes in (("jpg", 3), ("png", 4), ("png", 1)):
                color = rng.integers(0, 256, (9, 15, planes), dtype=np.uint8)
                photo = root / f"ภาพ-{planes}.{format_}"
                mask = root / (photo.name + ".png")
                Image.fromarray(color.squeeze()).save(photo)
                matte = Image.fromarray(levels)
                (matte if planes != 1 else matte.convert("RGB")).save(mask)
                camera = SimpleNamespace(image_name=photo.name, image_path=photo)
                files = (photo.read_bytes(), mask.read_bytes())
                for size in ((15, 9), (3, 2), (23, 11), (7, 5)):
                    with self.subTest(format=format_, channels=planes, size=size):
                        with Image.open(photo) as p, Image.open(mask) as m:
                            rgb = np.asarray(
                                p.convert("RGB").resize(size, Image.Resampling.LANCZOS)
                            )
                            gray = np.asarray(m.convert("L").resize(size, Image.Resampling.NEAREST))
                        expected = np.dstack((rgb, (gray >= 128).astype(np.uint8) * 255))
                        result = image_rgba(camera, *size, root)
                        np.testing.assert_array_equal(result, expected)
                        np.testing.assert_array_equal(image_rgb(photo, *size), rgb)
                        np.testing.assert_array_equal(read_mask(mask, *size), gray >= 128)
                        self.assertEqual(result.dtype, np.uint8)
                        self.assertTrue(result.flags.c_contiguous and result.flags.writeable)
                self.assertEqual((photo.read_bytes(), mask.read_bytes()), files)

    def test_excluded_target_is_rejected_even_at_native_size(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            photo = root / "view.jpg"
            Image.new("RGB", (17, 9), "white").save(photo)
            Image.new("L", (17, 9), 127).save(root / (photo.name + ".png"))
            camera = SimpleNamespace(image_name=photo.name, image_path=photo)
            with self.assertRaisesRegex(ValueError, "No valid training pixels"):
                image_rgba(camera, 17, 9, root)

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
