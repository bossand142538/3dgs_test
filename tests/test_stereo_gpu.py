"""Stereo device correctness, independent integer-cost reference and deployment safeguards."""

import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from room_depth import View, disparity, stereo_depth
from x4.stereo_gpu import Matcher, automatic_backend, plan, verify
from x4.stereo_probe import verdict


def reference(first, second, count):
    """Scalar search over a NumPy cost volume, independent of shader indexing."""
    h, w = first.shape

    def census(a):
        padded = np.pad(a, ((3, 3), (4, 4)), mode="edge")
        desc = np.zeros(a.shape, dtype=np.uint32)
        for i in range(31):
            y, x = divmod(i, 9)
            lo = padded[y : y + h, x : x + w]
            hi = padded[6 - y : 6 - y + h, 8 - x : 8 - x + w]
            desc = 2 * desc + (lo < hi)
        return desc

    a, b = census(first), census(second)
    costs = []
    for d in range(count):
        residual = np.abs(first[:, d:].astype(np.int32) - second[:, : w - d])
        bits = (a[:, d:] ^ b[:, : w - d]).copy().view("uint8")
        diff = np.unpackbits(bits, axis=1).reshape(h, w - d, 32).sum(-1)
        values = np.full((h, w), 36, dtype=np.int32)
        values[:, d:] = diff + np.minimum(residual // 4, 10)
        padded = np.pad(
            np.pad(values, ((0, 0), (4, 4)), constant_values=36),
            ((4, 4), (0, 0)),
            mode="edge",
        )
        windows = np.lib.stride_tricks.sliding_window_view(padded, (9, 9))
        costs.append(windows.sum(axis=(2, 3)))
    result = np.empty((2, h, w), dtype=np.float32)
    for side, y, x in np.ndindex(result.shape):
        length = min(count, w - x if side else x + 1)
        row = np.array([costs[d][y, x + d * side] for d in range(length)])
        k = int(np.argmin(row))
        value = -count if side else -1
        other = row[np.abs(np.arange(length) - k) > 1]
        if 2 <= k < length - 1 and 100 * row[k] < 97 * other.min():
            left, mid, right = row[k - 1 : k + 2]
            offset = (left - right) / (2 * max(1, left + right - 2 * mid))
            value = (k + offset) * (-1 if side else 1)
        result[side, y, x] = value
    return result


class StereoGPUTest(unittest.TestCase):
    def test_cuda_auto_respects_device_visibility_and_observed_load(self):
        rig = [
            SimpleNamespace(name=f"{lens}_mid/{i}.jpg")
            for lens in "ab"
            for i in range(65)
        ]
        with (
            patch("sys.platform", "linux"),
            patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0"),
            patch(
                "x4.stereo_cuda.device_name", return_value="NVIDIA A100-SXM4-40GB"
            ) as name,
        ):
            for disabled in ("", "-1"):
                with patch.dict(os.environ, CUDA_VISIBLE_DEVICES=disabled):
                    self.assertEqual(automatic_backend(rig, (384, 384), 4), "cpu")
            self.assertEqual(automatic_backend(rig[:-1], (384, 384), 4), "cpu")
            self.assertEqual(automatic_backend(rig, (384, 384), 2), "cpu")
            self.assertEqual(automatic_backend(rig, (384, 384), 4, True), "cpu")
            self.assertEqual(
                automatic_backend(rig, (384, 384), 4, loop_peers=True), "cpu"
            )
            self.assertEqual(
                automatic_backend(rig, (512, 512), 4, loop_peers=True), "cpu"
            )
            self.assertEqual(automatic_backend(rig, (512, 512), 4), "cpu")
            name.assert_not_called()
            self.assertEqual(automatic_backend(rig, (384, 384), 4), "cuda")
            name.return_value = "NVIDIA L4"
            self.assertEqual(automatic_backend(rig, (384, 384), 4), "cpu")
            name.side_effect = RuntimeError("No visible device")
            self.assertEqual(automatic_backend(rig, (384, 384), 4), "cpu")

    def test_auto_requires_measured_hardware_shape_and_rig(self):
        rig = [
            SimpleNamespace(name=f"{lens}_mid/{i}.jpg")
            for lens in "ab"
            for i in range(40)
        ]
        with (
            patch("sys.platform", "darwin"),
            patch("subprocess.check_output", return_value="Apple M3 Pro\n") as chip,
        ):
            for size in ((384, 384), (512, 512)):
                self.assertEqual(automatic_backend(rig, size, 6), "metal")
                self.assertEqual(automatic_backend(rig, size, 6, True), "cpu")
                self.assertEqual(
                    automatic_backend(rig, size, 6, True, loop_peers=True), "cpu"
                )
            self.assertEqual(
                automatic_backend(rig, (384, 384), 6, loop_peers=True), "cpu"
            )
            self.assertEqual(
                automatic_backend(rig, (512, 512), 6, loop_peers=True), "metal"
            )
            self.assertEqual(automatic_backend(rig, (384, 256), 6), "cpu")
            self.assertEqual(automatic_backend(rig[:20], (384, 384), 6), "cpu")
            self.assertEqual(automatic_backend(rig[:40] * 2, (384, 384), 6), "cpu")
            chip.return_value = "Unmeasured chip"
            self.assertEqual(automatic_backend(rig, (384, 384), 6), "cpu")
            chip.side_effect = OSError
            self.assertEqual(automatic_backend(rig, (384, 384), 6), "cpu")

    def test_runtime_failure_returns_exact_sgbm(self):
        first = np.random.default_rng(12).integers(0, 256, (74, 113), dtype=np.uint8)
        second = np.roll(first, -6, axis=1)
        with patch("x4.stereo_gpu.plan", side_effect=RuntimeError("no runtime")):
            match = Matcher("cuda")
        try:
            self.assertEqual(match.report["device"], "cpu")
            self.assertIn("no runtime", match.report["failed"])
            left, right = match(first, second, 1, 48)
            np.testing.assert_array_equal(left, disparity(first, second, 0, 48))
            np.testing.assert_array_equal(right, disparity(second, first, -47, 48))
        finally:
            match.close()

    def test_startup_rejects_a_faulty_kernel(self):
        def wrong(first, second, sign, count):
            return np.zeros_like(first), np.zeros_like(second)

        with self.assertRaisesRegex(ValueError, "signed disparity"):
            verify(wrong)

    def test_kernel_failure_during_work_disables_gpu(self):
        first = np.random.default_rng(9).integers(0, 256, (74, 113), dtype=np.uint8)
        second = np.roll(first, 6, axis=1)
        with patch("x4.stereo_gpu.plan") as create, patch("x4.stereo_gpu.verify"):
            create.return_value.side_effect = RuntimeError("allocation failed")
            match = Matcher("cuda")
        try:
            self.assertEqual(match.report["device"], "cuda")
            for _ in range(2):
                a, b = match(first, second, -1, 48)
                np.testing.assert_array_equal(a, disparity(first, second, -47, 48))
                np.testing.assert_array_equal(b, disparity(second, first, 0, 48))
            self.assertEqual(match.report["selected"], "cuda")
            self.assertEqual(match.report["device"], "cpu")
            self.assertIn("allocation failed", match.report["failed"])
            create.return_value.assert_called_once()
        finally:
            match.close()
        create.return_value.close.assert_called_once()

    def test_cpu_kept_for_slow_or_less_reliable_device(self):
        cpu = {
            "accepted": 15,
            "coverage_pixels": 40000,
            "sparse_checks": 180,
            "median_view_error": 0.01,
        }
        gpu = {**cpu, "matcher": {"device": "cuda", "gpu_pairs": 40}}
        score = {"median_error": 0.01, "p90_error": 0.06, "over_10_percent": 0.02}
        paired = {"common_maps": 14, "common_sparse": 165, "cpu": score, "gpu": score}
        self.assertEqual(verdict(cpu, gpu, paired, 1.35), [])
        self.assertTrue(verdict(cpu, gpu, paired, 1.03))
        self.assertTrue(verdict(cpu, {**gpu, "coverage_pixels": 31000}, paired, 1.35))
        self.assertTrue(
            verdict(cpu, gpu, {**paired, "gpu": {**score, "p90_error": 0.10}}, 1.35)
        )
        self.assertTrue(verdict(cpu, gpu, {**paired, "common_sparse": 10}, 1.35))

    def test_a100_166_sparse_coverage_gate(self):
        # First 166 section, 384 px: only 18/130 reference views have sufficient
        # overlap. Verify the acceptance decision depends on shared evidence.
        cpu = {
            "accepted": 18,
            "coverage_pixels": 305522,
            "sparse_checks": 6220,
            "median_view_error": 0.010113,
        }
        cuda = {
            "accepted": 18,
            "coverage_pixels": 466955,
            "sparse_checks": 8689,
            "median_view_error": 0.008450,
            "matcher": {"device": "cuda", "gpu_pairs": 197},
        }
        paired = {
            "common_maps": 18,
            "common_sparse": 6035,
            "cpu": {
                "median_error": 0.009674,
                "p90_error": 0.030214,
                "over_10_percent": 0.002651,
            },
            "gpu": {
                "median_error": 0.007691,
                "p90_error": 0.024313,
                "over_10_percent": 0.001988,
            },
        }
        self.assertEqual(verdict(cpu, cuda, paired, 1.384831), [])
        paired["common_sparse"] = 1800
        self.assertIn(
            "insufficient common observations", verdict(cpu, cuda, paired, 1.384831)
        )

    def metal(self):
        try:
            import mlx.core as mx
        except ImportError:
            self.skipTest("MLX absent")
        if not mx.metal.is_available():
            self.skipTest("Metal absent")
        return plan("metal")

    def test_metal_matches_independent_volume_in_both_directions(self):
        match = self.metal()
        rng = np.random.default_rng(123)
        first = rng.integers(0, 256, (19, 53), dtype=np.uint8)
        second = np.roll(first, -8, axis=1)
        second[5:13, 12:26] = 34
        expected = reference(first, second, 16)
        np.testing.assert_allclose(match(first, second, 1, 16), expected, atol=1e-5)
        np.testing.assert_allclose(
            match(second, first, -1, 16), expected[::-1], atol=1e-5
        )

    def test_metal_calibrated_horizontal_and_vertical_depth(self):
        match = self.metal()
        verify(match)
        k = np.array([[120.0, 0.0, 95.5], [0.0, 120.0, 71.5], [0.0, 0.0, 1.0]])

        def view(name, center):
            xyz = np.array(center, dtype=np.float64)
            return View(name, k, np.eye(3), -xyz, xyz, np.empty((0, 3)))

        a = view("a", [0, 0, 0])
        photo = np.random.default_rng(14).integers(
            0, 256, (144, 192, 3), dtype=np.uint8
        )
        for axis in (0, 1):
            for sign in (-1, 1):
                center = [0.0, 0.0, 0.0]
                center[1 - axis] = sign * 0.2
                b = view("b", center)
                photos = {"a": photo, "b": np.roll(photo, -8 * sign, axis=axis)}
                z = stereo_depth(
                    a, b, size=(192, 144), load_image=photos.__getitem__, matcher=match
                )
                self.assertGreater(np.mean(z > 0), 0.80)
                self.assertAlmostEqual(np.median(z[z > 0]), 3.0, places=2)
