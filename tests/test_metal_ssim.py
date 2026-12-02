"""Check the custom Metal forward and VJP against a float64 CPU reference."""

from pathlib import Path
import sys
import unittest

import mlx.core as mx
import numpy as np
from scipy.ndimage import uniform_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from metal_ssim import metal_ssim


def reference(x, y, window):
    def average(value):
        return uniform_filter(value, size=(1, window, window, 1), mode="constant")

    u, v = average(x), average(y)
    variance = (average(x*x) - u*u) + (average(y*y) - v*v)
    covariance = average(x*y) - u*v
    return np.mean((2*u*v + 0.0001) * (2*covariance + 0.0009)
                   / ((u*u + v*v + 0.0001) * (variance + 0.0009)))


class MetalSSIMTest(unittest.TestCase):
    def test_value_and_both_input_gradients(self):
        rng = np.random.default_rng(4)
        cases = [
            ((1, 5, 9, 1), 1, False),
            ((1, 3, 2, 1), 31, False),
            ((2, 17, 47, 3), 11, False),
            ((1, 41, 43, 3), 7, True),
        ]
        for shape, window, flat in cases:
            with self.subTest(shape=shape, window=window):
                # Slicing after transfer exercises MLX noncontiguous inputs.
                data = [rng.random(shape).astype(np.float32) for _ in range(2)]
                if flat:
                    data[0].fill(0.95)
                    data[1].fill(0.951)
                tensors = [mx.array(value)[:, ::2, ::2, :] for value in data]
                x, y = [value[:, ::2, ::2, :].astype(np.float64) for value in data]
                value, (gx, gy) = mx.value_and_grad(
                    lambda a, b: metal_ssim(a, b, window), argnums=(0, 1)
                )(*tensors)
                self.assertAlmostEqual(value.item(), reference(x, y, window), delta=2e-6)
                # Independent directional finite differences include borders
                # and all channels, and catch errors in either input gradient.
                for axis, gradient in enumerate([gx, gy]):
                    direction = rng.uniform(-1, 1, size=x.shape)
                    perturbation = direction * 1e-5
                    if axis == 0:
                        delta = reference(x + perturbation, y, window) - reference(x - perturbation, y, window)
                    else:
                        delta = reference(x, y + perturbation, window) - reference(x, y - perturbation, window)
                    self.assertAlmostEqual(np.sum(np.asarray(gradient) * direction),
                                           delta / 2e-5, delta=2e-5)


if __name__ == "__main__":
    unittest.main()
