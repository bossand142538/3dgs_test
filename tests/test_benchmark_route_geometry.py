"""Guarded Apple fitting must use the same sparse measurements and robust loss as CUDA."""

import subprocess
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
from benchmark_route_geometry import (
    Prior,
    apply_guard,
    decisions,
    sparse_loss,
    training_near,
)


class GuardedRouteTests(unittest.TestCase):
    def test_training_clip_policies_remain_distinct(self):
        self.assertEqual(training_near(1, 0.057), 0.057)
        self.assertEqual(training_near(2, 0.057), 0.001)
        with self.assertRaises(ValueError):
            training_near(3, 0.057)

    def setUp(self):
        try:
            import mlx.core as mx
        except ImportError as exc:
            self.skipTest(str(exc))
        self.mx = mx

    def test_viewer_frustum_checks_centres_before_cropping(self):
        from x4.active_region import frustum_radii

        mx = self.mx
        with mx.stream(mx.cpu):
            # A 960 x 480 image maps [-1.4, 1.4] to [-192, 1152] x [-96, 576].
            xy = mx.array(
                [
                    [-192, -96],
                    [1152, 576],
                    [-193, 0],
                    [1153, 0],
                    [480, -97],
                    [480, 577],
                ],
                dtype=mx.float32,
            )[None, None]
            radii = mx.full(xy.shape, 4200, dtype=mx.int32)
            result = frustum_radii(xy, radii, 960, 480, 1.4)
            self.assertEqual(result.shape, xy.shape)
            self.assertEqual(result.dtype, mx.int32)
            np.testing.assert_array_equal(np.array(result[0, 0, :2]), 4200)
            np.testing.assert_array_equal(np.array(result[0, 0, 2:]), 0)

    def test_mlx_matches_depth_guide_value_and_gradient(self):
        # Keep PyTorch's OpenMP runtime out of a Mac discovery process with PyCOLMAP.
        if find_spec("torch") is None:
            self.skipTest("PyTorch absent")
        subprocess.run([sys.executable, __file__, "--reference"], check=True)

    def check_reference(self):
        import torch
        from colab.large_geometry import Geometry

        mx = self.mx
        with patch.object(sys, "path", [str(SCRIPTS / "colab"), *sys.path]):
            from colab.large_depth import SparseDepthGuide
        data = np.array(
            [
                [4.5, 2.5, 1.7, 1.0],
                [7.3, 4.8, 1.3, 0.9],
                [12.5, 10.5, 1.2, 0.4],
                [4.3, 4.8, 2.0, 1],
                [9.5, 4.5, 1.0, 1],
                [8, 8, 1, 0],
                [8.3, 9.6, 0.1, 1],
            ],
            dtype=np.float32,
        )
        rng = np.random.default_rng(1451)
        z = rng.random((1, 9, 9), dtype=np.float32) + 0.1
        a = rng.random(z.shape, dtype=np.float32)
        pixels = np.ones((1, 9, 9, 4), dtype=np.float32)
        pixels[:, 2, 5, 3] = 0
        guide = SparseDepthGuide.__new__(SparseDepthGuide)
        guide.samples = torch.from_numpy(data[None])
        guide.index, guide.active = {"train": 0}, {"train"}
        depth = torch.tensor(z[..., None], requires_grad=True)
        loss, _ = guide.loss(
            "train",
            depth,
            torch.tensor(a[..., None]),
            (4, 2),
            mask=torch.tensor(pixels[..., 3:]),
        )
        loss.backward()
        with mx.stream(mx.cpu):

            def objective(d):
                render = {"expected_depth": d, "alpha": mx.array(a)}
                return sparse_loss(render, mx.array(pixels), (mx.array(data), 4, 2, 1))

            actual, gradient = mx.value_and_grad(objective)(mx.array(z))
            self.assertAlmostEqual(actual.item(), loss.item(), places=5)
            np.testing.assert_allclose(
                np.array(gradient), depth.grad.numpy()[..., 0], atol=1e-6, rtol=1e-5
            )
            self.assertEqual(np.count_nonzero(np.asarray(gradient)[:, 2, 5]), 0)

        segments = rng.normal(size=(62, 2, 3)).astype(np.float32)
        guard = Geometry(segments, 0.08, 0.05, {})
        params = {
            "means": rng.normal(size=(768, 3)).astype(np.float32),
            "quats": rng.normal(size=(768, 4)).astype(np.float32),
            "scales": rng.uniform(-4, -1, size=(768, 3)).astype(np.float32),
            "opacities": rng.normal(size=768).astype(np.float32),
        }
        expected = guard._decisions({k: torch.from_numpy(v) for k, v in params.items()})
        actual = decisions(guard, *params.values())
        np.testing.assert_array_equal(expected[0], actual[0])
        np.testing.assert_allclose(expected[1], actual[1], atol=1e-5, rtol=1e-5)
        np.testing.assert_array_equal(expected[2], actual[2])
        self.assertGreater(np.count_nonzero(expected[2]), 0)
        self.assertGreater(np.count_nonzero(expected[1] < 1), 0)
        self.check_distant_projection()

    def check_distant_projection(self):
        """The independent CPU verifier recovers exactly known CUDA-style rays."""
        import torch
        from benchmark_route_distant import project_training_colors
        from colab.route_background import distant_seeds

        names = [f"a_mid/frame_{t:05d}.jpg" for t in range(1, 14)]
        matrices = np.repeat(np.eye(4, dtype=np.float32)[None], len(names), axis=0)
        matrices[-1, 0, 3] = 0.1
        k = np.array([[41.35, 0, 20.123], [0, 39.65, 20.642], [0, 0, 1]], np.float32)
        rows = [
            SimpleNamespace(index=i, image_name=n, matrix=matrices[i], intrinsics=k)
            for i, n in enumerate(names)
        ]
        images = np.empty((len(names), 40, 40, 4), np.uint8)
        images[:] = np.array([120, 80, 25, 255], dtype=np.uint8)
        images[:, :3, :, 3] = 0
        images[6, :, :, :3] = 0
        train = rows[:6] + rows[7:]
        cached = {r.image_name: images[r.index] for r in train}
        args = (
            torch.from_numpy(matrices),
            torch.from_numpy(np.stack([k] * len(names))),
            1.0,
        )
        targets = SimpleNamespace(storage=torch.from_numpy(images))
        with patch.object(sys, "path", [str(SCRIPTS / "colab"), *sys.path]):
            with self.assertRaisesRegex(ValueError, "training images"):
                distant_seeds(targets, rows, *args)
            xyz, rgb, record = distant_seeds(targets, train, *args)
        pos, color, count = project_training_colors(train, cached, 40, 6.0)
        self.assertEqual(count, record["sampled_pixels"])
        self.assertEqual(len(pos), record["seeds"])
        np.testing.assert_allclose(pos, xyz, atol=3e-6)
        np.testing.assert_array_equal(color, rgb)

    def test_depth_warmup_includes_steps_without_observations(self):
        guide = SimpleNamespace(
            samples=np.array([[[1, 2, 3, 1]]]),
            active={"train"},
            index={"train": 0},
        )
        prior = Prior(guide)
        self.assertIsNone(
            prior.prior(SimpleNamespace(image_name="empty"), (0, 0, 8, 6))
        )
        with self.mx.stream(self.mx.cpu):
            value = prior.prior(SimpleNamespace(image_name="train"), (3, 4, 8, 6))
            self.assertEqual(value[1:3], (3, 4))
            self.assertAlmostEqual(value[-1], 0.06 * 2 / 300)

    def test_export_mask_applies_to_every_parameter(self):
        mx = self.mx
        guard = SimpleNamespace(
            report={
                "training": {
                    "calls": 0,
                    "scale_reductions": 0,
                    "opacity_suppressions": 0,
                }
            }
        )
        ix = np.arange(5)
        flags = np.array([False, False, True, False, False])
        correction = np.full(5, np.exp(-1), dtype=np.float32)
        with mx.stream(mx.cpu):
            model = SimpleNamespace(
                **{
                    k: mx.zeros((1, 5, *shape))
                    for k, shape in [
                        ("means", (3,)),
                        ("quats", (4,)),
                        ("log_scales", (3,)),
                        ("opacity_logits", ()),
                        ("features_dc", (1, 3)),
                        ("features_rest", (15, 3)),
                    ]
                }
            )
            model.means = mx.arange(15).reshape(1, 5, 3).astype(mx.float32)
            with patch(
                "benchmark_route_geometry.decisions",
                side_effect=[(ix, correction, flags), (ix, np.ones(5), flags)],
            ):
                apply_guard(model, guard, True)
            self.assertEqual({a.shape[1] for a in vars(model).values()}, {4})
            np.testing.assert_array_equal(np.array(model.means[0, :, 0]), [0, 3, 9, 12])
            np.testing.assert_allclose(np.array(model.log_scales), -1, atol=1e-6)
            self.assertTrue(mx.all(model.opacity_logits == 0).item())


if __name__ == "__main__":
    if sys.argv[1:] == ["--reference"]:
        case = GuardedRouteTests()
        case.setUp()
        case.check_reference()
    else:
        unittest.main()
