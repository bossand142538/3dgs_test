"""Check route holdouts, exact model-input identity, and paired score aggregation."""

import hashlib
import json
import sys
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from benchmark_route_distant import Distant, project_training_colors
from benchmark_route_mac import (
    audit_targets,
    compare,
    held_times,
    matched_batches,
    ply_parameters,
    source_info,
)
from colab.route_seed_export import camera_digest
from colab.train_data import View, load_rgba
from x4.train_x4 import image_rgba


class RouteBenchmarkTests(unittest.TestCase):
    def test_exported_seed_projection_source_and_order(self):
        names = [f"a_mid/{i}.jpg" for i in range(1, 11)]
        intrinsics = np.array([[35, 0, 20], [0, 35, 20], [0, 0, 1]], np.float32)
        views = [
            View(i, name, np.eye(4, dtype=np.float32), intrinsics, 40, 40)
            for i, name in enumerate(names)
        ]
        views[-1].matrix[0, 3] = 1
        train = [v for v in views if v.image_name != names[6]]
        # The withheld frame is deliberately absent from the image cache.
        rgba = np.full((40, 40, 4), [100, 110, 130, 255], np.uint8)
        rgba[0, :, 3] = 0
        cache = {v.image_name: rgba for v in train}
        split = {"withheld": [names[6]], "fully_masked_views": []}
        matrices = np.stack([v.matrix for v in views])
        cameras = camera_digest(matrices, np.stack([v.intrinsics for v in views]))
        scale = float(np.percentile(np.abs(matrices[:, 0, 3]), 95)) * 1.1
        radius = 6 * scale
        points, colors, n = project_training_colors(train, cache, 40, radius)
        self.assertEqual(n, 9 * 39 * 40)
        self.assertGreater(len(points), 800)
        np.testing.assert_allclose(np.linalg.norm(points, axis=1), radius)
        np.testing.assert_array_equal(colors, np.full_like(colors, [100, 110, 130]))
        sparse_xyz = np.arange(12, dtype=np.float32).reshape(-1, 3)
        sparse_rgb = sparse_xyz.astype(np.uint8)
        ordered = np.array([2, 1, 3, 0])
        meta = {
            "source": "training views only",
            "grid": [512, 256],
            "views": 9,
            "radius": radius,
            "seeds": len(points),
            "sampled_pixels": n,
        }
        with TemporaryDirectory() as folder:
            path = Path(folder) / "seeds.npz"
            np.savez(
                path,
                scene_sha256="a" * 64,
                size=40,
                device="CUDA",
                xyz=points.astype(np.float32),
                rgb=colors,
                camera_sha256=cameras,
                train_order=np.array([v.image_name for v in train]),
                scene_scale=scale,
                metadata=json.dumps(meta),
                sparse_xyz=sparse_xyz[ordered],
                sparse_rgb=sparse_rgb[ordered],
            )
            a, b = sparse_xyz.copy(), sparse_rgb.copy()
            seed = Distant.load(path, views, 40, a, b, len(a))
            np.testing.assert_array_equal(a, sparse_xyz[ordered])
            np.testing.assert_array_equal(b, sparse_rgb[ordered])
            check = seed.validate(views, cache, 40, split, "a" * 64)
            self.assertEqual(check["position_color_agreement"], 1)
            self.assertEqual(check["reordered_sparse_rows"], 3)
            with self.assertRaisesRegex(ValueError, "different inputs"):
                seed.validate(views, cache, 40, split, "b" * 64)
            with self.assertRaisesRegex(ValueError, "calibration"):
                Distant.load(path, views, 48, a, b, len(a))
            with self.assertRaisesRegex(ValueError, "Sparse point"):
                Distant.load(path, views, 40, a, b[::-1].copy(), len(a))
            seed.rgb[:] = 30
            with self.assertRaisesRegex(ValueError, "agreement"):
                seed.validate(views, cache, 40, split, "a" * 64)
            seed.train_order[0] = names[6]
            with self.assertRaisesRegex(ValueError, "held-out"):
                seed.validate(views, cache, 40, split, "a" * 64)

    def test_compare_rig_frames_and_projected_point_counts(self):
        with TemporaryDirectory() as folder:
            data = Path(folder)
            frames = {"6": 84, "7": 90}
            times = {"6": 2.8, "7": 3.003}
            prep = {
                "source": "input.insv",
                "source_sha256": "a" * 64,
                "input_view_size": 960,
                "sample_fps": 2,
                "source_frames": frames,
                "registered_timestamps": times,
                "sparse_points": 42,
                "stereo_seeds": False,
                "projected_views": 2,
            }
            block = {
                "source_frames": frames,
                "timestamps": times,
                "sparse_points": 42,
                "projected_points": 38,
                "projected_views": 2,
            }
            (data / "preparation.json").write_text(json.dumps(prep))
            views = [SimpleNamespace(image_name=f"a/{i}.jpg") for i in frames]

            def describe():
                (data / "block.json").write_text(json.dumps(block))
                return source_info(data, views, 38, data / "seeds.npz")

            self.assertEqual(describe()["held_source_frames"], {"7": 90})
            block["timestamps"] = {"6": 2.8, "7": 3.4}
            with self.assertRaisesRegex(ValueError, "manifest disagree"):
                describe()

    def test_matched_sampler_order_including_final_partial_epoch(self):
        sampler = SimpleNamespace(frame_count=7, batch_size=1)

        def batches(current, steps):
            for _ in range(steps):
                yield [current.order[current.position]]
                current.position += 1

        order = list(matched_batches(sampler, 17, batches))
        for step, batch in enumerate(order):
            epoch, offset = divmod(step, 7)
            self.assertEqual(
                batch, [np.random.default_rng(1451 + epoch).permutation(7)[offset]]
            )
        self.assertEqual((sampler.epoch, sampler.position), (2, 3))

    def test_cuda_ply_preserves_quaternion_and_sh_channel_order(self):
        from export_scene import export_ply

        with TemporaryDirectory() as root:
            folder = Path(root)
            source = folder / "model.npz"
            output = folder / "scene.ply"
            rng = np.random.default_rng(7)
            names = (
                "means",
                "quats_wxyz",
                "log_scales",
                "features_dc",
                "features_rest",
                "opacity_logits",
            )
            params = {
                key: rng.random((1, 8, *shape), dtype=np.float32)
                for key, shape in zip(
                    names, ((3,), (4,), (3,), (3,), (15, 3), ()), strict=True
                )
            }
            np.savez(source, **params, active_sh_degree=3)
            export_ply(source, output)
            degree, arrays = ply_parameters(output, 8)
            self.assertEqual(degree, 3)
            for k, a in zip(names, arrays, strict=True):
                np.testing.assert_array_equal(a, params[k][0])
            with self.assertRaisesRegex(ValueError, "PLY count"):
                ply_parameters(output, 9)

    def test_dropped_frames_do_not_move_holdout(self):
        views = [
            SimpleNamespace(image_name=f"a/frame_{i:05d}.jpg")
            for i in (14, 16, 18, 20, 23, 33)
        ]
        self.assertEqual(held_times(views), [20, 33])
        with self.assertRaises(ValueError):
            held_times(views[:3])

    def test_cuda_signature_includes_invalid_and_unused_views(self):
        with TemporaryDirectory() as folder:
            data = Path(folder)
            (data / "images/a").mkdir(parents=True)
            (data / "masks/a").mkdir(parents=True)
            views, cached = [], {}
            expected = hashlib.sha256(b"geometry")
            for t in (6, 7, 8, 20):
                name = f"a/{t}.jpg"
                view = View(len(views), name, np.eye(4), np.eye(3), 6, 6)
                views.append(view)
                cam = SimpleNamespace(
                    image_name=name, image_path=data / "images" / name
                )
                rgb = np.random.default_rng(t).integers(
                    0, 256, (6, 6, 3), dtype=np.uint8
                )
                mask = np.tile([0, 127, 128, 255, 255, 255], (6, 1)).astype(np.uint8)
                if t == 8:
                    mask.fill(0)
                Image.fromarray(rgb).save(cam.image_path)
                Image.fromarray(mask).save(data / "masks" / (name + ".png"))
                if t in (6, 7):
                    cached[name] = image_rgba(cam, 3, 3, data / "masks")
                expected.update(load_rgba(data, view, 3))
            split = {
                "train_views": 1,
                "fully_masked_views": ["a/8.jpg"],
                "scored": ["a/7.jpg"],
                "withheld": ["a/7.jpg", "a/20.jpg"],
            }

            def audit():
                return audit_targets(
                    data, views, 3, hashlib.sha256(b"geometry"), split, cached
                )

            report = audit()
            self.assertEqual(report["scene_sha256"], expected.hexdigest())
            self.assertEqual(
                report["scored_rgba_sha256"],
                hashlib.sha256(cached["a/7.jpg"]).hexdigest(),
            )
            self.assertEqual(report["scored_valid_pixels"], 6)
            cached["a/7.jpg"][0, 0, 3] = 255
            with self.assertRaisesRegex(ValueError, "loaders disagree"):
                audit()
            split["withheld"].pop()
            with self.assertRaisesRegex(ValueError, "capture split"):
                audit()

    def reports(self):
        mac = {
            "scene_sha256": "e" * 64,
            "size": 960,
            "height": 960,
            "steps": 8000,
            "train_views": 1500,
            "total_registered_views": 1503,
            "total_withheld_views": 3,
            "scored_views": 3,
            "holdout_capture_indices": [7, 20],
            "fully_masked_views": [],
            "training_seconds": 80,
            "metrics": {"final_psnr": 25.0, "final_ssim": 0.75},
            "evaluations": [
                {
                    "name": n,
                    "capture": t,
                    "valid_pixel_fraction": 0.8,
                    "final_psnr": 25.0,
                    "final_ssim": 0.75,
                }
                for n, t in [("a/7.jpg", 7), ("b/7.jpg", 7), ("a/20.jpg", 20)]
            ],
        }
        cuda = deepcopy(mac)
        cuda.update(width=960, training_seconds=40)
        cuda["evaluations"].reverse()
        cuda["evaluations"][0]["final_psnr"] += 3
        cuda["metrics"]["final_psnr"] += 1
        return mac, cuda

    def test_join_by_name_and_balance_directions(self):
        report = compare(*self.reports())
        self.assertEqual(report["optimization_speedup"], 2)
        pooled = report["valid_pixel_metrics"]
        self.assertEqual(pooled["mlx"]["valid_pixels"], 3 * 960 * 960 * 0.8)
        self.assertAlmostEqual(pooled["mlx"]["pooled_psnr_db"], 25.0)
        self.assertAlmostEqual(
            pooled["cuda"]["pooled_psnr_db"],
            -10 * np.log10((2 * 10**-2.5 + 10**-2.8) / 3),
        )
        self.assertLess(pooled["cuda"]["pooled_psnr_db"], 26.0)
        self.assertAlmostEqual(pooled["cuda"]["pixel_weighted_ssim"], 0.75)
        delta = report["cuda_minus_mlx"]["psnr_delta_db"]
        self.assertEqual(
            delta,
            {
                "mean": 1.0,
                "median": 0.0,
                "equal_capture_weight_mean": 1.5,
                "positive_views": 1,
            },
        )

    def test_comparison_rejects_different_inputs(self):
        mac, cuda = self.reports()
        mac["scored_valid_pixels"] = 1
        with self.assertRaisesRegex(ValueError, "decoded mask count"):
            compare(mac, cuda)
        for field in ("scene_sha256", "steps", "height", "train_views"):
            with self.subTest(field=field):
                mac, cuda = self.reports()
                cuda[field] = None
                with self.assertRaisesRegex(ValueError, field):
                    compare(mac, cuda)
        for field, value in [
            ("name", "a/21.jpg"),
            ("capture", 8),
            ("valid_pixel_fraction", 0.79),
        ]:
            with self.subTest(field=field):
                mac, cuda = self.reports()
                cuda["evaluations"][0][field] = value
                with self.assertRaises(ValueError):
                    compare(mac, cuda)

    def test_comparison_rejects_different_depth_guides(self):
        mac, cuda = self.reports()
        geometry = {
            "physical_camera_centers": 300,
            "seed_rows_after": 88000,
            "near_plane": 0.06,
            "depth_supervision": {
                "stage_size": 960,
                "training_views": 1500,
                "views_with_depth": 1498,
                "selected_observations": 32356,
            },
        }
        mac.update(geometry_version=1, camera_geometry=geometry)
        with self.assertRaisesRegex(ValueError, "policies differ"):
            compare(mac, cuda)
        cuda.update(geometry_version=1, camera_geometry=deepcopy(geometry))
        self.assertEqual(compare(mac, cuda)["geometry_version"], 1)
        cuda["camera_geometry"]["distant"] = {"count": 25000}
        with self.assertRaisesRegex(ValueError, "distant initialization"):
            compare(mac, cuda)
        del cuda["camera_geometry"]["distant"]
        cuda["camera_geometry"]["depth_supervision"]["selected_observations"] += 100
        with self.assertRaisesRegex(ValueError, "depth guide"):
            compare(mac, cuda)

    def test_distant_requires_projection_agreement_and_same_growth_range(self):
        mac, cuda = self.reports()
        geometry = {
            "physical_camera_centers": 300,
            "seed_rows_after": 88000,
            "near_plane": 0.06,
            "near_growth_range": 1.7,
            "depth_supervision": {
                "stage_size": 960,
                "training_views": 1500,
                "views_with_depth": 1498,
                "selected_observations": 32356,
            },
            "distant": {"seeds": 37443, "radius": 100},
        }
        for report in (mac, cuda):
            report.update(geometry_version=2, camera_geometry=deepcopy(geometry))
        cuda["scene_scale"] = 12.0
        with self.assertRaisesRegex(ValueError, "not verified"):
            compare(mac, cuda)
        mac["distant_check"] = {
            "cuda_seeds": 37443,
            "position_color_agreement": 0.999,
            "scene_scale": 12.0,
        }
        self.assertEqual(compare(mac, cuda)["distant_check"], mac["distant_check"])
        mac["camera_geometry"]["near_growth_range"] = 2.1
        with self.assertRaisesRegex(ValueError, "not verified"):
            compare(mac, cuda)
        mac["camera_geometry"]["near_growth_range"] = 1.7
        mac["distant_check"]["position_color_agreement"] = 0.90
        with self.assertRaisesRegex(ValueError, "not verified"):
            compare(mac, cuda)


if __name__ == "__main__":
    unittest.main()
