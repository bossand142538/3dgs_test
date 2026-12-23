"""Isolate the CUDA trainer's CPU-rendered fixture from PyCOLMAP's OpenMP runtime."""

import hashlib
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/colab"))
from train_data import View


class TrainingCheck(unittest.TestCase):
    def test_distant_seeds_ignore_held_out_and_masked_rgb(self):
        import torch
        from route_background import distant_seeds

        count = 12
        rgba = torch.full((count, 48, 48, 4), 180, dtype=torch.uint8)
        rgba[..., 3] = 255
        rgba[:, :, :6, 3] = 0
        targets = SimpleNamespace(storage=rgba)
        views = [View(i, f"a_mid/frame_{i + 1:05d}.jpg", None, None) for i in range(count)]
        train = [v for v in views if v.index != 6]
        matrices = torch.eye(4).expand(count, 4, 4)
        k = torch.tensor([[32., 0, 24], [0, 32, 24], [0, 0, 1]]).expand(count, 3, 3)
        with self.assertRaisesRegex(ValueError, "training"):
            distant_seeds(targets, views, matrices, k, 0.75, columns=32)
        expected = distant_seeds(targets, train, matrices, k, 0.75, columns=32)
        rgba[6, :, :, :3] = 0
        rgba[:, :, :6, :3] = 255
        xyz, rgb, report = distant_seeds(targets, train, matrices, k, 0.75, columns=32)
        self.assertGreater(len(xyz), 0)
        self.assertEqual(report["views"], count - 1)
        self.assertEqual(report["sampled_pixels"], (count - 1) * 48 * 42)
        np.testing.assert_array_equal(xyz, expected[0])
        np.testing.assert_array_equal(rgb, expected[1])
        np.testing.assert_array_equal(rgb, 180)
        np.testing.assert_allclose(np.linalg.norm(xyz, axis=1), report["radius"], rtol=1e-6)

    def test_cuda_objective_guard_checks_the_reference_before_switching(self):
        import torch
        from gpu_train_bench import loss_grad
        from gpu_train_conv import masked_ssim_reference
        from gpu_train_runtime import studio_reference
        from train import masked_ssim

        # Alter only the simulated device gradients. CPU autograd and
        # the independent finite difference remain unmodified.
        for broken, expected in (
            ((), "legacy"),
            (("legacy",), "nchw"),
            (("legacy", "nchw"), "legacy"),
            (("nchw",), "legacy"),
        ):
            calls = []

            def simulate(fn, p, t, m, half, calls=calls, broken=broken):
                score, grad = loss_grad(fn, p, t, m, half)
                name = "legacy" if fn is masked_ssim else "nchw"
                if calls and name in broken:
                    grad = 0.5 * grad
                calls.append(name)
                return score, grad

            report = {}
            with patch("gpu_train_bench.loss_grad", side_effect=simulate):
                chosen = studio_reference(torch.device("cpu"), report)
            self.assertEqual(report["ssim_reference"], expected)
            self.assertIs(
                chosen, masked_ssim_reference if expected == "nchw" else masked_ssim
            )
            for name, checks in report["ssim_reference_checks"].items():
                self.assertEqual(checks["vs_cpu"]["passed"], name not in broken)
                self.assertEqual(
                    checks["finite_difference"]["passed"], name not in broken
                )

    def test_perspective_mask_matches_original_camera(self):
        import torch

        # Use a known segmentation field, keeping this geometry check offline.
        weights = SimpleNamespace(
            meta={"categories": ["background", "person"]},
            transforms=lambda: SimpleNamespace(mean=[0.5] * 3, std=[0.5] * 3),
        )

        class Segment(torch.nn.Module):
            def forward(self, x):
                b, _, h, w = x.shape
                logits = torch.zeros(b, 2, h, w)
                logits[:, 1, :, : w // 2] = -10
                logits[:, 1, :, w // 2 :] = 10
                return {"out": logits}

        segmentation = SimpleNamespace(
            DeepLabV3_ResNet50_Weights=SimpleNamespace(DEFAULT=weights),
            deeplabv3_resnet50=lambda weights: Segment(),
        )
        with patch.dict(
            "sys.modules", {"torchvision.models.segmentation": segmentation}
        ):
            import prepare_masks

        for width, height in ((192, 108), (108, 192)):
            with TemporaryDirectory() as tmp:
                work = Path(tmp)
                source = work / "sfm/images/main/frame_00001.jpg"
                source.parent.mkdir(parents=True)
                Image.new("RGB", (width, height), "green").save(source)
                prepare_masks.mask_people(work, "cpu", perspective=True)
                with Image.open(work / "sfm/masks/main/frame_00001.jpg.png") as mask:
                    self.assertEqual(mask.size, (width, height))
                    self.assertEqual(mask.getpixel((width // 4, height // 2)), 255)
                    self.assertEqual(mask.getpixel((3 * width // 4, height // 2)), 0)

    def test_comparisons_and_gallery(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        import torch
        import train
        from gpu_train_runtime import studio_loss

        views = [
            View(i, f"main/frame_{i + 1:05d}.jpg", np.eye(4), np.eye(3), 48, 32)
            for i in range(10)
        ]
        for folder in ("images/main", "masks/main"):
            (self.work / folder).mkdir(parents=True)
        mask = np.full((32, 48), 255, dtype=np.uint8)
        mask[:, :16] = 0
        for view in views:
            Image.new("RGB", (48, 32), "white").save(
                self.work / "images" / view.image_name
            )
            Image.fromarray(mask).save(self.work / "masks" / (view.image_name + ".png"))
        with patch.object(torch.cuda, "mem_get_info", return_value=(0, 0)):
            targets = train.Targets(self.work, views, 48, hashlib.sha256())
        self.assertEqual(targets.storage.shape, (10, 32, 48, 4))
        self.assertAlmostEqual(targets.fractions[views[0].image_name], 2 / 3)
        targets.get = lambda v: (
            targets.storage[v.index, None, ..., :3].float() / 255,
            targets.storage[v.index, None, ..., 3:].float() / 255,
        )
        args = SimpleNamespace(size=48, out=self.work, studio=True)
        frame = torch.full((1, 32, 48, 3), 0.75)
        with patch.object(train, "render", return_value=(frame, None)):
            rows = train.evaluate(None, views[:1], targets, views, views, args, 3)
            train.viewer_thumbnails(None, views, views, views, args, 3)
        self.assertAlmostEqual(rows[0]["final_psnr"], -20 * np.log10(0.25), places=4)
        with Image.open(self.work / rows[0]["comparison"]) as photo:
            self.assertLess(max(photo.getpixel((2, 2))), 8)
        thumbs = sorted((self.work / "viewer-thumbs/main").glob("*.webp"))
        self.assertEqual(len(thumbs), 8)
        with Image.open(thumbs[0]) as photo:
            self.assertLess(abs(photo.getpixel((2, 2))[0] - 191), 4)
        self.assertIs(studio_loss(*targets.get(views[0]), {}), train.masked_ssim)


if __name__ == "__main__":
    unittest.main()
