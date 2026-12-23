"""Local checks for Studio's native NVIDIA worker without a Colab runtime or Drive."""

import importlib.util
import json
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np
import pycolmap as pc
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/colab"))
import studio_perspective as perspective
import studio_worker as worker
from large_prepare_media import decode_select
from train_data import View, flight, load_rgba, load_scene, split_cameras


def recording(n=1, seconds=31):
    return {"streams": [{"duration": str(seconds), "avg_frame_rate": "30000/1001"}] * n}


class WorkerTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.work = self.root / "work"
        self.drive = self.root / "drive"

    def test_presets_respect_clip_clock_and_capture_budget(self):
        for n, expected in ((1, 48), (2, 36)):
            plan = worker.make_plan(recording(n), "quick", start=1)
            self.assertEqual(
                (plan.duration_seconds, plan.limit, plan.view_size), (12, expected, 512)
            )
            plan = worker.make_plan(
                recording(n), "balanced", start=20.5, duration=30, fps=4, size=704
            )
            self.assertEqual(
                (plan.duration_seconds, plan.limit, plan.view_size), (10.5, 42, 704)
            )
        long = worker.make_plan(recording(2, 900), "quality")
        self.assertEqual(long.limit, 320)
        self.assertAlmostEqual(long.limit / long.fps, 900)
        for field, value in (
            ("fps", 9),
            ("start", 32),
            ("duration", float("nan")),
            ("size", 0),
        ):
            with self.assertRaises(ValueError):
                worker.make_plan(recording(), "quick", **{field: value})

    def test_retry_requires_same_source_bytes_and_settings(self):
        source = self.root / "a.mp4"
        source.write_bytes(b"first")
        plan = worker.make_plan(recording(), "quick")
        worker.reserve_run(source, self.work, self.drive, plan)
        worker.reserve_run(source, self.work, self.drive, plan)
        with self.assertRaises(ValueError):
            worker.reserve_run(
                source, self.work, self.drive, worker.make_plan(recording(), "quality")
            )
        source.write_bytes(b"other")
        with self.assertRaises(ValueError):
            worker.reserve_run(source, self.work, self.drive, plan)
        other = self.root / "old-results"
        other.mkdir()
        (other / "scene.ply").write_bytes(b"old")
        with self.assertRaises(ValueError):
            worker.reserve_run(source, self.root / "new", other, plan)
        self.assertEqual((other / "scene.ply").read_bytes(), b"old")

    @unittest.skipUnless(
        shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires FFmpeg"
    )
    def test_ffmpeg_samples_bounded_real_frames_in_both_paths(self):
        source = self.root / "small.mp4"
        command = [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=128x96:r=20:d=4",
            "-threads",
            "1",
            "-c:v",
            "mpeg4",
            str(source),
        ]
        subprocess.run(command, check=True)
        info = worker.probe(source)
        plan = worker.make_plan(info, "quick", start=1.25, duration=1.25, fps=4)
        count, decoder = perspective.decode(
            source, self.work, info["streams"][0], plan, False
        )
        self.assertEqual((count, decoder), (5, "software"))
        pair = self.root / "dual.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(source),
                "-map",
                "0:v:0",
                "-map",
                "0:v:0",
                "-c",
                "copy",
                str(pair),
            ],
            check=True,
        )
        with patch.dict("os.environ", CUDA_VISIBLE_DEVICES=""):
            chosen, _ = decode_select(
                pair,
                self.work,
                info["streams"][0],
                1,
                5,
                4,
                offset_seconds=1.25,
                duration_seconds=1.25,
                studio_selection=True,
            )
        self.assertEqual(sorted(chosen), [1, 2, 3, 4, 5])
        for n, frame in chosen.items():
            self.assertTrue(1.25 + (n - 1) / 4 <= frame["time"] < 1.25 + n / 4)
            a = (self.work / "raw/a" / f"{n:04d}.jpg").read_bytes()
            self.assertEqual(a, (self.work / "raw/b" / f"{n:04d}.jpg").read_bytes())

    def test_flight_uses_offset_pts_and_full_physical_holdouts(self):
        views = []
        for i in range(1, 105):
            for lens in ("a", "b"):
                for direction in ("mid", "left", "right", "up", "down"):
                    pose = np.eye(4)
                    pose[0, 3] = -i
                    name = f"{lens}_{direction}/frame_{i:05d}.jpg"
                    views.append(View(len(views), name, pose, np.eye(3)))
        train, val, held = split_cameras(views, 13, 80)
        self.assertEqual((len(train), len(val), len(held)), (960, 80, 80))
        held_ids = {int(Path(v.image_name).stem[-5:]) for v in held}
        self.assertEqual(held_ids, set(range(7, 105, 13)))
        self.assertTrue(
            all(int(Path(v.image_name).stem[-5:]) not in held_ids for v in train)
        )
        timestamps = {"1": 5.25, "2": 5.5, "3": 6.25}
        matrices, direction, indices = flight(views[:30], 3, 24, timestamps)
        self.assertEqual((len(matrices), direction, indices), (25, "a_mid", [1, 3]))
        np.testing.assert_allclose(matrices[6], views[10].matrix)
        with self.assertRaises(ValueError):
            flight(views[:30], 3, 24, dict(timestamps, **{"2": 5.25}))

    def synthetic(self, width=160, height=96, count=6):
        model = pc.synthesize_dataset(
            pc.SyntheticDatasetOptions(
                num_rigs=1,
                num_cameras_per_rig=1,
                num_frames_per_rig=count,
                num_points3D=60,
                track_length=count,
                camera_width=width,
                camera_height=height,
                camera_params=[max(width, height) * 1.2, width / 2, height / 2, 0.05],
            )
        )
        for i, image in enumerate(model.images.values(), 1):
            image.name = f"main/frame_{i:05d}.jpg"
        return model

    def test_global_quality_gate_and_incremental_recovery(self):
        for n, selected in ((6, "global"), (4, "incremental")):
            root = self.root / str(n)
            root.mkdir()
            profile = {}
            with (
                patch.object(
                    pc, "global_mapping", return_value={0: self.synthetic(count=n)}
                ),
                patch.object(
                    pc, "incremental_mapping", return_value={0: self.synthetic()}
                ) as recover,
            ):
                result = perspective.map_cameras(
                    root, 6, 1, False, lambda _name, fn, *args: fn(*args), profile
                )
            self.assertEqual(result.num_reg_images(), 6)
            self.assertEqual(recover.called, n == 4)
            self.assertEqual(profile["selected_mapper"], selected)
            json.dumps(profile, allow_nan=False)

    def test_radial_projection_agrees_with_colmap_pixel_centres(self):
        for w, h in [(160, 96), (96, 160)]:
            model = self.synthetic(w, h)
            camera = next(iter(model.cameras.values()))
            target, maps = perspective.pinhole_maps(camera, 128)
            base, fraction = maps["main"][0]
            u, v = cv2.convertMaps(base, fraction, cv2.CV_32FC1)
            xy = np.array([[1, 1], [4, 18], [target.width - 2, target.height - 2]])
            rays = target.cam_from_img(xy + 0.5)
            raw = camera.img_from_cam(np.column_stack((rays, np.ones(len(xy))))) - 0.5
            mapped = np.stack([u[xy[:, 1], xy[:, 0]], v[xy[:, 1], xy[:, 0]]], axis=-1)
            np.testing.assert_allclose(raw, mapped, atol=1 / 64 + 1e-5)
            projected = perspective.pinhole_model(model, target)
            self.assertEqual(projected.num_points3D(), model.num_points3D())
            self.assertLess(projected.compute_mean_reprojection_error(), 1e-5)
            self.assertEqual(camera.model_name, "SIMPLE_RADIAL")

    def test_training_shapes_masks_and_intrinsics_remain_consistent(self):
        for w, h in ((160, 96), (96, 160), (128, 128)):
            root = self.root / str(w)
            sfm, data = root / "sfm", root / "colmap"
            model = self.synthetic(w, h)
            for folder in ("images/main", "masks/main"):
                (sfm / folder).mkdir(parents=True)
            for im in model.images.values():
                Image.new("RGB", (w, h), "green").save(sfm / "images" / im.name)
                mask = np.zeros((h, w), dtype="uint8")
                mask[:, : w // 2] = 255
                Image.fromarray(mask).save(sfm / "masks" / (im.name + ".png"))
            perspective.project(sfm, data, model, 128, False, {})
            views, _, _, _ = load_scene(data, 96, None)
            view = views[0]
            width, height = view.dimensions(96)
            self.assertEqual(max(width, height), 96)
            self.assertEqual(width > height, w > h)
            camera = next(iter(pc.Reconstruction(data / "sparse").cameras.values()))
            k = (
                np.diag([width / camera.width, height / camera.height, 1])
                @ camera.calibration_matrix()
            )
            np.testing.assert_allclose(view.intrinsics, k, rtol=1e-6)
            rgba = load_rgba(data, view, 96)
            self.assertEqual(rgba.shape, (height, width, 4))
            self.assertEqual(rgba[height // 2, 3, 3], 255)
            self.assertEqual(rgba[height // 2, -4, 3], 0)
            train, val, _ = split_cameras(views, 13, 24)
            self.assertEqual((len(train), len(val)), (5, 1))
            self.assertEqual(flight(views, 3)[1], "main")

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
    def test_masked_comparison_and_render_only_thumbnails(self):
        # PyCOLMAP and PyTorch ship separate OpenMP runtimes on macOS.
        # Mirror the production trainer, which runs as an independent process.
        subprocess.run(
            [sys.executable, Path(__file__).with_name("colab_training_smoke.py")],
            check=True,
        )

    @unittest.skipUnless(
        importlib.util.find_spec("torchvision") and importlib.util.find_spec("torch"),
        "requires PyTorch and torchvision",
    )
    def test_mask_pipeline_subprocess(self):
        # The real segmentation worker also loads Torch outside PyCOLMAP's process.
        subprocess.run(
            [sys.executable, Path(__file__).with_name("colab_mask_smoke.py")],
            check=True,
        )

    def test_drive_preserves_model_when_viewer_is_interrupted(self):
        source = self.root / "test.mp4"
        source.write_bytes(b"test data")
        plan = worker.make_plan(recording(2), "quick")
        worker.reserve_run(source, self.work, self.drive, plan)
        prep = {"sample_fps": 3, "stereo_seeds": False}
        out = self.work / "result"

        def fake_train(command, check):
            self.assertTrue(check)
            self.assertIn("--studio", command)
            for filename in ("scene.ply", "preview.mp4", "split.json"):
                (out / filename).write_bytes(b"model")
            (out / "quality.json").write_text(
                json.dumps(
                    {
                        "metrics": {"final_psnr": 20.2},
                        "scored_views": 1,
                        "gaussian_count": 85,
                        "evaluations": [{"comparison": "comparisons/000.jpg"}],
                    }
                )
            )
            (out / "comparisons").mkdir(exist_ok=True)
            (out / "comparisons/000.jpg").write_bytes(b"jpeg")

        def stage(_name, fn, *args, **kwargs):
            return fn(*args, **kwargs)

        with (
            patch.object(worker.subprocess, "run", side_effect=fake_train),
            patch("publish.publish", side_effect=RuntimeError("interrupted")),
            self.assertRaisesRegex(RuntimeError, "interrupted"),
        ):
            worker.train_and_publish(source, self.work, self.drive, plan, prep, stage)
        self.assertEqual((self.drive / "scene.ply").read_bytes(), b"model")
        self.assertFalse((self.drive / "viewer.html").exists())

        def fake_publish(*_):
            for name in ("viewer-stream.html", "viewer.html", "scene.spz"):
                (out / name).write_bytes(b"content")

        with (
            patch.object(worker.subprocess, "run", side_effect=fake_train),
            patch("publish.publish", side_effect=fake_publish),
        ):
            _, sizes = worker.train_and_publish(
                source, self.work, self.drive, plan, prep, stage
            )
        for name, size in sizes.items():
            self.assertEqual((self.drive / name).stat().st_size, size)
        self.assertEqual(sizes["scene.spz"], 7)
        self.assertEqual(sizes["viewer.html"], 7)


if __name__ == "__main__":
    unittest.main()
