"""Exercise real CPU image/IMU input and the portable CUDA reader's safe fallbacks."""

import hashlib
import os
import struct
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path[:0] = [str(SCRIPTS), str(SCRIPTS / "colab")]
from gpu_train_decode import select, stream, weights
from route_camera import gallery
from train_data import View, load_rgba
from x4.flight_direction import guided_rotations
from x4.flight_horizon import SENSOR, estimate, horizon, samples


class FlightTests(unittest.TestCase):
    def test_trailer_and_clock_alignment(self):
        with TemporaryDirectory() as temp:
            source = Path(temp) / "test.insv"
            # Three protobuf fields: model, first frame (us), and lens order.
            header = b"\x12\x0bInsta360 X4\xc0\x01\x00\x80\x05\x01"
            rows = np.zeros(3500, dtype=SENSOR)
            rows["clock"] = np.arange(len(rows)) * 1000
            rows["accel"] = [30720, 32768, 32768]
            size = len(rows.tobytes())
            items = struct.pack("<BBII", 1, 1, len(header), 0)
            items += struct.pack("<BBII", 3, 0, size, len(header))
            data = header + rows.tobytes() + items + struct.pack("<BBI", 0, 0, len(items))
            footer = bytes(32) + struct.pack("<II", len(data) + 72, 3) + bytes(32)
            source.write_bytes(b"test movie" + data + footer)
            clock = np.arange(0.25, 3.05, 0.25)
            poses = np.tile(np.eye(3), (len(clock), 1, 1))
            times, _ = samples(source, 0.5, 2.0)
            self.assertAlmostEqual(times[0], 0.25)
            self.assertLess(times[-1], 2.25)
            down, report = horizon(source, clock, poses)
            np.testing.assert_allclose(down, [0, 1, 0])
            self.assertEqual(report["captures"], len(clock))
            # Broken footer must fall back to camera-based orientation.
            source.write_bytes(source.read_bytes()[:-1])
            self.assertEqual(horizon(source, clock, poses), (None, None))

    def test_motion_rejection_and_world_orientation(self):
        times = np.arange(0, 6, 0.002)
        acc = np.tile([-2000, 0, 0], (len(times), 1))
        clock = np.arange(0, 6, 0.5)
        poses = np.tile(np.eye(3), (len(clock), 1, 1))
        poses[::2, 1:, 1:] *= -1
        with self.assertRaisesRegex(ValueError, "consistent"):
            estimate(times, acc, clock, poses)
        poses[2:, 1:, 1:] = np.eye(2)
        down, report = estimate(times, acc, clock, poses)
        np.testing.assert_allclose(down, [0, 1, 0])
        self.assertEqual(report["p90_deg"], 0)

    def test_guidance_keeps_handheld_view_level_and_matrices_orthogonal(self):
        ids = np.arange(1, 11)
        points = {
            i: SimpleNamespace(xyz=np.array([i % 8 - 3.5, i // 8 - 3.5, 8.0]))
            for i in range(64)
        }
        observations = [SimpleNamespace(point3D_id=i) for i in points]
        scene = SimpleNamespace(
            images={
                i: SimpleNamespace(
                    name=f"a_mid/frame_{i:05d}.jpg",
                    get_observation_points2D=lambda: observations,
                ) for i in ids
            },
            points3D=points,
        )
        rotations = np.tile(np.eye(3), (len(ids), 1, 1))
        rotations[0] = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]
        r, info = guided_rotations(
            scene, ids, np.zeros((len(ids), 3)), rotations, ids / 2,
            world_down=np.array([0., 1., 0.]),
        )
        self.assertGreaterEqual(info["coverageGuided"] + 0.05, info["coverageOriginal"])
        np.testing.assert_allclose(r[:, 1, 2], np.sin(np.radians(2)), atol=1e-12)
        np.testing.assert_allclose(np.linalg.det(r), 1.0, atol=1e-12)
        self.assertEqual(rotations[0, 1, 2], 1)

    def test_gallery_omits_neighboring_padding(self):
        views = [
            SimpleNamespace(image_name=f"{d}/frame_{i:05d}.jpg")
            for i in range(1, 30) for d in ("a_mid", "b_mid")
        ]
        picks = gallery(views, {"core_indices": list(range(5, 24))})
        self.assertEqual(len(picks), 8)
        self.assertEqual(picks[0].image_name, "a_mid/frame_00005.jpg")
        self.assertEqual(picks[-1].image_name, "a_mid/frame_00023.jpg")


class DecodeTests(unittest.TestCase):
    def test_separable_fixed_point_filter_matches_pillow_at_edges(self):
        size = 64
        rgb = np.random.default_rng(184).integers(0, 256, (128, 128, 3), dtype=np.uint8)
        rgb[:, :2] = 255
        rgb[-3:] = 0
        expected = np.asarray(Image.fromarray(rgb).resize((size, size), Image.Resampling.LANCZOS))
        coef = weights(size).astype(np.int64)
        index = np.clip(2 * np.arange(size)[:, None] + np.arange(12) - 5, 0, 2 * size - 1)
        found = rgb
        for _ in range(2):
            sums = np.einsum("nwkc,wk->nwc", found[:, index], coef)
            found = np.clip((sums + (1 << 21)) >> 22, 0, 255).astype("u1").transpose(1, 0, 2)
        np.testing.assert_array_equal(found, expected)

    def test_exact_batched_rgba_and_hash_order_including_partial_last_batch(self):
        with TemporaryDirectory() as tmp, ThreadPoolExecutor(2) as pool:
            base = Path(tmp)
            (base / "images").mkdir()
            (base / "masks").mkdir()
            rng = np.random.default_rng(22)
            for i in range(3):
                Image.fromarray(rng.integers(0, 256, (64, 64, 3), dtype="u1")).save(
                    base / "images" / f"{i}.jpg"
                )
                Image.fromarray(rng.integers(126, 130, (64, 64), dtype="u1")).save(
                    base / "masks" / f"{i}.jpg.png"
                )
            views = [View(i, f"{i%3}.jpg", None, None, 64, 64) for i in range(135)]
            # Isolate backend selection from timing noise on small test fixtures.
            seconds = iter([0, .01, 1, 2, 3, 3.1, 4, 4.1, 5, 6])
            report = {}
            with (
                patch.dict(os.environ, SPLAT_TARGETS="auto"),
                patch("gpu_train_decode.time", SimpleNamespace(monotonic=lambda: next(seconds))),
            ):
                read = select(base, views, 64, pool, load_rgba, report)
            self.assertEqual(report["method"], "opencv")
            self.assertEqual(report["exact_views"], 16)
            expected = hashlib.sha256()
            for view in views:
                expected.update(load_rgba(base, view, 64))
            found = hashlib.sha256()
            ids = []
            for view, rgba in stream(read, views):
                found.update(rgba)
                ids.append(view.index)
            self.assertEqual(ids, list(range(135)))
            self.assertEqual(found.digest(), expected.digest())
            # Unexpected mask representation takes the Pillow route for that batch.
            Image.new("RGB", (64, 64), "white").save(base / "masks/0.jpg.png")
            np.testing.assert_array_equal(read([views[0]])[0], load_rgba(base, views[0], 64))
            self.assertIn("fallback", report)
