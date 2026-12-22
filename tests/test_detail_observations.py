"""The high-resolution pass must use the exact registered exposures."""

import io
import shutil
import subprocess
import sys
import unittest
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import cv2
import numpy as np
import pycolmap

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from detail_views import (
    exposures,
    filter_options,
    perspective_map,
    read_ppm,
    selection_filter,
    validate_clock,
)
from observation_manifest import observations, record, verify_job
from scene_pipeline import schedule
from source_clock import record_times, timestamp_flags
from verify_scene import digest, write_json
from x4.lens_projection import make_maps
from x4.train_x4 import with_observations


@dataclass
class Camera:
    image_name: str
    image_path: Path
    raw_width: int
    raw_height: int
    K: np.ndarray


class ObservationTests(unittest.TestCase):
    def test_sensor_and_pose_resolutions_are_independent(self):
        normal = SimpleNamespace(width=1920, height=1080)
        vertical = SimpleNamespace(width=1080, height=1920)
        old = schedule(normal, False, "detail", None, 448, source_edge=3840)
        full = schedule(normal, False, "ultra", None, 448, source_edge=3840)
        self.assertEqual(full.base, old.base)
        self.assertEqual(full.stereo, old.stereo)
        self.assertGreater(full.detail_steps, old.detail_steps)
        self.assertTrue(full.original_views)
        self.assertEqual(full.detail, (2880, 1620))
        self.assertEqual(
            schedule(vertical, False, "ultra", 2560, 448, source_edge=3840).detail, (1440, 2560)
        )
        self.assertEqual(
            schedule(normal, False, "ultra", 2880, 448, source_edge=1280).detail, (1280, 720)
        )
        rig = schedule(SimpleNamespace(width=1152, height=1152), True, "ultra", None, 104)
        self.assertEqual(rig.detail, (1792, 1792))
        self.assertEqual(rig.base, (704, 704))
        self.assertTrue(rig.loop_peers)
        self.assertLessEqual(rig.detail_steps, 6200)
        nominal = schedule(normal, False, "ultra", None, 99, source_edge=3840, decoded=False)
        self.assertFalse(nominal.original_views)
        self.assertEqual(nominal.detail, (1920, 1080))

    def test_vfr_and_missing_poses(self):
        record = dict(
            sourceFrames=[2, 3, 4, 12],
            indices=[2, 4, 6, 9],
            times=[0, 0.035, 0.067, 0.327],
            startTime=0.125,
        )
        rows = exposures(record, {2, 4, 9})
        self.assertEqual(rows, [(2, 2, 0.125), (4, 3, 0.16), (9, 12, 0.452)])
        self.assertEqual(selection_filter(rows), "select='(between(n,1,2)+eq(n,11))'")
        self.assertEqual(exposures(dict(record, paired=True), {1, 3})[1], (3, 4, 0.192))
        with self.assertRaises(ValueError):
            exposures(record, {1, 2, 4})
        with self.assertRaises(ValueError):
            exposures(dict(record, sourceFrames=[2, 2, 4, 12]), {2, 4})
        with TemporaryDirectory() as root:
            path = Path(root) / "clock"
            with self.assertRaises(ValueError):
                validate_clock(path, rows)
            valid = "1 125 1/1000\n2 160 1/1000\n11 452 1/1000\n"
            path.write_text(valid)
            validate_clock(path, rows)
            for mismatch in (valid.replace("11 452", "10 452"), valid.replace("452", "453")):
                path.write_text(mismatch)
                with self.assertRaisesRegex(ValueError, "mismatch"):
                    validate_clock(path, rows)

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg required")
    def test_short_and_long_selection_preserve_exact_source_frames(self):
        if not timestamp_flags():
            self.skipTest("FFmpeg has no source clock")
        with self.assertRaises(ValueError):
            selection_filter([])
        for count in (23, 18000):
            with self.subTest(count=count), TemporaryDirectory() as root:
                clock = Path(root) / "source.pts"
                selected = [n for n in range(count) if n % 7 in (1, 2, 5) or n == count - 1]
                rows = [(i, n + 1, n / 30) for i, n in enumerate(selected)]
                options = filter_options(selection_filter(rows), clock)
                self.assertEqual(options[0] == "-vf", count == 23)
                subprocess.run(
                    [
                        "ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi",
                        "-i", f"nullsrc=s=16x16:r=30:d={count / 30}",
                        *options, "-fps_mode", "passthrough", *record_times(clock),
                        "-f", "null", "-",
                    ],
                    check=True,
                )
                validate_clock(clock, rows)

    def test_decode_truncation_is_fatal(self):
        header = b"P6\n3 2\n255\n"
        data = header + bytes(range(18))
        image = read_ppm(io.BytesIO(data))
        self.assertEqual(image.shape, (2, 3, 3))
        self.assertEqual(image[1, 2, 2], 17)
        for clipped in (b"", header, data[:-1]):
            with self.assertRaises(EOFError):
                read_ppm(io.BytesIO(clipped))

    def test_preserves_principal_ray_and_orientation(self):
        camera = pycolmap.Camera.create_from_model_name(1, "PINHOLE", 32, 48, 32)
        result = perspective_map(camera, camera, (96, 64), (48, 32))
        xy, _ = cv2.convertMaps(*result, cv2.CV_32FC2)
        np.testing.assert_allclose(xy[10, 20], [40.5, 20.5], atol=0.032)
        self.assertEqual(camera.width, 48)
        with self.assertRaises(ValueError):
            perspective_map(camera, camera, (32, 48), (48, 32))

    def test_pinhole_sampling_scales_across_both_lenses(self):
        params = [456, 453, 802, 799, 0.01, -0.03, 0.009, 0.001]
        a, b = (make_maps(params, side) for side in (33, 99))
        self.assertEqual(len(a), 5)
        for name in a:
            old, _ = cv2.convertMaps(*a[name][0], cv2.CV_32FC2)
            new, _ = cv2.convertMaps(*b[name][0], cv2.CV_32FC2)
            np.testing.assert_allclose(old, new[1::3, 1::3], atol=0.033)
            np.testing.assert_array_equal(a[name][2], b[name][2][1::3, 1::3])

    def test_native_sensor_size_is_independent_of_virtual_grid_and_masks(self):
        params = [444, 446, 800, 802, 0.05, 0.012, -0.010, 0.0008]
        a, b = [make_maps(params, 97, sensor_side=n) for n in (3840, 2880)]
        for name, (large, mask, valid) in a.items():
            small, other, safe = b[name]
            u, _ = cv2.convertMaps(*large, cv2.CV_32FC2)
            v, _ = cv2.convertMaps(*small, cv2.CV_32FC2)
            np.testing.assert_allclose((u[valid] + 0.5) * 0.75, v[valid] + 0.5, atol=0.032)
            self.assertTrue((np.abs(mask - other) <= 1).all())
            self.assertLess(np.mean(valid != safe), 0.002)

    def test_image_path_hash_calibration_and_exposure_proof(self):
        with TemporaryDirectory() as root:
            work = Path(root)
            folder = work / "observations"
            names = ["a_mid/frame_00001.jpg", "b_mid/frame_00001.jpg"]
            for item in names:
                path = folder / "images" / item
                path.parent.mkdir(parents=True)
                self.assertTrue(cv2.imwrite(str(path), np.full((8, 8, 3), 170, np.uint8)))
            for path in (
                "sfm/calibrated-rig.json",
                "colmap/sparse/cameras.bin",
                "colmap/sparse/images.bin",
                "source.insv",
            ):
                target = work / path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(path.encode())
            source = work / "source.insv"
            write_json(
                work / "sampling.json",
                dict(clock="decoded", paired=True, sourceFrames=[56], startTime=0, times=[0.55]),
            )
            key = record(folder, source, work, [(1, 56, 0.55)], names)
            write_json(
                folder / "summary.json", dict(views=2, width=8, height=8, manifestSHA256=key)
            )
            write_json(work / "schedule.json", dict(original_views=True, detail=[8, 8]))
            (work / "detail").mkdir()
            write_json(
                work / "detail/split.json",
                dict(observationManifest=key, total_registered_views=2, withheld=names),
            )
            verify_job(work, digest(source))
            cam = Camera(names[0], work / "old", 4, 4, np.eye(3))
            view = with_observations([cam], folder, (8, 8))[0]
            self.assertEqual(view.image_path, folder / "images" / cam.image_name)
            self.assertEqual(view.raw_width, 8)
            self.assertIs(view.K, cam.K)
            self.assertEqual(cam.raw_width, 4)
            with self.assertRaises(ValueError):
                observations(folder, (10, 10))
            with self.assertRaises(ValueError):
                verify_job(work, "different")
            for path in [
                folder / "manifest.json",
                folder / "images" / names[0],
                work / "colmap/sparse/cameras.bin",
            ]:
                before = path.read_bytes()
                path.write_bytes(before + b"changed")
                with self.assertRaises(ValueError):
                    verify_job(work, digest(source))
                path.write_bytes(before)


if __name__ == "__main__":
    unittest.main()
