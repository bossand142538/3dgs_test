"""Geometry gates must hold without any object or scene labels."""

import json
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from sensor_comparison import RigComparison, rig_coordinates
from x4.lens_projection import ROTS
from x4.refine_lenses import accept, check_review, plausible, triangulate_others


class LensValidationTest(unittest.TestCase):
    def test_leave_one_out_reprojection_excludes_its_own_ray(self):
        target = np.array([0.12, -0.18, 2.1])
        eyes = np.array([[v, 0, 0] for v in (-0.4, -0.2, 0.2, 0.4)])
        rays = target - eyes
        rays[1, 0] += 0.1
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        points, ok = triangulate_others(eyes, rays, np.zeros(4, int))
        self.assertTrue(ok.all())
        np.testing.assert_allclose(points[1], target, atol=1e-11)
        self.assertGreater(np.linalg.norm(points[3] - target), 0.005)
        _, ok = triangulate_others(eyes, np.repeat(rays[:1], len(rays), axis=0), np.zeros(4, int))
        self.assertFalse(ok.any())

    def test_factory_values_are_kept_if_either_lens_lacks_support(self):
        full = dict(count=700, median=1.0, rms=1.3, p90=1.9)
        before = dict(a=full, b=full)
        good = dict(full, median=0.9, rms=1.23)
        self.assertTrue(accept(before, dict(a=good, b=good)))
        for bad in (
            full,
            dict(good, p90=2.15),
            dict(good, count=699),
            dict(good, rms=float("nan")),
            dict(good, median=-1.0),
        ):
            self.assertFalse(accept(before, dict(a=bad, b=good)))
        self.assertFalse(accept(before, dict(a=good)))
        small = dict(good, count=88)
        self.assertFalse(accept(dict(a=dict(full, count=88), b=full), dict(a=small, b=good)))

    def test_lens_review_requires_both_lenses_and_the_same_reserved_times(self):
        base = dict(count=700, median=1.0, rms=1.3, p90=1.9)
        improved = dict(base, median=0.9, rms=1.23)
        review = dict(
            applied=True,
            registered=28,
            withheld=[5, 18],
            reservedTracks=140,
            before=dict(a=base, b=base),
            after=dict(a=improved, b=improved),
            factory=1.0,
            refitted=0.9,
        )
        check_review(review, {18, 5})
        check_review(dict(applied=False), {5})
        for change in (
            dict(withheld=[5]),
            dict(reservedTracks=30),
            dict(after=dict(a=improved, b=base)),
            dict(refitted=1.01),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                check_review(dict(review, **change), {5, 18})

    def test_resist_extreme_lens_corrections(self):
        raw = [440, 440, 800, 800, 0.05, 0.01, -0.01, 0.0008]
        self.assertTrue(plausible(raw, [439, 442, *raw[2:]]))
        for p in (
            [420, *raw[1:]],
            [*raw[:-1], -0.3],
            [*raw[:-1], np.nan],
            [*raw[:2], 814, *raw[3:]],
        ):
            self.assertFalse(plausible(raw, p))

    def test_identical_lens_grid_bypasses_only_colour_resampling(self):
        raw = [440.0, 441.0, 800, 800, 0.05, 0.01, -0.01, 0.0008]
        k = np.array([[11.0, 0, 12], [0, 11.0, 12], [0, 0, 1]])
        size = (24, 24)
        pixels = np.random.default_rng(823).random((24, 24, 3), dtype=np.float32)
        with TemporaryDirectory() as temp, patch.object(RigComparison, "common_pixels"):
            first, second = Path(temp) / "first", Path(temp) / "second"
            for root in (first, second):
                cameras = []
                for lens in ("a", "b"):
                    coeff = raw.copy()
                    if lens == "b" and root == second:
                        coeff[0] = np.nextafter(coeff[0], np.inf)
                    cameras.append(dict(image_prefix=lens + "/", camera_params=coeff))
                    path = root / "raw" / lens / "0001.jpg"
                    path.parent.mkdir(parents=True)
                    path.write_bytes(b"matching exposure")
                (root / "sfm").mkdir()
                (root / "sfm/calibrated-rig.json").write_text(json.dumps([dict(cameras=cameras)]))
            pair = RigComparison((first, k), (second, k.copy()), size, (12, 12))
            for heading, bypass in (("a_down", True), ("b_down", False), ("a_left", True)):
                pair.target(heading + "/frame_00001.jpg")
                sampled = pair.project("baseline", pixels)
                self.assertEqual(np.shares_memory(sampled, pixels), bypass)
                if bypass:
                    np.testing.assert_array_equal(sampled, pixels)
                self.assertEqual(pair.project("baseline", pixels[..., 0], depth=True).shape, (12, 12))
            shifted = k.copy()
            shifted[0, 2] += 0.75
            pair = RigComparison((first, shifted), (second, k), size, (12, 12))
            pair.target("a_mid/frame_00001.jpg")
            self.assertFalse(np.shares_memory(pair.project("baseline", pixels), pixels))
            (second / "raw/a/0001.jpg").write_bytes(b"wrong exposure")
            with self.assertRaisesRegex(ValueError, "exposure differs"):
                pair.target("a_mid/frame_00001.jpg")

    def test_fisheye_pair_targets_the_same_pixels_even_beyond_90_degrees(self):
        old = np.array([440.0, 441, 800, 800, 0.05, 0.01, -0.01, 0.0008])
        new = old.copy()
        new[0:2] -= 1.0
        new[4] += 0.001
        w = 126
        f = 52.0
        k = np.array([[f, 0, w / 2], [0, f, w / 2], [0, 0, 1.0]])
        y, x = np.mgrid[:w, :w]
        pixels = np.stack([x, y], axis=-1)
        for rot in ROTS.values():

            def project(calibration, uv, r=rot):
                rays = np.dstack([uv + 0.5, np.ones(uv.shape[:2])]) @ np.linalg.inv(k).T
                rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
                world = rays @ r.T
                theta = np.arccos(world[..., 2])
                rad = theta * (
                    1 + sum(v * theta ** (2 * i + 2) for i, v in enumerate(calibration[4:]))
                )
                xy = world[..., :2] * rad[..., None] / np.maximum(1e-9, np.sin(theta[..., None]))
                return xy * calibration[:2] + calibration[2:4], rays[..., 2], theta

            uv, ratio = rig_coordinates(new, old, k, k, (w, w), rot)
            ref, z, angle = project(new, pixels)
            observed, old_z, _ = project(old, uv)
            valid = (uv >= 0).all(-1)
            if not np.allclose(rot, np.eye(3)):
                self.assertTrue((valid & (angle > np.pi / 2)).any())
            np.testing.assert_allclose(observed[valid], ref[valid], atol=1.0e-4)
            np.testing.assert_allclose(ratio[valid], (old_z / z)[valid], atol=1e-6)
