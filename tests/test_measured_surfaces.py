"""Geometry and provenance checks without relying on particular object categories."""

import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pycolmap
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from observed_tracks import verify_track_rows
from x4.occlusion_evidence import foreground_masks, mask_evidence
from x4.occlusion_inputs import Crop, sensor_grid
from x4.occlusion_tracks import (
    Photo,
    compact_tracks,
    correspondence_views,
    distant_agreement,
    pixel_rays,
    triangulate,
    visible_photo,
)
from x4.repair import observed_surface


class RecordedTests(unittest.TestCase):
    def setUp(self):
        self.side = 160
        self.poses = []
        for time, x in enumerate((0.0, 0.24, -0.20, -0.33, 0.31)):
            aim = Rotation.from_euler("y", np.arctan(x / 2)).as_matrix()
            self.poses.append(
                Crop(
                    f"r0-{time:06d}",
                    time,
                    0,
                    np.array([x, 0, 0]),
                    aim,
                    2.0,
                    150,
                    f"a/frame_{time:05d}.jpg",
                )
            )
        self.images = {
            p.time: (
                np.full((self.side, self.side, 3), [61, 103, 78], "u1"),
                np.ones((self.side, self.side), bool),
            )
            for p in self.poses
        }
        self.xy = np.array([[60.0, 60.0], [69.0, 99.0], [108.0, 121.0], [44.0, 71.0]])
        self.depth = np.array([1.8, 1.9, 2.3, 2.75])
        self.xyz = self.depth[:, None] * pixel_rays(self.poses[0], self.xy, self.side)
        self.measured = np.stack([v.project(self.xyz, self.side)[0] for v in self.poses[1:]])
        self.rows = np.column_stack(
            [
                self.xyz,
                np.tile([78.0, 103.0, 61.0, 0.0], (len(self.xyz), 1)),
                self.xy,
                np.tile([5, 1, 2], (len(self.xyz), 1)),
                self.measured[0],
                self.measured[1],
            ]
        )

    def solve(self, measured, valid):
        return triangulate(self.poses[0], self.xy, self.poses[1:], measured, valid, self.side, 1.2)

    def test_reconstruction_from_three_exposures_and_reprojection(self):
        usable = np.ones(self.measured.shape[:2], bool)
        measured = self.measured.copy()
        measured[0, 1, 1] += 10.0
        measured[3, 2] += [55, 42]
        usable[2:, 0] = False
        found, ok, votes = self.solve(measured, usable)
        self.assertTrue(ok.all())
        self.assertFalse(votes[0, 1])
        self.assertFalse(votes[3, 2])
        np.testing.assert_allclose(found, self.xyz, atol=1e-6)
        usable[1, 0] = False
        self.assertFalse(self.solve(measured, usable)[1][0])

    def test_diverging_observations_cannot_vote_their_average_into_a_gap(self):
        measured = self.measured.copy()
        measured[1, 0] = self.poses[2].project(self.xyz[:1] * 1.5, self.side)[0][0]
        usable = np.ones(self.measured.shape[:2], bool)
        usable[2:] = False
        self.assertFalse(self.solve(measured, usable)[1][0])

    def test_synchronized_camera_headings_cannot_supply_independent_support(self):
        peers = correspondence_views(self.poses[0], self.poses + self.poses)
        self.assertEqual(len(peers), len({p.time for p in peers}))
        self.poses[1].time = self.poses[2].time
        with self.assertRaisesRegex(ValueError, "independent"):
            self.solve(self.measured, np.ones(self.measured.shape[:2], bool))

    def test_audit_rejects_recoloured_copied_and_out_of_frame_points(self):
        def audit(rows):
            return verify_track_rows(
                rows, dict(enumerate(self.poses)), lambda p: self.images[p.time], self.side
            )

        self.assertLess(audit(self.rows), 1e-6)
        for key, replacement in [(3, 79), (1, 7.26), (10, 0), (10, 46), (15, 1.22)]:
            edit = self.rows.copy()
            edit[1, key] = replacement
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit(edit)
        self.images[1][1][:] = False
        with self.assertRaisesRegex(ValueError, "masked"):
            audit(self.rows)

    def test_never_assume_empty_mask_means_missing_background_is_observed(self):
        pose = self.poses[0]
        image, valid = self.images[0]
        person = np.zeros_like(valid, dtype="u1")
        vertices = np.array([[25, 18], [130, 10], [115, 140], [16, 112]])
        hull = pixel_rays(pose, vertices, self.side)
        self.assertIsNone(visible_photo(pose, image, valid, person, hull))
        person[41:96, 56:105] = 255
        valid[:12, :] = False
        shot = visible_photo(pose, image, valid, person, hull)
        self.assertFalse(shot.clear[41:96, 56:105].any())
        self.assertFalse(shot.clear[:12, :].any())
        self.assertTrue(shot.clear[22, 66])

    def test_missing_distant_pixels_cannot_be_opened_by_duplicate_or_masked_views(self):
        photos = []
        for i, p in enumerate(self.poses):
            image, valid = self.images[i]
            photos.append(Photo(p, image, image[:, :, 0], valid, valid.copy()))
        self.assertTrue(distant_agreement(photos[0], photos).any())
        self.assertFalse(distant_agreement(photos[0], [photos[1]] * 7).any())
        self.images[1][1][:] = False
        self.images[4][1][:] = False
        self.assertFalse(distant_agreement(photos[0], photos).any())

    def test_permission_is_confined_to_one_lens_and_timestamp(self):
        pose = self.poses[0]
        cam = SimpleNamespace(
            width=self.side, height=self.side, calibration_matrix=lambda: pose.intrinsic(self.side)
        )
        im = SimpleNamespace(
            name="a_mid/frame_00000.jpg",
            projection_center=lambda: np.zeros(3),
            cam_from_world=lambda: SimpleNamespace(
                rotation=SimpleNamespace(matrix=lambda: np.eye(3))
            ),
        )
        m = np.zeros((self.side, self.side), "u1")
        m[20:35, 50:64] = 2
        approved = {0: [(pose, m)]}
        np.testing.assert_array_equal(mask_evidence(im, cam, approved, True), m)
        im.name = "b_mid/frame_00000.jpg"
        self.assertFalse(mask_evidence(im, cam, approved, True).any())
        im.name = "a_mid/frame_00004.jpg"
        self.assertFalse(mask_evidence(im, cam, approved, True).any())
        im.name = "a_mid/frame_00000.jpg"
        im.projection_center = lambda: np.ones(3)
        with self.assertRaisesRegex(ValueError, "wrong camera"):
            mask_evidence(im, cam, approved, True)

    def test_sensor_mapping_observes_intrinsics_and_excludes_outside(self):
        pose = self.poses[0]
        im = SimpleNamespace(
            cam_from_world=lambda: SimpleNamespace(
                rotation=SimpleNamespace(matrix=lambda: np.eye(3))
            )
        )
        cam = SimpleNamespace(
            width=self.side,
            height=self.side,
            model_name="PINHOLE",
            calibration_matrix=lambda: pose.intrinsic(self.side),
        )
        uv, ok = sensor_grid(pose, self.side, im, cam, (self.side, self.side))
        np.testing.assert_allclose(uv[40, 60], [60, 40], atol=1e-5)
        self.assertFalse(ok[0, 0])
        self.assertTrue(ok[40, 60])
        cam.model_name = "OPENCV_FISHEYE"
        cam.params = np.array([150, 150, 80, 80, 0, 0, 0, 0], float)
        uv, ok = sensor_grid(pose, self.side, im, cam, (self.side, self.side))
        np.testing.assert_allclose(uv[79, 79], [79, 79], atol=1e-4)
        self.assertTrue(ok[79, 79])

    def test_distorted_sensor_never_approves_pixels_from_padding(self):
        cam = pycolmap.Camera(
            model="SIMPLE_RADIAL", width=self.side, height=self.side, params=[150, 80, 80, 0.95]
        )
        im = SimpleNamespace(
            cam_from_world=lambda: SimpleNamespace(
                rotation=SimpleNamespace(matrix=lambda: np.eye(3))
            )
        )
        uv, inside = sensor_grid(self.poses[0], self.side, im, cam, (self.side, self.side))
        self.assertFalse(inside[14, 14])
        self.assertTrue(inside[81, 99])
        np.testing.assert_allclose(
            uv[81, 99], cam.img_from_cam(np.array([19.5, 1.5, 150])) - 0.5, atol=1e-5
        )

    def test_overlapping_person_mask_vetoes_same_exposure_only(self):
        a = self.poses[0]
        b = replace(a, region=1, name="r1-000000")
        c = replace(b, region=2, name="r2-000000")
        d = self.poses[1]
        f = replace(a, name="r3-000000", region=3, source="b/frame_00000.jpg")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "instances").mkdir()
            (root / "semantic").mkdir()
            poses = [a, b, c, d, f]
            for p in poses:
                m = np.zeros((self.side, self.side), "u1")
                if p == c:
                    m[58, 80] = 255
                cv2.imwrite(str(root / "semantic" / (p.name + ".png")), m)
                if p == c:
                    continue
                if p == b:
                    m[33, 50] = 185
                cv2.imwrite(str(root / "instances" / (p.name + ".png")), m)
            masks = foreground_masks(root, poses, self.side)
            self.assertEqual(masks[a.name][33, 50], 185)
            self.assertEqual(masks[a.name][58, 80], 255)
            self.assertNotIn(c.name, masks)
            self.assertFalse(masks[d.name].any())
            self.assertFalse(masks[f.name].any())

    def test_colours_and_source_rows_survive_spatial_budgeting(self):
        rows = np.repeat(self.rows[:1], 60, axis=0)
        rows[:, 0] = np.linspace(-0.08, 0.08, 60)
        rows[:, 2] = 0.42
        rows[:, 6] = np.arange(60)
        vol = SimpleNamespace(distance=lambda pos: np.linalg.norm(pos, axis=-1), top=0.72)
        chosen = compact_tracks(rows, SimpleNamespace(local=lambda p: p), vol)
        self.assertGreater(len(chosen), 2)
        self.assertLess(len(chosen), len(rows))
        np.testing.assert_array_equal(chosen, rows[chosen[:, 6].astype(int)])
        pos = chosen[:5, :3]
        colors = chosen[:5, 3:6] / 255
        self.assertTrue(observed_surface(pos, colors, 1, chosen).all())
        self.assertFalse(observed_surface(pos, colors + 0.35, 1, chosen).any())
        self.assertFalse(observed_surface(pos + 1.0, colors, 1, chosen).any())
        chosen[:, 6] = 0
        self.assertFalse(observed_surface(pos, colors, 1, chosen).any())
