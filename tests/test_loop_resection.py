"""Exercise numeric camera updates only. No test publishes a model."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pycolmap as pc

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from loop_resection import ANGLE, fit_pose, improves_revisits, refine_distant
from perspective import global_mapper
from loop_closure import dynamics


def camera_geometry(distance):
    model = pc.Reconstruction()
    camera = pc.Camera.create_from_model_name(1, "SIMPLE_RADIAL", 900, 1560, 900)
    model.add_camera_with_trivial_rig(camera)
    random = np.random.default_rng(149)
    xyz = random.uniform([-0.3, -0.2, 1.0], [0.3, 0.2, 1.2], (80, 3)) * distance
    times = {}
    for i in range(1, 11):
        name = f"frame_{i:05}.jpg"
        center = np.asarray([float(i), 0.0, 0.0])
        pixels = camera.img_from_cam(xyz - center)
        times[name] = (i - 1) * 0.1
        measured = center + [0.0, 1.1 if i == 5 else 0.0, 0.0]
        image = pc.Image(name=name, keypoints=pixels, camera_id=1, image_id=i)
        model.add_image_with_trivial_frame(image, pc.Rigid3d(pc.Rotation3d(), -measured))
    for j, point in enumerate(xyz):
        track = pc.Track()
        for index in range(1, 11):
            track.add_element(index, j)
        model.add_point3D(point, track, np.full(3, 200, "u1"))
    return model, times


class DistantTest(unittest.TestCase):
    def test_remote_pose_must_still_explain_original_pixels_and_keep_all_tracks(self):
        model, clock = camera_geometry(800)
        before = dynamics(model, list(clock), list(clock.values()))
        fixed = {i: im.projection_center().copy() for i, im in model.images.items()}
        points = {i: pt.xyz.copy() for i, pt in model.points3D.items()}
        result = refine_distant(model, clock)
        after = dynamics(model, list(clock), list(clock.values()))
        self.assertIn("frame_00005.jpg", result)
        self.assertLess(after["peakVelocityChange"], before["peakVelocityChange"])
        self.assertEqual(len(model.images), 10)
        self.assertEqual(model.num_points3D(), len(points))
        for n in (1, 2, 8, 9, 10):
            np.testing.assert_array_equal(fixed[n], model.images[n].projection_center())
        for i, point in model.points3D.items():
            np.testing.assert_array_equal(point.xyz, points[i])
        for entry in result.values():
            self.assertEqual(entry["points"], len(points))
            self.assertLessEqual(entry["after"], entry["before"] + 0.075)

    def test_missing_clock_and_near_features_exclude_temporal_fit(self):
        model, clock = camera_geometry(40)
        self.assertFalse(refine_distant(model, clock))
        model, clock = camera_geometry(500)
        self.assertFalse(refine_distant(model, {}))
        bad = {name: 0.0 for name in clock}
        self.assertFalse(refine_distant(model, bad))
        del clock["frame_00005.jpg"]
        self.assertFalse(refine_distant(model, clock))

    def test_skipped_time_is_not_filled_or_smoothed_across(self):
        model, clock = camera_geometry(800)
        center = model.images[5].projection_center().copy()
        for name in sorted(clock)[5:]:
            clock[name] += 10.0
        changed = refine_distant(model, clock)
        self.assertNotIn("frame_00005.jpg", changed)
        np.testing.assert_array_equal(center, model.images[5].projection_center())
        self.assertEqual(model.num_reg_frames(), 10)

    def test_robust_pose_remains_tied_to_the_reprojected_landmarks(self):
        camera = pc.Camera.create_from_model_name(1, "SIMPLE_RADIAL", 900, 1560, 900)
        rng = np.random.default_rng(99)
        xyz = rng.uniform([-320, -180, 720], [320, 180, 980], (320, 3))
        origin = np.array([0.0, 1.6, 0.0])
        # One spurious near correspondence must not displace the distant view.
        xyz[0] = (0.0, 1.6, 12.0)
        uv = camera.img_from_cam(xyz)
        uv[0] = camera.img_from_cam(xyz[0] - origin)
        errors = np.linalg.norm(camera.img_from_cam(xyz - origin) - uv, axis=1)
        measured = (camera, np.eye(3), xyz, uv, errors, origin)
        prev = np.array([-1.0, 0.0, 0.0])
        center, rotation, error = fit_pose(measured, 1, 10, prev, -prev, 0.1, 0.1)
        self.assertLess(np.linalg.norm(center), 0.1)
        self.assertLess(error, errors.mean())
        projected = camera.img_from_cam((xyz - center) @ rotation.T)
        self.assertEqual(int((np.linalg.norm(projected - uv, axis=1) > 2.5).sum()), 1)

    def test_temporal_fit_backs_off_and_rejects_when_the_pixels_disagree(self):
        camera = pc.Camera.create_from_model_name(1, "SIMPLE_RADIAL", 900, 1560, 900)
        rng = np.random.default_rng(60)
        xyz = rng.uniform([-200, -230, 620], [250, 170, 1080], (200, 3))
        uv = camera.img_from_cam(xyz)
        measured = camera, np.eye(3), xyz, uv, np.zeros(len(xyz)), np.zeros(3)

        def attempt(offset):
            left = np.array([-1.0, offset, 0.0])
            right = np.array([1.0, offset, 0.0])
            return fit_pose(measured, 1.0, 10.0, left, right, 0.1, 0.1)

        center, _, error = attempt(1.0)
        self.assertLess(center[1], 0.5)
        self.assertLessEqual(error, 0.075)
        self.assertIsNone(attempt(2.0))

    def test_additional_solver_options_are_scoped_to_recovery(self):
        regular = global_mapper("colmap", "data", "images")
        recovery = global_mapper("colmap", "data", "images", distant=True)
        for option in ("--GlobalMapper.min_tri_angle_deg", "--GlobalMapper.tri_min_angle"):
            self.assertNotIn(option, regular)
            self.assertEqual(recovery[recovery.index(option) + 1], ANGLE)
        option = "--GlobalMapper.gp_max_num_iterations"
        self.assertEqual(regular[regular.index(option) + 1], "38")
        self.assertGreater(int(recovery[recovery.index(option) + 1]), 38)

    def test_improvement_needs_the_same_independent_pairs(self):
        def run(count, score):
            return dict(validation=dict(revisits=dict(pairs=count, agreement=score)))

        old = run(25, 0.45)
        self.assertFalse(improves_revisits(old, run(10, 0.93)))
        self.assertFalse(improves_revisits(run(5, 0.1), run(5, 1)))
        self.assertFalse(improves_revisits(old, run(25, 0.47)))
        self.assertTrue(improves_revisits(old, run(25, 0.91)))


if __name__ == "__main__":
    unittest.main()
