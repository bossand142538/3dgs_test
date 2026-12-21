"""Exercise the optimized raster, visibility checks and automatic camera choice."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from distant_tracks import occluded, projected_tracks
from quality_report import assessment, flagged
from refine_room import model_from
from scene_pipeline import schedule
from x4.active_region import active_region, training_render
from x4.completion import View, donors, proposals, viewpoints
from x4.flight_direction import guided_rotations, smooth_aim
from x4.human_volume import FloorFrame, Volume
from x4.stereo_seeds import PeerIndex, capture
from x4.train_x4 import masked_loss


class TrainingTilesTest(unittest.TestCase):
    def test_never_trim_a_valid_pixel_or_its_ssim_neighborhood(self):
        pixels = np.zeros((192, 288), np.uint8)
        pixels[51:149, 60:203] = 1
        x, y, r, b = active_region(pixels)
        self.assertLessEqual(x, 51 - 10)
        self.assertLessEqual(y, 51 - 10)
        self.assertGreaterEqual(r, 203 + 10)
        self.assertGreaterEqual(b, 149 + 10)
        self.assertTrue(all(k % 16 == 0 for k in [x, y, r, b]))
        self.assertEqual(active_region(np.ones_like(pixels)), (0, 0, 288, 192))
        self.assertEqual(active_region(np.zeros_like(pixels)), (0, 0, 288, 192))

    def test_optimized_tiles_preserve_full_fov_even_at_clamped_frustum(self):
        # A large tilted splat crosses a crop edge. Projecting with a smaller
        # sensor would change its ellipse even in the valid overlap.
        full = (0, 0, 192, 144)
        roi = (48, 0, 192, 144)
        points = np.array([[-1.2, -0.05, 1.3], [-0.6, 0.2, 1.2], [0.3, 0.3, 1.4], [1.8, 0.35, 1.3]])
        n = len(points)
        params = (
            points,
            np.tile([0.8, 0, 0.6, 0], (n, 1)),
            np.log(np.tile([0.6, 0.12, 0.08], (n, 1))),
            np.zeros((n, 3)),
            np.zeros((n, 15, 3)),
            np.ones(n),
        )
        model = model_from([a[None] for a in params])
        pose = mx.eye(4)[None, None]
        k = mx.array([[96.0, 0.0, 96.0], [0.0, 96.0, 72.0], [0.0, 0.0, 1.0]])[None, None]
        proxy = mx.zeros((1, 1, n, 2))
        rgba = np.random.default_rng(35).uniform(size=(1, 144, 192, 4)).astype("f4")
        rgba[..., 3] = 0
        rgba[:, :, 64:, 3] = 1

        def evaluate(region):
            x, y, r, b = region

            def objective(proxy):
                out = training_render(model, proxy, pose, k, 192, 144, 16, 3, region)
                return masked_loss(out["render_colors"], mx.array(rgba[:, y:b, x:r]), 0.2, 11)[
                    "loss"
                ], out["render_colors"]

            (loss, rgb), gradient = mx.value_and_grad(objective)(proxy)
            return float(loss.item()), np.asarray(rgb), np.asarray(gradient)

        loss, whole, grad = evaluate(full)
        loss2, trim, grad2 = evaluate(roi)
        self.assertAlmostEqual(loss, loss2, places=5)
        np.testing.assert_allclose(whole[:, :, 48:], trim, atol=1e-5)
        self.assertGreater(float(abs(grad).max()), 1e-6)
        np.testing.assert_allclose(grad, grad2, rtol=1e-3, atol=4e-6)


class CompletionTest(unittest.TestCase):
    def setUp(self):
        self.side = 120
        self.frame = FloorFrame(np.zeros(3), np.eye(3), 1.0)
        self.vol = Volume(np.zeros(2), np.eye(2), np.array([0.18, 0.21]), 1.0, 1.0, np.ones(9))
        self.center = View(
            np.array([0.0, -1.4, 0.58]),
            np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]]),
            110.0,
            1.4,
            7,
        )
        self.center.alpha = np.ones((120, 120), "f4")
        self.center.z = np.full((120, 120), 2.1, "f4")
        self.center.color = np.full((120, 120, 3), 0.45, "f4")
        self.center.alpha[45:75, 45:75] = 0.15
        self.xy = np.array([60])

    def test_background_interpolation_requires_support_on_both_sides(self):
        ok, c, z = donors(self.center, self.xy, self.xy)
        self.assertTrue(ok[0])
        np.testing.assert_allclose(c, 0.45)
        np.testing.assert_allclose(z, 2.10)
        self.center.alpha[:, 60:] = 0.20
        self.assertFalse(donors(self.center, self.xy, self.xy)[0][0])

    def test_background_rejects_depth_and_color_discontinuity(self):
        self.center.z[:, 60:] = 4.0
        self.center.z[60:, :60] = 4.0
        self.center.color[60:, :, :] = 0.05
        self.assertFalse(donors(self.center, self.xy, self.xy)[0][0])

    def test_same_capture_and_opaque_regions_cannot_fill(self):
        from x4.human_volume import boundary_points

        shape = boundary_points(self.frame, self.vol)

        def proposal():
            return proposals(
                self.center, [self.center, self.center], shape, self.side, self.frame, self.vol
            )

        self.assertIsNone(proposal())
        self.center.alpha[:, :] = 1.0
        self.assertIsNone(proposal())

    def test_camera_sampling_excludes_duplicate_physical_times(self):
        cameras = []
        for i, x in enumerate([-1.0, -0.6, 0, 0.5, 0.9]):
            p = np.array([x, -1.5, 1.0])
            mat = np.eye(4)
            mat[:3, :3] = self.center.axes
            mat[:3, 3] = -self.center.axes @ p
            for key in ["a_mid", "b_mid"]:
                cameras.append(SimpleNamespace(viewmat=mat, image_name=f"{key}/frame_{i:05d}.jpg"))
        poses = viewpoints(cameras, self.frame, self.vol, 160)
        self.assertGreaterEqual(len(poses), 3)
        self.assertEqual(len(poses), len({p.time for p in poses}))


class MotionAndCameraTest(unittest.TestCase):
    def test_shortest_smooth_path_crosses_the_azimuth_seam(self):
        angles = np.arange(72) * np.pi / 36
        goals = np.linspace(-0.46, 0.38, 20)
        score = np.cos(angles[None, :] - goals[:, None])
        motion = smooth_aim(score, angles, np.full(19, 0.25))
        self.assertLess(float(np.max(abs(np.diff(motion)))), 0.15)
        self.assertGreater(motion[-1] - motion[0], 0.3)

    def test_no_change_to_pose_when_coverage_is_missing(self):
        i = np.arange(12)
        poses = np.stack([np.eye(3)] * 12)
        same, report = guided_rotations(
            SimpleNamespace(images={}, points3D={}), i, np.zeros((12, 3)), poses, i / 3
        )
        self.assertIsNone(report)
        np.testing.assert_array_equal(same, poses)

    def test_loop_closure_requires_parallax_and_distinct_times(self):
        def view(t, x):
            return SimpleNamespace(
                name=f"a_mid/frame_{t:05d}.jpg",
                center=np.array([x, 0.0, 0]),
                rotation=np.eye(3),
                sparse=np.empty((0, 3)),
            )

        peers = [
            view(2, 0.10),
            view(2, -0.10),
            view(8, 0.12),
            view(20, 0.09),
            view(44, -0.11),
            view(98, 0.001),
        ]
        self.assertFalse(PeerIndex(peers).ranked_peers(view(100, 0), 1.0))
        use = PeerIndex(peers, loop_peers=True).ranked_peers(view(100, 0), 1.0)
        self.assertEqual({capture(p.name) for p in use}, {2, 8, 20, 44})
        self.assertEqual(len(use), 4)

    def test_close_object_blocks_distant_mask_extension(self):
        pose = SimpleNamespace(matrix=lambda: np.eye(4))
        obs = [SimpleNamespace(xy=np.array([i, 0]), point3D_id=i) for i in range(12)]
        image = SimpleNamespace(cam_from_world=lambda: pose, get_observation_points2D=lambda: obs)
        points = {
            i: SimpleNamespace(xyz=np.array([0, 0, 1.0 if i < 6 else 8.0])) for i in range(12)
        }
        scene = SimpleNamespace(points3D=points)
        batch = projected_tracks(image)
        self.assertTrue(occluded(batch, scene, np.array([3, 0]), np.array([4, 1]), 6))
        self.assertFalse(occluded(batch, scene, np.array([9, 0]), np.array([4, 1]), 6))
        self.assertFalse(occluded(batch, scene, np.array([200, 0]), np.array([4, 1]), 6))

    def test_distinct_stereo_options_for_both_cameras(self):
        cam = SimpleNamespace(width=1600, height=900)
        self.assertFalse(schedule(cam, True, "preview", None, 32).loop_peers)
        self.assertTrue(schedule(cam, True, "detail", None, 32).loop_peers)
        self.assertTrue(schedule(cam, False, "detail", None, 32).near_pairs)
        self.assertFalse(schedule(cam, False, "detail", None, 32).loop_peers)

    def test_report_does_not_treat_missing_measurement_as_zero(self):
        out = assessment("ssim", {"baseline": {}, "enhanced": {"ssim": 0}})
        self.assertIn("ไม่มีข้อมูล", out)
        self.assertIn("0.00000", out)
        self.assertTrue(flagged({"tilePeople": 1}))
        self.assertTrue(flagged({"bodies": 1}))
        self.assertFalse(flagged({"rectangles": 7, "poses": 1}))


if __name__ == "__main__":
    unittest.main()
