"""Exercise detail initialization and bounded preview encoding with synthetic inputs."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from x4.detail_seeds import (
    candidates,
    ellipse_geometry,
    extend,
    local_normals,
    spatial_budget,
    textured,
)
from x4.evaluate_cleanup import depth_regions, region_summary, regional_error
from x4.render_flight import stream_frames


class DistanceScoresTest(unittest.TestCase):
    def test_uses_only_valid_stereo_and_color_pixels(self):
        measured = np.arange(400, dtype="f4").reshape(20, 20)
        valid = np.ones((40, 40), dtype=bool)
        valid[:, 20:] = False
        bins = depth_regions(measured, valid)
        self.assertFalse(bins[:, 20:].any())
        self.assertFalse(bins[:2, :2].any())
        self.assertEqual(int((bins > 0).sum()), 796)
        truth = np.zeros((40, 40, 3), dtype="f4")
        rendered = np.where((bins == 1)[:, :, None], 0.5, truth)
        scores = region_summary([{"regions": regional_error(bins, truth, rendered)}])
        self.assertAlmostEqual(scores["near"]["psnr"], 6.0205999, places=5)
        self.assertEqual(scores["far"]["psnr"], 120)

    def test_degenerate_maps_have_no_breakdown(self):
        self.assertIsNone(depth_regions(np.ones((16, 16)), np.ones((16, 16), bool)))
        self.assertIsNone(depth_regions(np.zeros((32, 32)), np.ones((32, 32), bool)))
        self.assertEqual(region_summary([{}]), {})


class DetailSeedingTests(unittest.TestCase):
    def test_corner_duplicates_and_excluded_pixels_cannot_confirm_a_seed(self):
        z = np.ones((9, 9), "f4")
        gradient = np.zeros(z.shape, "u1")
        gradient[0, 0] = gradient[4, 4] = 120
        valid = np.zeros(z.shape, bool)
        valid[:2, :2] = True
        valid[4:6, 4:6] = True
        self.assertEqual(len(textured(z, valid, gradient, 4)[0]), 0)
        valid[3, 4] = True
        y, x = textured(z, valid, gradient, 4)
        np.testing.assert_array_equal(np.column_stack((y, x)), [[4, 4]])

    def test_texture_requires_mask_and_locally_consistent_stereo(self):
        depth = np.ones((9, 9), np.float32)
        valid = np.ones_like(depth, dtype=bool)
        gradient = np.zeros_like(depth, dtype=np.uint8)
        gradient[2, 2] = gradient[2, 6] = gradient[6, 2] = gradient[6, 6] = 99
        valid[2, 6] = False
        depth[6, 3] = 1.4
        depth[5:8, 5:8] = 0
        ys, xs = textured(depth, valid, gradient, 1)
        self.assertEqual(list(zip(ys.tolist(), xs.tolist())), [(2, 2)])

    def test_no_detail_in_masked_or_unsupported_region(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for sub in ("images", "masks", "depth"):
                (root / sub).mkdir()
            name = "frame_00001.png"
            image = np.zeros((55, 55, 3), np.uint8)
            image[:, 14:40] = [4, 40, 240]
            cv2.imwrite(str(root / "images" / name), image)
            mask = np.full(image.shape[:2], 255, np.uint8)
            mask[:, 30:] = 0
            cv2.imwrite(str(root / "masks" / (name + ".png")), mask)
            np.savez(
                root / "depth/frame_00001.npz",
                depth=np.ones_like(mask, dtype="f4"),
                K=np.diag([500, 500, 1]),
                rotation=np.eye(3),
                translation=np.zeros(3),
            )
            result = candidates(name, root, root / "depth", 55, cKDTree([[0.03, 0.05, 1.02]]))
            self.assertTrue(len(result))
            self.assertTrue((result[:, 0] < 30 / 500).all())
            self.assertIsNone(candidates(name, root, root / "depth", 55, cKDTree([[0, 0, 2]])))

    def test_budget_stable_collision_handling(self):
        records = np.ones((4, 10))
        records[:, 7] = [1, 4, 20, 3]
        records[3, 0] = 8
        self.assertEqual(spatial_budget(records, 1)[0, 7], 20)
        self.assertEqual(len(spatial_budget(records, 3)), 2)
        self.assertEqual(len(spatial_budget(records, 0)), 0)
        self.assertEqual(len(spatial_budget(records[:0], 3)), 0)

    def test_append_preserves_all_original_parameters_and_sh_layout(self):
        original = [
            np.ones((1, 2, *shape), dtype="f4") for shape in [(3,), (4,), (3,), (3,), (15, 3), ()]
        ]
        points = np.ones((3, 16), dtype="f8")
        points[:, 10:13] = 0.0
        points[:, 3:6] = 127.5
        grown = extend(original, points)
        for before, after in zip(original, grown, strict=True):
            np.testing.assert_array_equal(after[:, :2], before)
            self.assertEqual(after.shape[1], 5)
            self.assertEqual(after.dtype, before.dtype)
        self.assertFalse(grown[4][:, 2:].any())
        self.assertFalse(grown[3][:, 2:].any())

    def test_plane_fits_inverse_depth_and_rotates_to_world(self):
        k = np.array([[100, 0, 32], [0, 100, 32], [0, 0, 1]], dtype="f8")
        rot = Rotation.from_euler("y", 48, degrees=True).as_matrix()
        v, u = np.mgrid[0:64, 0:64]
        rays = np.stack([u, v, np.ones_like(v)], axis=2) @ np.linalg.inv(k).T
        normal = np.array([0.15, 0.7, 0.93])
        z = (1 / (rays @ normal)).astype("f4")
        valid = np.ones_like(z, bool)
        valid[:, :23] = False
        y, x = np.array([31, 31]), np.array([35, 9])
        fit = local_normals(z, k, rot, valid, y, x)
        np.testing.assert_allclose(fit[0], normal @ rot / np.linalg.norm(normal), atol=0.0001)
        np.testing.assert_array_equal(fit[1], np.zeros(3))
        quat, radii = ellipse_geometry(fit, rays[y, x] @ rot, np.ones(2))
        pose = Rotation.from_quat(quat[:, [1, 2, 3, 0]]).as_matrix()
        np.testing.assert_allclose(pose[0, :, 2], fit[0], atol=1e-6)
        self.assertLess(radii[0, 2], radii[0, 0])
        np.testing.assert_array_equal(radii[1], np.ones(3))

    def test_front_facing_patch_is_finite(self):
        normal = np.array([[0.0, 0.0, 1.0]])
        quat, radii = ellipse_geometry(normal, normal, np.ones(1))
        self.assertTrue(np.isfinite(quat).all())
        self.assertTrue((radii > 0).all())


class PreviewEncoderTest(unittest.TestCase):
    def test_input_order_and_final_frame(self):
        frames = []
        stream_frames(range(12, 22), lambda i, pixels: frames.append((i, pixels)))
        self.assertEqual(frames, list(enumerate(range(12, 22))))

    def test_failure_including_final_frame_propagates(self):
        for fail in [0, 3]:

            def encode(i, pixels, fail=fail):
                if i == fail:
                    raise BrokenPipeError("encoder failed")

            with self.assertRaises(BrokenPipeError):
                stream_frames(range(4), encode)


if __name__ == "__main__":
    unittest.main()
