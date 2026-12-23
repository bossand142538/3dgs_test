"""Numerical checks in a subprocess to isolate PyTorch from the Mac COLMAP runtime."""

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/colab"))
from gpu_pose_adjust import Problem, damp, pose_jacobian, pose_step, project, schur_step
from gpu_pose_bounded import combine_positions, seeded_coordinates, step_size
from gpu_pose_bounded import position as bounded_position
from gpu_pose_position import position
from gpu_pose_schur import Graph, grouped_pairs, inverse3


def rig():
    rng = np.random.default_rng(186)
    n, m = 8, 60
    centers = rng.normal(size=(n, 3)) * 0.45
    centers -= centers.mean(0)
    xyz = rng.uniform(-1, 1, size=(m, 3))
    xyz[:, 2] += 4
    p = np.repeat(np.arange(m), n)
    f = np.tile(np.arange(n), m)
    second = (p + f) % 2
    offset = np.array([0.11, 0.03, -0.035]) * second[:, None]
    vectors = xyz[p] - centers[f] - offset
    unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    intrinsics = np.array(
        [
            [555, 565, 555, 525, 0.01, -0.02, 0.03, -0.004],
            [501, 544, 490, 511, 0.02, 0.001, -0.03, 0.007],
        ]
    )
    uv = project(
        torch.from_numpy(vectors),
        torch.from_numpy(intrinsics[second]),
        derivative=False,
    )
    pose = np.tile(np.eye(4)[:3], (n, 1, 1))
    pose[:, :, 3] = -centers
    sensor = np.eye(4)[:3]
    sensor[:, 3] = -offset[1]
    obs = {
        "frame_ids": np.arange(n),
        "point": p,
        "cam": f,
        "second": second,
        "bearing": unit,
        "offset": offset,
        "intrinsic": intrinsics,
        "pose": pose,
        "sensor": sensor,
        "uv": uv.numpy(),
        "xyz": xyz,
    }
    return obs, centers


class NumericalChecks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(99)

    def test_consensus_normalizes_scale_and_discards_outliers(self):
        centers = np.zeros((16, 3))
        centers[:, 0] = np.linspace(-0.5, 0.5, len(centers))
        xyz = np.ones((34, 3))

        def candidates(errors):
            samples = []
            for i, error in enumerate(errors):
                c = centers.copy()
                c[5:7, 1] = (-error, error)
                scale = 1 + (i - 2) * 0.01
                samples.append((c * scale, xyz * scale, {}))
            return samples

        rows = candidates([0.02, 0, 0, 0, -0.02])
        c, p, profile = combine_positions(rows)
        self.assertEqual(set(profile["keep"]), {1, 2, 3})
        np.testing.assert_allclose(c, centers, atol=1e-12)
        np.testing.assert_allclose(p, xyz, atol=1e-12)
        self.assertFalse(np.shares_memory(c, rows[2][0]))
        with self.assertRaisesRegex(ValueError, "consistent set"):
            combine_positions(candidates([-0.02, -0.01, 0, 0.01, 0.02]))
        rows[0][0][:] *= 2
        with self.assertRaisesRegex(ValueError, "scale"):
            combine_positions(rows)
        rows[1][1][0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "Invalid"):
            combine_positions(rows)
        with self.assertRaisesRegex(ValueError, "five"):
            combine_positions(rows[:1])

    def test_directional_line_search(self):
        # Cubic and quintic interpolation must both recover a quadratic minimum.
        for times in ((1.0,), (1.0, 0.5)):
            samples = [(t, (t - 0.18) ** 2, 2 * (t - 0.18)) for t in times]
            self.assertAlmostEqual(step_size(0.18**2, -0.36, samples), 0.18)
        self.assertAlmostEqual(step_size(4, -4, [(1.0, 1.0, -2.0)]), 0.6)
        for invalid in ([], [(0.0, 1.0, 2.0)], [(1.0, 2.0, 3.0)] * 2):
            with self.assertRaises(ValueError):
                step_size(2.0, -1.0, invalid)

    def test_seeded_bearing_alignment_and_bound(self):
        obs, original = rig()
        frames, pts = seeded_coordinates(len(original), len(obs["xyz"]), 21)
        np.testing.assert_allclose(
            frames[0], [-92.77046394, 35.96843501, 59.85437404], atol=1e-7
        )
        centers, xyz, stats = bounded_position(obs, (frames, pts, 0), device="cpu")
        self.assertLess(stats["final"], stats["initial"] * 1e-4)
        self.assertGreater(stats["backtracks"], 0)
        rays = xyz[obs["point"]] - centers[obs["cam"]] - obs["offset"]
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        self.assertLess(
            np.percentile(np.linalg.norm(rays - obs["bearing"], axis=1), 95), 0.02
        )
        self.assertTrue(np.all((rays * obs["bearing"]).sum(1) > 0))
        with self.assertRaises(ValueError):
            bounded_position(obs, (frames, pts, -1), device="cpu")

    def test_angular_model_and_motion_differentials(self):
        obs, _ = rig()
        pts = torch.tensor(
            [
                [0.00, 0.00, 1.5],
                [0.124, -0.55, 3],
                [1.73, 0.114, 0.04],
                [-0.56, 0.45, 1.15],
            ],
            dtype=torch.double,
        )
        k = torch.as_tensor(obs["intrinsic"][[0, 0, 1, 1]])
        _, jac = project(pts, k)
        rigid = pose_jacobian(jac, pts, False)
        self.assertEqual(tuple(rigid.shape), (len(pts), 2, 6))
        pose = torch.eye(4, dtype=torch.double)[None, :3].repeat(len(pts), 1, 1)
        pose[:, :, 3] = pts
        for delta in torch.eye(6, dtype=torch.double) * 1e-6:
            diffs = [
                pose_step(pose, sign * delta[None].expand(len(pts), -1))
                for sign in (1, -1)
            ]
            a, b = [project(p[:, :, 3], k, derivative=False) for p in diffs]
            torch.testing.assert_close(
                (a - b) / 2, rigid @ delta, atol=5e-10, rtol=1e-6
            )

    def test_grouped_products_include_multiple_observations_from_a_camera(self):
        idx = np.repeat(np.arange(5), [1, 3, 7, 4, 3])
        cam = np.arange(len(idx)) % 4
        left, right = grouped_pairs(idx)
        pairs = [(i, j) for i in range(len(idx)) for j in np.flatnonzero(idx == idx[i])]
        self.assertEqual(list(zip(left, right, strict=True)), pairs)
        for invalid in ([1, 1], [0, 2, 2], [0, 1, 0], [0] * 257):
            with self.assertRaises(ValueError):
                grouped_pairs(np.array(invalid))
        g = Graph(idx, cam, 4, "cpu")
        for d in (3, 6):
            samples = torch.randn(len(idx), d, 3, dtype=torch.double)
            a = torch.zeros(4, d, 5, 3, dtype=torch.double)
            for i, (f, p) in enumerate(zip(cam, idx, strict=True)):
                a[f, :, p] += samples[i]
            dense = a.reshape(4 * d, -1)
            torch.testing.assert_close(g.product(samples, samples), dense @ dense.T)

    def test_block_step_matches_full_damped_least_squares(self):
        point = np.repeat(np.arange(5), 4)
        frames = np.tile(np.arange(4), 5)
        g = Graph(point, frames, 4, "cpu")

        def rand(*shape):
            return torch.randn(*shape, dtype=torch.double)

        for d in (3, 6):
            jc, js, jp, residual = [rand(20, 2, h) for h in (d, d, 3, 1)]
            js[::2] = 0
            dc, ds, dp = schur_step(g, jc, js, jp, residual.squeeze(2), 0.003)
            full = torch.zeros(20, 2, 5 * d + 15, dtype=torch.double)
            for i in range(20):
                a = frames[i] * d
                b = 5 * d + point[i] * 3
                full[i, :, a : a + d] = jc[i]
                full[i, :, 4 * d : 5 * d] = js[i]
                full[i, :, b : b + 3] = jp[i]
            full = full.flatten(0, 1)[:, d:]
            expected = torch.linalg.solve(
                damp(full.T @ full, 0.003), -full.T @ residual.flatten()
            )
            actual = torch.cat((dc[1:].flatten(), ds.flatten(), dp.flatten()))
            torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-10)
            self.assertEqual(float(dc[0].norm()), 0)
        blocks = rand(7, 3, 3)
        blocks = blocks @ blocks.transpose(1, 2) + 0.05 * torch.eye(3)
        torch.testing.assert_close(inverse3(blocks), torch.linalg.inv(blocks))

    def test_known_rig_and_points_converge(self):
        obs, centers = rig()
        c, x, progress = position(obs, "cpu", initial_depth=4.25)
        self.assertLess(progress["final"], progress["initial"] * 1e-5)
        np.testing.assert_allclose(c, centers, atol=0.0005)
        np.testing.assert_allclose(x, obs["xyz"], atol=0.003)
        obs["xyz"] += np.random.default_rng(5).normal(0, 0.01, size=x.shape)
        obs["pose"][1:, :, 3] += 0.02
        problem = Problem(obs, device="cpu")
        a = problem.solve(fixed=True)
        b = problem.solve()
        self.assertLess(b["final"], a["initial"] * 1e-5)
        pose, sensor, xyz = problem.solution()
        np.testing.assert_allclose(
            pose[:, :, :3], np.tile(np.eye(3), (8, 1, 1)), atol=0.0001
        )
        self.assertTrue(np.isfinite(sensor).all() and np.isfinite(xyz).all())


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
