"""Regression checks for completion, selection, camera path and publication."""

import base64
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from refine_room import depth_penalty
from scene_pipeline import process
from scene_publication import choose_views, framing
from verify_scene import (
    digest,
    file_record,
    inventory,
    validate_offline,
    validate_scene,
    verify,
)
from x4.background import intersect_sphere, open_sky
from x4.depth_retry import interpolate, needs_repair, reduced_step, strength
from x4.evaluate_cleanup import edge_agreement, partition_results
from x4.human_volume import FloorFrame, Volume, confidence, find_volumes
from x4.process import prefer_cleanup
from x4.render_flight import automatic_path
from x4.repair import bilateral_fill, classified, supported_colors


class CompletionTests(unittest.TestCase):
    def test_floor_coordinates_are_invertible(self):
        frame = FloorFrame.create(
            (np.array([0.2, -0.4, 0.5]), np.array([0.0, 1.0, 0.0]), 1.4, None)
        )
        xyz = np.random.default_rng(4).normal(size=(12, 3))
        np.testing.assert_allclose(frame.world(frame.local(xyz)), xyz, atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(frame.axes), 1.0)

    def test_no_standing_person_from_a_single_vote_or_a_single_angle(self):
        xy = np.arange(-0.5, 0.55, 0.05)
        x, y = np.meshgrid(xy, xy)
        heights = np.array([0.12, 0.25, 0.40, 0.53, 0.66, 0.78, 0.90, 1.02, 1.14])
        votes = np.zeros((*x.shape, len(heights)))
        votes[np.hypot(x, y) < 0.18, :7] = 22
        seen = np.full_like(votes, 26)
        angle = np.full_like(votes, 31)
        self.assertEqual(len(find_volumes(x, y, heights, votes, seen, votes, angle)), 1)
        self.assertFalse(find_volumes(x, y, heights, votes, seen, votes, angle * 0.1))
        self.assertFalse(confidence(votes / 22, seen, votes / 22, angle).max() > 0.1)
        votes[:, :, 1:] = 0
        self.assertFalse(find_volumes(x, y, heights, votes, seen, votes, angle))

    def test_seated_leg_evidence_keeps_consistently_observed_furniture(self):
        v = Volume(
            np.zeros(2), np.eye(2), np.array([0.14, 0.22]), 0.8, 0.9, np.array([0.0, 0.6, 0.8])
        )
        p = np.array([[0.11, 0.1, 0.14], [0.11, 0.1, 0.14], [1.2, 0.1, 0.14], [0.10, 0.1, 0.14]])
        remove = classified(
            p,
            [v],
            np.array([19, 19, 19, 1]),
            np.full(4, 48),
            np.full(4, 26),
            np.array([14, 36, 0, 1]),
            np.full(4, 21),
        )
        np.testing.assert_array_equal(remove, [True, False, False, False])

    def test_planar_completion_requires_opposing_matching_material(self):
        x, y = np.meshgrid(np.arange(0.16, 0.29, 0.01), np.arange(-0.22, 0.22, 0.01))
        right = np.column_stack([x.ravel(), y.ravel()])
        both = np.vstack([right, -right])
        colors = np.tile([0.74, 0.62, 0.32], (len(both), 1))
        q = np.array([[0.0, 0.0], [0.0, 0.35]])
        accepted, tint = bilateral_fill(both, colors, q)
        np.testing.assert_array_equal(accepted, [True, False])
        np.testing.assert_allclose(tint[0], colors[0], atol=1e-5)
        colors[: len(right)] = 0.1
        self.assertFalse(bilateral_fill(both, colors, q)[0].any())
        self.assertFalse(bilateral_fill(right, colors[: len(right)], q)[0].any())

    def test_unconstrained_colors_cannot_create_black_patches(self):
        values = np.array(
            [
                [0.0, 0.0, 0.0],
                [0.4, 0.3, 0.2],
                [0.49, 0.36, 0.17],
                [0.38, 0.32, 0.20],
                [1.2, 0.5, 0.3],
                [-0.1, 0.0, 0.5],
            ]
        )
        np.testing.assert_array_equal(supported_colors(values), [0, 1, 1, 1, 0, 0])

    def test_sky_needs_top_connection_and_clear_pixels(self):
        image = np.zeros((100, 180, 3), "uint8")
        image[:20] = [220, 170, 110]
        image[48:68, 24:100] = [220, 170, 110]
        valid = np.ones(image.shape[:2], bool)
        valid[:12, 40:55] = False
        sky = open_sky(image, valid)
        self.assertTrue(sky[10, 10])
        self.assertFalse(sky[8, 45] or sky[55, 62])
        rays = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
        hits = intersect_sphere(rays, np.array([0.5, 0.2, 0.4]), np.zeros(3), 4.0)
        np.testing.assert_allclose(np.linalg.norm(hits, axis=1), 4.0)

    def test_coverage_term_penalizes_only_undershoot_in_inverse_depth(self):
        residual = mx.array([-0.25, -0.05, 0.0, 0.08, 0.25])
        baseline = np.asarray(depth_penalty(residual))
        guarded = np.asarray(depth_penalty(residual, 0.8))
        self.assertGreater(guarded[0], baseline[0])
        np.testing.assert_allclose(guarded[1:], baseline[1:], atol=1e-7)
        self.assertAlmostEqual(guarded[2], 0.0)

    def test_quaternion_backoff_preserves_normalization_and_sign(self):
        q = np.array([[1.0, 0.0, 0.0, 0.0], [0.5, 0.5, 0.5, 0.5]])
        np.testing.assert_allclose(interpolate(q, -q, 0.5, True), q)
        with self.assertRaises(ValueError):
            interpolate(q, q[:1], 0.3)

    def test_depth_retry_requires_ordered_post_repair_baseline(self):
        report = dict(
            interpolatedSeeds=0,
            personColorsReplaced=0,
            occlusionRepair=dict(
                volumes=[], removed=31, interpolatedFloor=2, interpolatedSurfaces=0
            ),
        )
        first = dict(too_near_percent=5, too_far_or_missing_percent=1, psnr=25)
        after = dict(too_near_percent=2, too_far_or_missing_percent=1.36, psnr=25.04)
        selection = dict(depth_captures=8, rgb_views=12, baseline=first, enhanced=after)
        self.assertIsNone(strength(report, selection))
        report["orderedBaseSHA256"] = "e" * 64
        self.assertLess(strength(report, selection), 0.5)
        self.assertIsNone(strength(report, dict(selection, depth_captures=2)))

    def test_depth_retry_cannot_use_a_same_size_unrepaired_model(self):
        with TemporaryDirectory() as temp:
            base, end, out = (Path(temp) / sub for sub in ("repaired", "fitted", "retry"))
            base.mkdir()
            end.mkdir()
            name = "trained_model_params.npz"
            (base / name).write_bytes(b"repair-a")
            record = dict(orderedBaseSHA256=digest(base / name))
            (end / "training_summary.json").write_text(json.dumps(record))
            (base / name).write_bytes(b"repair-b")
            with self.assertRaisesRegex(ValueError, "post-repair"):
                reduced_step(base, end, out, 0.25)
            self.assertFalse(out.exists())

    def test_background_interpolation_requires_separate_measurement(self):
        report = dict(interpolatedSeeds=0, personColorsReplaced=0, occlusionRepair={})
        self.assertFalse(needs_repair(report))
        report["occlusionRepair"]["interpolatedBackground"] = 128
        self.assertTrue(needs_repair(report))

    def test_retry_preserves_repaired_point_order_and_removal_counts(self):
        from refine_room import model_from
        from x4.refine_x4 import save_stage

        with TemporaryDirectory() as temp:
            base, end, out = (Path(temp) / sub for sub in ("repaired", "fitted", "retry"))
            count = 4
            points = np.arange(3 * count, dtype=np.float32).reshape(1, count, 3)
            params = (
                points,
                np.tile([1.0, 0.0, 0.0, 0.0], (1, count, 1)),
                np.zeros_like(points),
                np.zeros_like(points),
                np.zeros((1, count, 15, 3)),
                np.zeros((1, count)),
            )
            name = "trained_model_params.npz"
            repair = dict(removed=3, interpolatedFloor=1)
            report = dict(normalize_world_space=False, steps=0, occlusionRepair=repair)
            save_stage(base, model_from(params), 3, 3, report)
            fitted = model_from([points + 0.25, *params[1:]])
            save_stage(end, fitted, 3, 3, dict(report, orderedBaseSHA256=digest(base / name)))
            reduced_step(base, end, out, 0.4)
            with np.load(out / name) as data:
                np.testing.assert_allclose(data["means"], points + 0.1)
            self.assertEqual(
                json.loads((out / "training_summary.json").read_text())["occlusionRepair"], repair
            )
            with self.assertRaisesRegex(ValueError, "replace"):
                reduced_step(base, end, out, 0.25)

    def test_selection_gate_does_not_peek_at_test_frames(self):
        rgb = dict(
            psnr=25.0,
            ssim=0.8,
            too_near_percent=7.0,
            too_far_or_missing_percent=1.0,
            aligned_edge_fraction=0.8,
        )
        good = dict(
            baseline=rgb,
            enhanced=dict(rgb, too_near_percent=2.0),
            rgb_views=8,
            depth_views=8,
            depth_captures=5,
        )
        bad = dict(good, enhanced=dict(good["enhanced"], aligned_edge_fraction=0.65))
        self.assertTrue(prefer_cleanup(dict(selection=good, test=bad)))
        self.assertFalse(prefer_cleanup(dict(selection=bad, test=good)))
        rows = [
            dict(name=f"{lens}/frame_{i:05}.jpg", baseline=rgb, enhanced=rgb)
            for lens in ["a_mid", "b_mid"]
            for i in range(1, 7)
        ]
        partitions = partition_results(rows, range(1, 7))
        self.assertFalse(set(partitions["selection"]["times"]) & set(partitions["test"]["times"]))
        self.assertEqual(partitions["selection"]["rgb_views"], 6)

    def test_metric_rewards_correct_edges_only(self):
        ref = np.zeros((100, 140, 3), np.float32)
        ref[:, 70:] = 1
        mask = np.ones(ref.shape[:2], bool)
        self.assertGreater(edge_agreement(ref, ref, mask), 0.99)
        self.assertEqual(edge_agreement(ref, 1.0 - ref, mask), 0.0)
        mask[:, 66:74] = False
        self.assertIsNone(edge_agreement(ref, ref, mask))

    def test_camera_flight_never_bridges_a_registration_jump(self):
        ids = np.arange(1, 14)
        centers = np.column_stack([ids.astype(float), np.zeros((13, 2))])
        centers[7:, 0] += 35.0
        r = Rotation.from_euler("y", np.arange(13)[:, None], degrees=True).as_matrix()
        matrices, p, first, last = automatic_path(ids, centers, r, ids / 3, 132)
        self.assertEqual((first, last), (1, 7))
        self.assertLess(np.max(p[:, 0]), 7.01)
        np.testing.assert_allclose(
            np.einsum("fij,fj->fi", matrices[:, :3, :3], p) + matrices[:, :3, 3], 0.0, atol=1e-5
        )
        with self.assertRaises(ValueError):
            automatic_path(ids, centers, r, np.ones(13), 20)

    def test_automatic_gallery_covers_both_lenses_and_motion(self):
        views = [
            SimpleNamespace(name=f"{cam}/frame_{i:05}.jpg")
            for cam in ["a_mid", "b_mid", "a_down"]
            for i in range(1, 40)
        ]
        chosen = choose_views(views, True, {"b/frame_00006.jpg": 0.1})
        self.assertIn("b_mid/frame_00006.jpg", [v.name for v in chosen])
        self.assertEqual(set(s.name.split("/")[0] for s in chosen), {"a_mid", "b_mid"})

    def test_framing_orbit_derived_from_poses(self):
        views = []
        for angle in np.arange(0, 360, 30):
            r = Rotation.from_euler("y", angle, degrees=True)
            center = -2 * r.as_matrix()[2]
            views.append(
                SimpleNamespace(
                    projection_center=lambda v=center: v,
                    cam_from_world=lambda rot=r: SimpleNamespace(
                        rotation=SimpleNamespace(matrix=rot.as_matrix)
                    ),
                )
            )
        focus, radius, _, walk = framing(views, False)
        self.assertFalse(walk)
        self.assertAlmostEqual(radius, 2.0)
        np.testing.assert_allclose(focus, 0.0, atol=1e-6)
        self.assertTrue(framing(views, True)[-1])


class PublicationTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.work = self.root / "reconstruction"
        self.work.mkdir()
        self.scene = self.root / "scene"
        (self.scene / "views").mkdir(parents=True)
        (self.root / "source").mkdir()
        self.source = self.root / "source/test.mov"
        self.source.write_bytes(b"synthetic sample source")
        self.evidence = self.work / "test.json"
        self.evidence.write_bytes(b"{}")
        self.meta = dict(
            automatic=dict(renderedViewsOnly=True),
            models=[dict(id="automatic", model="model.spz", download="model.ply", splats=1)],
            defaultModel="automatic",
            shots=[dict(name="s", image="views/test.webp")],
            homeView="s",
            preview="preview.mp4",
        )
        for key in ["model.spz", "model.ply", "views/test.webp", "preview.mp4"]:
            (self.scene / key).write_bytes(key.encode())
        (self.scene / "scene.json").write_text(json.dumps(self.meta))
        report = dict(
            assets=inventory(self.scene),
            source=dict(name=self.source.name, sha256=digest(self.source)),
            evidence={"test.json": file_record(self.evidence)},
            code=dict(sha256="fixture"),
            exportChecks={},
            codeStable=True,
        )
        (self.work / "provenance.json").write_text(json.dumps(report))

    def test_worker_refuses_reuse(self):
        with self.assertRaises(ValueError):
            process(self.source, self.work, "detail", {}, None)

    def test_proof_detects_changed_published_file(self):
        self.assertTrue(verify(self.root, self.source)["verified"])
        (self.scene / "model.spz").write_bytes(b"different synthetic model")
        with self.assertRaisesRegex(ValueError, "Published scene"):
            verify(self.root, self.source)

    def test_proof_detects_extra_raw_texture(self):
        (self.scene / "texture-views").mkdir()
        with self.assertRaisesRegex(ValueError, "texture"):
            validate_scene(self.scene)

    def test_proof_detects_changed_evidence(self):
        self.evidence.write_bytes(b"edited test fixture")
        with self.assertRaisesRegex(ValueError, "Changed job evidence"):
            verify(self.root)

    def test_proof_detects_wrong_source(self):
        wrong = self.root / "other.mp4"
        wrong.write_bytes(b"another sample")
        with self.assertRaisesRegex(ValueError, "Source differs"):
            verify(self.root, wrong)

    def test_offline_model_and_shots_are_byte_identical(self):
        payload = dict(
            scene=self.meta,
            assets={
                "views/test.webp": "data:image/webp;base64,"
                + base64.b64encode(b"views/test.webp").decode()
            },
            model=base64.b64encode(b"model.spz").decode(),
        )
        path = self.root / "test.html"
        for valid in [True, False]:
            if not valid:
                payload["model"] = base64.b64encode(b"model-2.spz").decode()
            path.write_text(
                '<script type="application/json" id="embedded-scene">'
                + json.dumps(payload)
                + "</script>"
            )
            if valid:
                validate_offline(self.scene, self.meta, path)
            else:
                with self.assertRaisesRegex(ValueError, "Standalone viewer"):
                    validate_offline(self.scene, self.meta, path)

    def test_linked_asset_cannot_enter_proof(self):
        (self.scene / "unexpected").symlink_to(self.source)
        with self.assertRaisesRegex(ValueError, "linked asset"):
            inventory(self.scene)


if __name__ == "__main__":
    unittest.main()
