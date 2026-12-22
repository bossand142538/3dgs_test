"""The second camera path needs evidence from unused pairs and continuous video."""

import copy
import sqlite3
import sys
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pycolmap as pc

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from loop_closure import (
    PAIR_BASE,
    checks,
    consistency,
    dynamics,
    needs_review,
    observed_pairs,
    prefer_revisit,
    retrieve,
)
from perspective import match_pairs


class CameraReview(unittest.TestCase):
    def test_balance_only_when_translational_evidence_is_strong(self):
        from loop_closure import parallax_subset, unit

        a = np.tile([0.0, 0.0, 1.0], (120, 1))
        b = a.copy()
        self.assertIsNone(parallax_subset(a, b))
        b[:12, 0] = 0.02
        self.assertIsNone(parallax_subset(a, unit(b)))
        b[:40, 0] = 0.02
        keep = parallax_subset(a, unit(b))
        self.assertTrue(keep[:40].all())
        self.assertEqual(keep[40:].sum(), 12)
        b[54, 0] = np.nan
        with self.assertRaises(ValueError):
            parallax_subset(a, b)

    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.path = Path(d.name) / "view.db"
        self.names = [f"view_{i:04}.jpg" for i in range(120)]
        rng = np.random.default_rng(877)
        with closing(sqlite3.connect(self.path)) as conn, conn:
            conn.executescript("""
            CREATE TABLE images(image_id INTEGER PRIMARY KEY,name TEXT);
            CREATE TABLE descriptors(image_id INTEGER,cols INTEGER,data BLOB);
            CREATE TABLE keypoints(image_id INTEGER,cols INTEGER,data BLOB);
            CREATE TABLE two_view_geometries(pair_id INTEGER,rows INTEGER,data BLOB);
            """)
            descriptors = rng.integers(0, 128, (60, 80, 128), dtype="u1")
            for i, name in enumerate(self.names):
                idx = len(self.names) - i
                conn.execute("INSERT INTO images VALUES(?,?)", (idx, name))
                conn.execute(
                    "INSERT INTO descriptors VALUES(?,128,?)", (idx, descriptors[i % 60].tobytes())
                )
                xy = np.full((40, 4), i, dtype="<f4")
                xy[:, 1] = np.arange(len(xy))
                conn.execute("INSERT INTO keypoints VALUES(?,4,?)", (idx, xy.tobytes()))

    def test_masked_descriptors_retrieve_repeated_views_and_bound_pairs(self):
        pairs = retrieve(self.path, self.names)
        self.assertIn((self.names[0], self.names[60]), pairs)
        self.assertEqual(pairs, retrieve(self.path, self.names))
        self.assertLessEqual(len(pairs), 40 * 5)
        self.assertTrue(all(self.names.index(b) - self.names.index(a) > 34 for a, b in pairs))
        self.assertEqual(retrieve(self.path, self.names[:23]), [])
        with closing(sqlite3.connect(self.path)) as conn, conn:
            conn.execute("UPDATE descriptors SET data=NULL")
        self.assertEqual(retrieve(self.path, self.names), [])

    def test_validation_pairs_are_disjoint_and_points_follow_camera_names(self):
        candidates = [(self.names[0], self.names[60])]
        used = set(match_pairs(self.names)).union(candidates)
        matches = np.c_[np.arange(25), np.arange(25) + 1].astype("<u4")
        with closing(sqlite3.connect(self.path)) as conn, conn:
            for i in (0, 1):
                key = (60 - i) * PAIR_BASE + (120 - i)
                conn.execute(
                    "INSERT INTO two_view_geometries VALUES(?,25,?)", (key, matches.tobytes())
                )
        audit = checks(self.names, candidates, used, self.path)
        self.assertTrue(used.isdisjoint(audit))
        (row,) = list(observed_pairs(self.path, self.names, audit))
        self.assertTrue(row[-1])
        self.assertEqual(row[:2], (self.names[1], self.names[61]))
        np.testing.assert_array_equal(row[2][:, 0], 1)
        np.testing.assert_array_equal(row[2][:, 1], 1 + np.arange(25))
        np.testing.assert_array_equal(row[3][:, 1], np.arange(25))

    def test_true_elapsed_time_avoids_inventing_a_jump(self):
        times = [0, 0.11, 0.44, 0.63, 0.7, 0.76]
        images = {
            i: SimpleNamespace(
                name=self.names[i],
                has_pose=True,
                num_points3D=115,
                projection_center=lambda t=t: np.array([0, 0, 2 * t]),
            )
            for i, t in enumerate(times)
        }
        scene = SimpleNamespace(images=images)
        info = dynamics(scene, self.names[:6], times)
        self.assertAlmostEqual(info["peakSpeed"], 1)
        self.assertAlmostEqual(info["peakVelocityChange"], 0)
        self.assertEqual(dynamics(scene, self.names[:6], times[:4]), {})
        self.assertEqual(dynamics(scene, self.names[:6], [0] * len(times)), {})
        stats = dict(coverage=1, largestGap=1, peakRelativeMotion=3, minimumLandmarks=115)
        self.assertFalse(needs_review(stats, info))
        stats["minimumLandmarks"] = 22
        self.assertTrue(needs_review(stats, info))

    def check_pair(self, offset):
        c = pc.Camera.create_from_model_name(1, "SIMPLE_RADIAL", 500, 800, 600)
        world = np.array([[-0.5, 0, 4], [0, 0, 4], [0.3, 0.2, 3], [1, 0.1, 6]], dtype="f8")

        def view(name, x):
            return SimpleNamespace(
                name=name,
                has_pose=True,
                camera_id=1,
                projection_center=lambda: np.array([x, 0, 0]),
                cam_from_world=lambda: pc.Rigid3d(),
            )

        m = SimpleNamespace(images={1: view("a", 0), 2: view("b", offset)}, cameras={1: c})
        row = ("a", "b", c.img_from_cam(world), c.img_from_cam(world - [1, 0, 0]), True)
        return consistency(m, [row])["revisits"]["agreement"]

    def test_backward_ray_and_zero_baseline_cannot_win_by_epipolar_error_alone(self):
        self.assertEqual(self.check_pair(1.0), 1)
        self.assertEqual(self.check_pair(-1.0), 0)
        self.assertEqual(self.check_pair(0.0), 0)

    def test_conflicting_evidence_rejects_jump_or_degraded_local_precision(self):
        current = dict(
            geometry=dict(coverage=1, points=1500, reprojectionPixels=0.6),
            motion=dict(peakVelocityChange=3, p95VelocityChange=0.55, p10Landmarks=40),
            validation=dict(
                local=dict(pairs=14, agreement=0.94), revisits=dict(pairs=12, agreement=0.68)
            ),
        )
        trial = copy.deepcopy(current)
        trial["reliable"] = True
        self.assertFalse(prefer_revisit(current, trial))
        trial["validation"]["revisits"]["agreement"] = 0.92
        trial["motion"]["peakVelocityChange"] = 1.3
        self.assertTrue(prefer_revisit(current, trial))
        for group, key, value in (
            ("motion", "peakVelocityChange", 7),
            ("geometry", "coverage", 0.95),
            ("geometry", "reprojectionPixels", 1.2),
            ("geometry", "points", 370),
        ):
            bad = copy.deepcopy(trial)
            bad[group][key] = value
            self.assertFalse(prefer_revisit(current, bad))
        trial["validation"]["local"]["agreement"] = 0.81
        self.assertFalse(prefer_revisit(current, trial))
        trial["reliable"] = False
        self.assertFalse(prefer_revisit(current, trial))
