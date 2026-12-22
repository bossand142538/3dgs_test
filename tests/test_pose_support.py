"""Only registered perspectives with measured landmarks may enter training."""

import sqlite3
import sys
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pycolmap as pc

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from pose_support import MIN_LANDMARKS, recheck_planar_pairs, supported_candidate


class PoseSupportTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_weak_frame_can_invalidate_another_but_never_a_supported_frame(self):
        model = pc.Reconstruction()
        model.add_camera_with_trivial_rig(
            pc.Camera.create_from_model_name(1, "PINHOLE", 80, 96, 64)
        )
        # Three cameras observe every point. A fourth initially reaches the
        # threshold thanks to one two-view track shared only with a weak fifth.
        xy = np.column_stack([np.arange(MIN_LANDMARKS) + 40, np.full(MIN_LANDMARKS, 32)])
        for i in range(1, 6):
            image = pc.Image(name=f"{i}.jpg", keypoints=xy - [i, 0], camera_id=1, image_id=i)
            pose = pc.Rigid3d(pc.Rotation3d(), np.array([-i / 80, 0.0, 0.0]))
            model.add_image_with_trivial_frame(image, pose)
        for j in range(MIN_LANDMARKS + 1):
            track = pc.Track()
            views = (1, 2, 3, 4) if j < MIN_LANDMARKS - 1 else (1, 2, 3)
            if j == MIN_LANDMARKS:
                views = (4, 5)
            for v in views:
                track.add_element(v, min(j, MIN_LANDMARKS - 1))
            model.add_point3D(np.array([(j - 8) / 80, 0.0, 1.0]), track, np.zeros(3, "u1"))
        source = self.root / "input"
        source.mkdir()
        model.write_binary(source)
        output, kept, removed = supported_candidate(self.root, source, 5)
        self.assertEqual(removed, {"5.jpg": 1, "4.jpg": MIN_LANDMARKS - 1})
        self.assertEqual(kept.num_reg_frames(), 3)
        self.assertEqual(pc.Reconstruction(source).num_reg_frames(), 5)
        for idx, im in kept.images.items():
            np.testing.assert_array_equal(
                im.projection_center(), model.images[idx].projection_center()
            )
        path, _, removed = supported_candidate(self.root, output, 3)
        self.assertEqual(path, output)
        self.assertFalse(removed)
        self.assertIsNone(supported_candidate(self.root, source, 10))

    def test_epipolar_retry_can_only_reuse_existing_masked_matches(self):
        source = self.root / "matches.db"
        retry = self.root / "retry.db"
        rng = np.random.default_rng(261)
        n = 180
        xy = rng.uniform([50, 10], [610, 450], (n, 2))
        second = xy - np.column_stack(
            [np.r_[np.full(145, 4.5), rng.uniform(15, 40, 35)], np.zeros(n)]
        )
        # The last keypoint is deliberately absent from the eligible matches.
        pairs = np.repeat(np.arange(n - 1, dtype="<u4")[:, None], 2, axis=1)
        with closing(sqlite3.connect(source)) as db, db:
            db.executescript("""
                CREATE TABLE cameras (model, width, height, params);
                CREATE TABLE keypoints (image_id, rows, cols, data);
                CREATE TABLE matches (pair_id, rows, data);
                CREATE TABLE two_view_geometries (pair_id, rows, data, config, F, H, E, qvec, tvec);
            """)
            params = np.array([500, 320, 240, 0], "<f8").tobytes()
            db.execute("INSERT INTO cameras VALUES (2, 640, 480, ?)", (params,))
            for i, pts in enumerate((xy, second), 1):
                db.execute(
                    "INSERT INTO keypoints VALUES (?, ?, 2, ?)", (i, n, pts.astype("<f4").tobytes())
                )
            db.execute(
                "INSERT INTO matches VALUES (2147483649, ?, ?)", (len(pairs), pairs.tobytes())
            )
            db.execute(
                "INSERT INTO two_view_geometries (pair_id, rows, config) VALUES (2147483649,145,6)"
            )
        before = source.read_bytes()
        self.assertEqual(recheck_planar_pairs(source, retry), 1)
        self.assertEqual(source.read_bytes(), before)
        with closing(sqlite3.connect(retry)) as db:
            count, data = db.execute("SELECT rows,data FROM two_view_geometries").fetchone()
        self.assertGreater(count, 145)
        new_pairs = np.frombuffer(data, "<u4").reshape(count, 2)
        self.assertTrue(set(map(tuple, new_pairs)) <= set(map(tuple, pairs)))
        with self.assertRaises(FileExistsError):
            recheck_planar_pairs(source, retry)
