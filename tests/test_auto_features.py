"""Check the overlapped feature extractor against COLMAP's pixel and row rules."""

import sqlite3
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from masked_features import apply_masks, filter_rows, ordered_observations


class FeatureTests(unittest.TestCase):
    def setUp(self):
        self.mask = np.array([[0, 5, 0], [255, 0, 255]], dtype="u1")
        self.xy = np.array(
            [[1.99, 0.7], [2.5, 0], [2.0, 1.7], [0, 1.3], [3, 1], [-1, 1], [0.1, 2]], "<f4"
        )
        self.kp = np.pad(self.xy, ((0, 0), (0, 4)))
        self.desc = np.arange(7 * 128, dtype="i4").reshape(7, 128).astype("u1")

    def test_canonical_order_is_independent_of_metal_workgroup_order(self):
        points = self.kp.copy()
        points[1] = points[0]
        expected = ordered_observations(points, self.desc)
        shuffled = np.array([6, 1, 0, 4, 5, 3, 2])
        actual = ordered_observations(points[shuffled], self.desc[shuffled])
        for left, right in zip(expected, actual, strict=True):
            np.testing.assert_array_equal(left, right)
        self.assertEqual(
            sorted(zip(map(bytes, points), map(bytes, self.desc))),
            sorted(zip(map(bytes, actual[0]), map(bytes, actual[1]))),
        )

    def test_keeps_descriptor_order_and_rejects_offscreen(self):
        a, b = filter_rows(self.mask, self.mask.shape, self.kp, self.desc)
        np.testing.assert_array_equal(a, self.kp[[0, 2, 3]])
        np.testing.assert_array_equal(b, self.desc[[0, 2, 3]])
        with self.assertRaises(ValueError):
            filter_rows(self.mask, (3, 2), self.kp, self.desc)
        with self.assertRaises(ValueError):
            filter_rows(self.mask, self.mask.shape, self.kp, self.desc[:-1])

    def stage(self, folder):
        root = Path(folder)
        path = root / "staged.db"
        with closing(sqlite3.connect(path)) as db, db:
            db.executescript("""
                CREATE TABLE cameras(camera_id, height, width);
                INSERT INTO cameras VALUES(5,2,3);
                CREATE TABLE images(image_id,name,camera_id);
                INSERT INTO images VALUES(9,'b.jpg',5),(2,'a.jpg',5);
                CREATE TABLE matches(pair_id);
                CREATE TABLE two_view_geometries(pair_id);
                CREATE TABLE keypoints(image_id,rows,cols,data);
                CREATE TABLE descriptors(image_id,rows,cols,data);
            """)
            for name, i in [("a.jpg", 2), ("b.jpg", 9)]:
                self.assertTrue(cv2.imwrite(str(root / (name + ".png")), self.mask))
                db.execute("INSERT INTO keypoints VALUES(?,7,6,?)", (i, self.kp.tobytes()))
                db.execute("INSERT INTO descriptors VALUES(?,7,128,?)", (i, self.desc.tobytes()))
        return path, root, ["b.jpg", "a.jpg"]

    def test_two_lenses_require_distinct_mask_files_in_the_rig_layout(self):
        with tempfile.TemporaryDirectory() as folder:
            path, root, _ = self.stage(folder)
            names = ["a/frame_00001.jpg", "b/frame_00001.jpg"]
            with closing(sqlite3.connect(path)) as db, db:
                db.executemany(
                    "UPDATE images SET name=? WHERE image_id=?", zip(names, [2, 9], strict=True)
                )
            for lens in "ab":
                (root / lens).mkdir()
            cv2.imwrite(str(root / (names[0] + ".png")), self.mask)
            cv2.imwrite(str(root / (names[1] + ".png")), np.zeros_like(self.mask))
            with self.assertRaises(ValueError):
                apply_masks(path, root, names)
            with self.assertRaises(ValueError):
                apply_masks(path, root, names[:1], rig=True)
            result = apply_masks(path, root, names, canonical=True, rig=True)
            self.assertEqual(result, dict(frames=2, detected=14, retained=3, excluded=11))
            with closing(sqlite3.connect(path)) as db:
                self.assertEqual(
                    db.execute("SELECT rows FROM descriptors ORDER BY image_id").fetchall(),
                    [(3,), (0,)],
                )

    def test_rig_refuses_unexpected_lens_or_traversal(self):
        with tempfile.TemporaryDirectory() as folder:
            path, root, _ = self.stage(folder)
            for name in ("c/frame_00001.jpg", "a/../frame_00001.jpg", "../a.jpg"):
                with closing(sqlite3.connect(path)) as db, db:
                    db.execute("UPDATE images SET name=? WHERE image_id=2", (name,))
                with self.assertRaises(ValueError):
                    apply_masks(path, root, [name, "b.jpg"], rig=True)

    def test_all_frames_filtered_before_matching(self):
        with tempfile.TemporaryDirectory() as folder:
            path, root, photos = self.stage(folder)
            result = apply_masks(path, root, photos)
            self.assertEqual(result, dict(detected=14, excluded=8, frames=2, retained=6))
            with closing(sqlite3.connect(path)) as db, db:
                expected = self.desc[[0, 2, 3]].tobytes()
                rows = db.execute("SELECT rows, data FROM descriptors").fetchall()
                self.assertEqual(rows, [(3, expected)] * 2)
                db.execute("INSERT INTO matches VALUES(19)")
            with self.assertRaises(ValueError):
                apply_masks(path, root, photos)

    def test_unsupported_schema_rolls_back_earlier_images(self):
        with tempfile.TemporaryDirectory() as folder:
            path, root, photos = self.stage(folder)
            with closing(sqlite3.connect(path)) as db, db:
                db.execute("UPDATE descriptors SET cols=51 WHERE image_id=9")
            with self.assertRaises(ValueError):
                apply_masks(path, root, photos)
            with closing(sqlite3.connect(path)) as db:
                self.assertEqual(db.execute("SELECT SUM(rows) FROM descriptors").fetchone(), (14,))
                self.assertEqual(db.execute("SELECT SUM(rows) FROM keypoints").fetchone(), (14,))
