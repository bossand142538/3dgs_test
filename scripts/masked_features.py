"""Overlap SIFT extraction with segmentation. Match only fully masked features."""

import sqlite3
from contextlib import closing

import cv2
import numpy as np


def filter_rows(mask, shape, points, descriptors):
    """Mirror COLMAP's MaskFeatures after keypoints are back in sensor coordinates."""
    if mask is None or mask.shape != shape:
        raise ValueError("Feature mask dimensions differ from the image")
    if len(points) != len(descriptors) or not np.isfinite(points[:, :2]).all():
        raise ValueError("Malformed SIFT observations")
    # COLMAP casts the scaled floating point coordinates to int (towards zero).
    x, y = points[:, :2].astype(np.int64).T
    h, w = shape
    valid = (x >= 0) & (y >= 0) & (x < w) & (y < h)
    valid[valid] = mask[y[valid], x[valid]] != 0
    return points[valid], descriptors[valid]


def apply_masks(database, folder, expected):
    """Commit all masks together in a private database, before any matching."""
    if not database.is_file() or not expected:
        raise ValueError("Missing SIFT database or image list")
    with closing(sqlite3.connect(database)) as db, db:
        db.execute("PRAGMA secure_delete=ON")
        db.execute("BEGIN IMMEDIATE")
        for table in ("matches", "two_view_geometries"):
            if db.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone():
                raise ValueError("Feature masking requires an unmatched reconstruction")
        photos = db.execute(
            "SELECT i.image_id,i.name,c.height,c.width FROM images i "
            "JOIN cameras c ON i.camera_id=c.camera_id ORDER BY i.name"
        ).fetchall()
        if [row[1] for row in photos] != sorted(expected):
            raise ValueError("Incomplete feature extraction")
        total = removed = 0
        for index, name, h, w in photos:
            if "/" in name or name in {"..", "."}:
                raise ValueError("Expected a plain perspective frame name")
            mask = cv2.imread(str(folder / (name + ".png")), cv2.IMREAD_GRAYSCALE)
            original = []
            for table, dtype, columns in (
                ("keypoints", "<f4", (4, 6)),
                ("descriptors", "u1", (128,)),
            ):
                entry = db.execute(
                    f"SELECT rows,cols,data FROM {table} WHERE image_id=?", (index,)
                ).fetchone()
                if entry is None or entry[0] < 0 or entry[1] not in columns:
                    raise ValueError("Unsupported SIFT database layout")
                n, k, data = entry
                original.append(np.frombuffer(data or b"", dtype).reshape(n, k))
            points, descriptors = filter_rows(mask, (h, w), *original)
            total += len(original[0])
            if len(original[0]) == len(points):
                continue
            removed += len(original[0]) - len(points)
            for table, values in (("keypoints", points), ("descriptors", descriptors)):
                db.execute(
                    f"UPDATE {table} SET rows=?, data=? WHERE image_id=?",
                    (len(values), values.tobytes(), index),
                )
    return dict(frames=len(photos), detected=total, excluded=removed, retained=total - removed)
