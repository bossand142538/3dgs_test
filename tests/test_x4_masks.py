"""X4 motion masks and independent support after fisheye reprojection."""

import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np
import pycolmap as pc

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
from x4.mask_people import apply_masks, make_masks, persistent_regions


class X4MaskTest(unittest.TestCase):
    def test_parallel_vision_pairs_each_raw_image_with_its_sfm_thumbnail(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for lens in "ab":
                for path in [root / "raw" / lens, root / "sfm/images" / lens]:
                    path.mkdir(parents=True)
                for n in range(1, 6):
                    (root / "raw" / lens / f"{n:04d}.jpg").touch()
                    (root / "sfm/images" / lens / f"frame_{n:05d}.jpg").touch()

            def fake_vision(command, *, check):
                self.assertTrue(check)
                if command[0] == "swiftc":
                    return
                for raw, sfm, destination in zip(
                    command[1::3], command[2::3], command[3::3], strict=True
                ):
                    lens = raw.parent.name
                    n = int(raw.stem)
                    self.assertEqual(
                        sfm, root / "sfm/images" / lens / f"frame_{n:05d}.jpg"
                    )
                    # Distinct marks on simultaneous frames from the two lenses.
                    soft = np.zeros((80, 80), np.uint8)
                    x = 12 if lens == "a" else 52
                    soft[n * 10 : n * 10 + 4, x : x + 4] = 255
                    self.assertTrue(cv2.imwrite(str(destination), soft))

            with (
                patch("x4.mask_people.subprocess.run", side_effect=fake_vision),
                patch("x4.mask_people.apply_masks") as apply,
            ):
                make_masks(root, stride=2)
            self.assertEqual(apply.call_count, 2)
            for lens in "ab":
                paths = sorted((root / "moving" / lens).glob("*.png"))
                self.assertEqual([int(p.stem) for p in paths], [1, 3, 5])
                for path in paths:
                    mask = cv2.imread(str(path), 0)
                    self.assertEqual(mask.shape, (800, 800))
                    row = int(path.stem) * 100 + 20
                    self.assertEqual(mask[row, 140], 255 if lens == "a" else 0)
                    self.assertEqual(mask[row, 540], 255 if lens == "b" else 0)

    def test_persistent_person_propagates_to_sfm_and_training_only_when_present(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for folder in ("moving/b", "sfm/images/b", "sfm/masks/b"):
                (root / folder).mkdir(parents=True)
            paths = []
            for n in range(1, 13):
                photo = np.full((1600, 1600), 190, np.uint8)
                mask = np.zeros((800, 800), np.uint8)
                static = np.full_like(photo, 255)
                static[:50] = 0
                if n != 6:
                    photo[300:700, 200:600] = 40
                if n in {1, 4, 7, 10}:
                    mask[150:350, 100:300] = 255
                if n == 5:
                    mask[600:620, 350:370] = 255
                paths.append(root / "moving/b" / f"{n:04}.png")
                cv2.imwrite(str(paths[-1]), mask)
                cv2.imwrite(str(root / "sfm/images/b" / f"frame_{n:05}.jpg"), photo)
                cv2.imwrite(str(root / "sfm/masks/b" / f"frame_{n:05}.jpg.png"), static)

            apply_masks(root, "b", paths)
            for n in (5, 6):
                moving = cv2.imread(str(paths[n - 1]), 0)
                static = cv2.imread(
                    str(root / "sfm/masks/b" / f"frame_{n:05}.jpg.png"), 0
                )
                self.assertEqual(moving[250, 200], 255 if n == 5 else 0)
                self.assertEqual(static[500, 400], 0 if n == 5 else 255)
                self.assertEqual(static[10, 500], 0)
                self.assertEqual(moving[610, 360], 255 if n == 5 else 0)
                self.assertEqual(static[1220, 720], 0 if n == 5 else 255)

    def test_transient_and_unstable_detections_never_become_permanent(self):
        gray = np.zeros((20, 100, 100), dtype=np.uint8)
        masks = np.zeros_like(gray)
        masks[:6, 10:40, 10:40] = 255  # one brief appearance
        masks[::2, 50:80, 50:80] = 255
        gray[::2, 50:80, 50:80] = 240  # repeated passes, no stable foreground
        self.assertEqual(persistent_regions(gray, masks), [])
        self.assertEqual(persistent_regions(gray[:5], masks[:5]), [])

    def test_four_detections_in_sparse_clip_require_temporal_spread(self):
        gray = np.zeros((35, 100, 100), dtype=np.uint8)
        masks = np.zeros_like(gray)
        masks[[12, 15, 31, 32], 10:40, 10:40] = 255
        masks[[12, 15, 18, 19], 50:80, 50:80] = 255
        regions = persistent_regions(gray, masks)
        self.assertEqual(len(regions), 1)
        self.assertTrue(regions[0][0][25, 25])
        self.assertFalse(regions[0][0][65, 65])

    def test_duplicate_headings_do_not_replace_a_masked_second_capture(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            sparse = root / "sfm/sparse/0"
            sparse.mkdir(parents=True)
            (root / "captures.json").write_text("[1, 2]")
            (root / "sfm/calibrated-rig.json").write_text(json.dumps([{"cameras": []}]))
            model = pc.Reconstruction()
            model.add_camera_with_trivial_rig(
                pc.Camera(
                    camera_id=1,
                    model="PINHOLE",
                    width=1600,
                    height=1600,
                    params=[400.0, 400.0, 800.0, 800.0],
                )
            )
            for n in (1, 2):
                name = f"frame_{n:05}.jpg"
                shift = 0.1 * (n - 1)
                features = np.array([[600.0, 800.0], [1000.0, 800.0]]) - [
                    400 * shift,
                    0,
                ]
                image = pc.Image(
                    name="a/" + name, keypoints=features, camera_id=1, image_id=n
                )
                pose = pc.Rigid3d(pc.Rotation3d(), np.array([-shift, 0.0, 0.0]))
                model.add_image_with_trivial_frame(image, pose)
                for view in ("mid", "left", "right", "up", "down"):
                    folder = root / "colmap/masks" / f"a_{view}"
                    folder.mkdir(parents=True, exist_ok=True)
                    mask = np.full((1152, 1152), 255, np.uint8)
                    if n == 2 and view == "mid":
                        mask[:, 576:] = 0
                    if n == 2 and view == "right":
                        mask[:] = 0
                    cv2.imwrite(str(folder / (name + ".png")), mask)
            for j, x in enumerate([-0.5, 0.5]):
                track = pc.Track()
                track.add_element(1, j)
                track.add_element(2, j)
                model.add_point3D(np.array([x, 0.0, 1.0]), track, np.zeros(3, np.uint8))
            model.write(sparse)
            subprocess.run(
                [sys.executable, SCRIPTS / "x4/project_views.py", "model", root],
                check=True,
                stdout=subprocess.PIPE,
            )
            projected = pc.Reconstruction(root / "colmap/sparse")
            self.assertEqual(projected.num_points3D(), 1)
            self.assertLess(next(iter(projected.points3D.values())).xyz[0], 0)
