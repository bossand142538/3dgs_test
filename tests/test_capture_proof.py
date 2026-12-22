"""Changes to any training frame, mask or seed must be visible in the report."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pycolmap as pc

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from capture_proof import record_inputs, verify_inputs
from observed_tracks import check_seeds


class TrainingInputsTest(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.work = w = Path(root.name) / "reconstruction"
        for d in (
            "colmap-stereo/sparse",
            "colmap/masks",
            "colmap/images",
            "colmap/sparse",
            "stereo",
            "frames",
            "training",
            "global/0",
            "occlusion-observations",
        ):
            (w / d).mkdir(parents=True)
        for name in ("images", "masks"):
            (w / "colmap-stereo" / name).symlink_to(w / "colmap" / name, target_is_directory=True)
        (w / "sampling.json").write_text("{}")
        (w / "sparse-model.txt").write_text("global/0")
        (w / "training/split.json").write_text(json.dumps({"holdout_capture_indices": [1]}))
        (w / "colmap-stereo/initialization.json").write_text(
            json.dumps({"holdoutTimes": [1], "observedEdges": {}})
        )
        (w / "occlusion-observations/instances.png").write_bytes(b"detection")
        model = pc.Reconstruction()
        cam = pc.Camera(model="PINHOLE", camera_id=1, width=32, height=24, params=[20, 20, 16, 12])
        model.add_camera_with_trivial_rig(cam)
        for i in [1, 2]:
            name = f"frame_{i:05}.jpg"
            file = pc.Image(name=name, image_id=i, camera_id=1)
            model.add_image_with_trivial_frame(file, pc.Rigid3d())
            (w / "colmap/images" / name).write_bytes(b"rectified")
            (w / "colmap/masks" / (name + ".png")).write_bytes(b"mask")
            (w / "frames" / name).write_bytes(b"sensor")
        model.write(w / "colmap-stereo/sparse")

    def test_camera_path_comes_from_recorded_training_cameras_and_times(self):
        w = self.work
        (w / "sampling.json").write_text(json.dumps(dict(
            indices=[1, 2], selected=2, sourceFrames=[1, 4], times=[0, 0.125], clock="decoded",
        )))
        record_inputs(w)
        self.assertEqual(verify_inputs(w)["photos"], 2)
        file = w / "camera-track.json"
        path = json.loads(file.read_text())
        self.assertEqual(path["sourceFrames"], [1, 4])
        self.assertEqual(path["cameras"][0]["principalPoint"], [0.5, 0.5])
        path["cameras"][0]["position"][0] += 1
        file.write_text(json.dumps(path))
        with self.assertRaisesRegex(ValueError, "camera path"):
            verify_inputs(w)
        file.unlink()
        with self.assertRaisesRegex(ValueError, "changed"):
            verify_inputs(w)

    def test_before_and_after_preparation_inputs_must_match(self):
        w = self.work
        record_inputs(w)
        self.assertEqual(verify_inputs(w)["photos"], 2)
        # Publication may create the independent track audit after input recording.
        (w / "occlusion-observations/proof.json").write_text("{}")
        self.assertEqual(verify_inputs(w)["photos"], 2)
        for name in (
            "colmap/masks/frame_00002.jpg.png",
            "frames/frame_00002.jpg",
            "colmap/images/frame_00001.jpg",
            "occlusion-observations/instances.png",
        ):
            path = w / name
            old = path.read_bytes()
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "changed"):
                path.write_bytes(b"adjusted")
                verify_inputs(w)
            path.write_bytes(old)
        with self.assertRaises(FileExistsError):
            record_inputs(w)

    def test_cannot_release_hidden_pixels_in_a_test_frame(self):
        out = self.work / "colmap-stereo/masks"
        out.unlink()
        out.mkdir()
        for i in [1, 2]:
            (out / f"frame_{i:05}.jpg.png").write_bytes(b"other")
        with self.assertRaisesRegex(ValueError, "withheld mask"):
            record_inputs(self.work)

    def test_other_job_cannot_supply_lookalike_input(self):
        p = self.work / "colmap/images/frame_00001.jpg"
        p.rename(self.work.parent / "old.jpg")
        p.symlink_to(self.work.parent / "old.jpg")
        with self.assertRaisesRegex(ValueError, "External"):
            record_inputs(self.work)

    def test_training_point_must_equal_its_measured_location_and_rgb(self):
        rows = np.array([[1.0, 2.0, 3.0, 17, 18, 19], [4.0, 5.0, 6.0, 72, 33, 25]])
        points = {
            i + 1: SimpleNamespace(xyz=r[:3].copy(), color=r[3:6].astype("u1"))
            for i, r in enumerate(rows)
        }
        model = SimpleNamespace(points3D=points)
        valid = np.array([0, 1])
        self.assertEqual(check_seeds(rows, valid, valid + 1, model), 2)
        for index, ids in (([0, 2], [1, 2]), ([1, 0], [2, 1]), ([0, 1], [2, 1]), ([1, 1], [2, 2])):
            with self.subTest(index=index), self.assertRaises(ValueError):
                check_seeds(rows, np.array(index), np.array(ids), model)
        points[2].color[2] += 1
        with self.assertRaisesRegex(ValueError, "recorded track"):
            check_seeds(rows, valid, valid + 1, model)
