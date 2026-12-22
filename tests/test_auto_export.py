"""Exercise the real PLY and SPZ codecs with independent synthetic checkpoints."""

import gzip
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from export_scene import export_ply, export_spz
from verify_scene import inventory, validate_geometry


class ExportAuditTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.scene = self.root / "scene"
        self.scene.mkdir()
        rng = np.random.default_rng(901)
        n = 16
        self.model = dict(model="model.spz", download="model.ply", splats=n)
        self.params = dict(
            active_sh_degree=np.array(2),
            max_sh_degree=np.array(3),
            means=rng.normal(size=(1, n, 3)).astype("f4"),
            opacity_logits=np.linspace(-20, 20, n, dtype="f4").reshape(1, n),
            log_scales=np.full((1, n, 3), -5, dtype="f4"),
            quats_wxyz=np.tile(np.array([1, 0, 0, 0], dtype="f4"), (1, n, 1)),
            features_dc=rng.uniform(-1, 1, (1, n, 3)).astype("f4"),
            features_rest=rng.uniform(-0.2, 0.2, (1, n, 15, 3)).astype("f4"),
        )
        self.checkpoint = self.root / "a.npz"
        np.savez(self.checkpoint, **self.params)
        self.publish(self.checkpoint, "model")

    def publish(self, checkpoint, stem):
        path = self.scene / f"{stem}.ply"
        count = export_ply(checkpoint, path)
        export_spz(path, path.with_suffix(".spz"), count)

    def test_real_encoding_roundtrip_leaves_directory_intact(self):
        prior = inventory(self.scene)
        result = validate_geometry(self.scene, self.model, self.checkpoint)
        self.assertTrue(result["spzMatches"])
        self.assertEqual(result["matchedParametersPerPoint"], 14 + 3 * 8)
        self.assertLessEqual(result["maxPositionError"], 1 / 4096)
        self.assertEqual(prior, inventory(self.scene))

    def test_precise_appearance_uses_standard_v3_and_real_training_coefficients(self):
        file = self.scene / "precise.spz"
        export_spz(self.scene / "model.ply", file, self.model["splats"], precise=True)
        with gzip.open(file, "rb") as stream:
            self.assertEqual(stream.read(8), b"NGSP\x03\0\0\0")
        model = dict(self.model, model=file.name, spzSHBits=8)
        result = validate_geometry(self.scene, model, self.checkpoint)
        self.assertEqual(result["spzSHBits"], 8)
        self.assertEqual(result["shOutsideRange"], 0)
        self.assertLess(result["shRMSE"], 1 / 256)

    def test_old_colour_precision_cannot_pass_as_high_precision(self):
        with self.assertRaisesRegex(ValueError, "SPZ colour precision"):
            validate_geometry(self.scene, dict(self.model, spzSHBits=8), self.checkpoint)

    def test_mismatch_despite_equal_counts_and_positions(self):
        for key in ("opacity_logits", "log_scales", "quats_wxyz", "features_dc", "features_rest"):
            with self.subTest(key=key):
                changed = self.params[key].copy()
                changed.flat[1] += 0.25
                other = self.root / f"{key}.npz"
                np.savez(other, **{**self.params, key: changed})
                with self.assertRaisesRegex(ValueError, "PLY differs"):
                    validate_geometry(self.scene, self.model, other)

    def test_reject_spz_from_other_checkpoint(self):
        other = self.root / "b.npz"
        np.savez(other, **{**self.params, "means": self.params["means"] + 1.0})
        self.publish(other, "different")
        model = dict(self.model, model="different.spz")
        with self.assertRaisesRegex(ValueError, "Compressed scene"):
            validate_geometry(self.scene, model, self.checkpoint)


if __name__ == "__main__":
    unittest.main()
