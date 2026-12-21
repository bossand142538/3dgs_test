"""Both stored and compressed training checkpoints must contain exactly the same data."""

import inspect
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from refine_room import model_from, save_model_parameters_npz
from studio_checkpoint import defer_spz, save_checkpoint
import train_360_points_multiview_3dgs_mlx as trainer


class CheckpointTests(unittest.TestCase):
    def test_stored_array_compatibility(self):
        rng = np.random.default_rng(17)
        params = [
            rng.normal(size=(1, 13, *shape)) for shape in ((3,), (4,), (3,), (3,), (15, 3), ())
        ]
        model = model_from(params)
        summary = dict(normalize_world_space=False, steps=100, title="ทดสอบ")
        with TemporaryDirectory() as root:
            a, b = (Path(root) / name for name in ["vendor.npz", "studio.npz"])
            save_model_parameters_npz(a, model, "sh", 3, 3, summary)
            save_checkpoint(b, model, "sh", 3, 3, summary)
            with np.load(a, allow_pickle=False) as left, np.load(b, allow_pickle=False) as right:
                self.assertEqual(set(left.files), set(right.files))
                for name in left.files:
                    self.assertEqual(left[name].dtype, right[name].dtype)
                    np.testing.assert_array_equal(left[name], right[name])
            restored = trainer.load_sh_checkpoint(b, 3)
            np.testing.assert_array_equal(np.asarray(restored.means), np.asarray(model.means))
            with self.assertRaises(FileExistsError):
                save_checkpoint(b, model, "sh", 3, 3, summary)

    def test_studio_only_defers_intermediate_spz_exports(self):
        original = inspect.getsource(trainer.main)
        source = defer_spz(original)
        compile(source, "<studio>", "exec")
        self.assertNotIn("export_trained_spz(", source)
        self.assertIn("save_model_parameters_npz(", source)
        self.assertIn("training_summary.json", source)
        self.assertIn("export_trained_spz(", inspect.getsource(trainer.main))
        with self.assertRaises(RuntimeError):
            defer_spz(original.replace("export_trained_spz(", "changed("))
