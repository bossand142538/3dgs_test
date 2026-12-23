"""Test the portable Colab bundle and file selection without allocating a GPU."""

import ast
import base64
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import types
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

COLAB = Path(__file__).resolve().parents[1] / "scripts/colab"
sys.path.insert(0, str(COLAB))
import build_studio
import studio_launcher as launcher
import studio_worker as worker


class StudioNotebookTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_picker_does_not_scan_nested_files_or_show_unsupported_files(self):
        root = self.root
        folder = root / "งาน"
        folder.mkdir()
        (folder / "hidden.mp4").touch()
        (root / "x.INsV").write_bytes(b"x")
        (root / "a.MOV").write_bytes(b"a")
        (root / "notes.md").touch()
        (root / "alias.mp4").symlink_to(root / "notes.md")
        entries = launcher.contents(root, root)
        self.assertEqual(
            [entry["name"] for entry in entries], ["a.MOV", "x.INsV", folder.name]
        )
        self.assertEqual(launcher.selection(root, entries, 1, False), root / "x.INsV")
        for invalid in (-1, 3, False, "0"):
            with self.assertRaises(ValueError):
                launcher.selection(root, entries, invalid, False)
        with self.assertRaises(ValueError):
            launcher.selection(root, entries, 2, False)
        with self.assertRaises(ValueError):
            launcher.checked_path(root.parent, root)
        with self.assertRaises(ValueError):
            launcher.selection(root, [{"name": "../evil.mp4"}], 0, False)

    def test_unique_results_and_complete_saved_jobs(self):
        source = self.root / ("วิดีโอ" * 10 + ".mp4")
        source.write_bytes(b"example")
        folder = self.root / "local"
        folder.mkdir()
        local = launcher.stage_video(source, folder)
        self.assertEqual(local.read_bytes(), source.read_bytes())
        out = self.root / "saved"
        first, second = [launcher.make_output(out, local, "quick") for _ in range(2)]
        self.assertNotEqual(first, second)
        for name in ("viewer.html", "scene.ply", "quality.json"):
            (first / name).write_text("done")
        (second / "viewer.html").touch()
        self.assertEqual(launcher.saved_jobs(out), [{"name": first.name}])

    def test_upload_uses_the_actual_colab_filename_and_rejects_ambiguous_inputs(self):
        def upload(target_dir):
            path = Path(target_dir) / "มุมห้อง (1).MP4"
            path.write_bytes(b"mock media")
            return {str(path): b"mock media"}

        api = types.SimpleNamespace(upload=upload)
        with patch.dict(
            sys.modules, {"google.colab": types.SimpleNamespace(files=api)}
        ):
            local = launcher.stage_video(None, self.root)
            self.assertEqual(local, self.root / "มุมห้อง (1).MP4")
            for result in ({}, {"a.mov": b"a", "b.mov": b"b"}, {"not-video.exe": b"x"}):
                api.upload = lambda target_dir, result=result: result
                with self.assertRaises(ValueError):
                    launcher.stage_video(None, self.root)

    def test_route_mode_requires_x4_and_whole_video(self):
        options = {**launcher.DEFAULTS, "preset": "route"}
        args = launcher.worker_args("python", "clip.INsV", self.root, "out", options)
        self.assertEqual(args[-4:], ["--fps", "2", "--size", "960"])
        self.assertIn("route", args)
        for field in ("start", "duration"):
            with self.assertRaises(ValueError):
                launcher.settings({**options, field: 1})
        with self.assertRaises(ValueError):
            launcher.worker_args("python", "clip.mov", self.root, "out", options)

    def test_lazy_output_picker_and_legacy_folder_are_scoped(self):
        project = self.root / "3dgs_insta360"
        source, output = project / "01 Input", project / "02 Output"
        source.mkdir(parents=True)
        (source / "file.insv").touch()
        (output / "043/sections/000").mkdir(parents=True)
        (output / "043/report.json").write_text("{}")
        (output / "incomplete/sections/001").mkdir(parents=True)
        old = project / "Splat Studio/legacy"
        old.mkdir(parents=True)
        for name in launcher.SCENE_FILES:
            (old / name).touch()
        (output / "alias").symlink_to(old, target_is_directory=True)
        calls = []

        def eval_js(code):
            data = json.loads(code.rsplit(")(", 1)[1][:-1])
            calls.append(data)
            if len(calls) == 1:
                self.assertTrue(data["path"].endswith("01 Input"))
                self.assertFalse(data["savedLoaded"])
                return {**launcher.DEFAULTS, "action": "browse_saved"}
            self.assertTrue(data["saved"][0]["route"])
            self.assertEqual([r["name"] for r in data["saved"]], ["043", "legacy"])
            return {"action": "saved", "index": 1}

        callbacks = types.SimpleNamespace(output=types.SimpleNamespace(eval_js=eval_js))
        display = types.SimpleNamespace(
            HTML=str, clear_output=lambda **kw: None, display=lambda value: None
        )
        with patch.dict(
            sys.modules, {"google.colab": callbacks, "IPython.display": display}
        ):
            action, path, _ = launcher.choose(self.root, output, "A100")
        self.assertEqual((action, path), ("saved", old))

    def test_worker_contract(self):
        defaults = launcher.DEFAULTS
        self.assertEqual(set(launcher.SIZES), set(worker.SIZES))
        args = launcher.worker_args("python", "clip.mp4", self.root, "output", defaults)
        self.assertNotIn("--fps", args)
        self.assertNotIn("--size", args)
        args = launcher.worker_args(
            "python",
            "clip.mp4",
            self.root,
            "output",
            dict(defaults, preset="quality", size=1152, fps=4),
        )
        self.assertEqual(args[-4:], ["--fps", "4", "--size", "1152"])
        for bad in (
            {"start": -1},
            {"duration": float("nan")},
            {"fps": 9},
            {"size": 128},
            {"preset": "invalid"},
            {"start": float("inf")},
        ):
            with self.assertRaises(ValueError):
                launcher.settings({**defaults, **bad})

    def test_result_summary_uses_measured_backends(self):
        prep = {
            "registered_captures": 7,
            "sampled_captures": 10,
            "reprojection_error_px": 0.737,
            "video_decoder": "software",
            "stage_seconds": {"project": 0.35},
            "gpu_profile": {
                "projection": [{"selected": "opencv_cpu"}, {"selected": "cuda_triton"}],
                "sift": {"feature_matching": {"backend": "cuda"}},
            },
        }
        quality = {
            "metrics": {"final_psnr": 18.4, "final_ssim": 0.631},
            "gaussian_count": 12500,
            "device": "A100",
            "scored_views": 10,
            "width": 704,
            "height": 704,
            "acceleration": {"ssim": "torch"},
        }
        (self.root / "preparation.json").write_text(json.dumps(prep))
        (self.root / "quality.json").write_text(json.dumps(quality))
        text = "\n".join(launcher.summary_lines(self.root))
        for word in (
            "7/10",
            "80%",
            "0.737",
            "opencv_cpu",
            "cuda_triton",
            "18.40 dB",
            "feature_matching cuda",
            "project 0.35s",
            "SSIM torch",
        ):
            self.assertIn(word, text)

    def test_retry_reuses_staged_video_and_never_runs_setup_in_viewer(self):
        # The notebook's host interpreter only launches the venv and reads completed output.
        source = self.root / "sample.mp4"
        source.write_bytes(b"test")
        scratch = self.root / "scratch"
        state = {}
        modules = {
            "studio_viewer": types.SimpleNamespace(
                stop=lambda: None, show=lambda folder: None
            ),
            "IPython.display": types.SimpleNamespace(clear_output=lambda **kw: None),
            "google.colab": types.SimpleNamespace(drive=None),
        }
        with (
            patch.dict(sys.modules, modules),
            patch.object(launcher, "DRIVE", self.root),
            patch.object(launcher, "SCRATCH", scratch),
            patch.object(launcher, "gpu_name", return_value="GPU"),
            patch.object(
                launcher, "choose", return_value=("drive", source, launcher.DEFAULTS)
            ) as choose,
            patch.object(launcher, "install", return_value="python") as install,
            patch.object(
                launcher, "run_logged", side_effect=RuntimeError("simulated")
            ) as run,
        ):
            with self.assertRaisesRegex(RuntimeError, "simulated"):
                launcher.launch(state)
            local, _, output, *_ = state["job"]
            self.assertTrue(local.exists())
            self.assertEqual(output.parent.name, "02 Output")
            self.assertEqual(
                set(run.call_args.kwargs["extra_env"]),
                {"SPLAT_SETUP_SECONDS", "SPLAT_INPUT_SECONDS"},
            )
            for name in ("viewer.html", "scene.ply", "quality.json"):
                (output / name).write_text("{}")
            run.side_effect = None
            launcher.launch(state, retry=True)
            self.assertEqual(run.call_args_list[0], run.call_args_list[1])
            self.assertFalse(local.exists())
            self.assertTrue(source.exists())
            self.assertFalse(state)
            choose.return_value = ("saved", output, launcher.DEFAULTS)
            launcher.launch(state)
            self.assertEqual(install.call_count, 2)

    def test_route_launch_publishes_first_verified_section_and_timing(self):
        import studio_viewer

        source = self.root / "x4.insv"
        source.write_bytes(b"x4")
        config = launcher.settings({**launcher.DEFAULTS, "preset": "route"})
        state = {}
        modules = {
            "IPython.display": types.SimpleNamespace(clear_output=lambda **kw: None),
            "google.colab": types.SimpleNamespace(drive=None),
        }

        def worker(command, logfile, *, extra_env):
            folder = Path(command[command.index("--drive") + 1])
            self.assertEqual(command[-4:], ["--fps", "2", "--size", "960"])
            self.assertIn("SPLAT_INPUT_SECONDS", extra_env)
            (folder / "index.html").touch()
            section = folder / "sections/000"
            section.mkdir(parents=True)
            for name in (*launcher.SCENE_FILES, "verified.json"):
                (section / name).write_text("{}")

        with (
            patch.dict(sys.modules, modules),
            patch.object(launcher, "DRIVE", self.root),
            patch.object(launcher, "SCRATCH", self.root / "scratch"),
            patch.object(launcher, "gpu_name", return_value="GPU"),
            patch.object(launcher, "choose", return_value=("drive", source, config)),
            patch.object(launcher, "install", return_value="python"),
            patch.object(launcher, "run_logged", side_effect=worker),
            patch.object(studio_viewer, "show") as show,
        ):
            launcher.launch(state)
            folder = show.call_args.args[0]
            self.assertEqual(show.call_args.kwargs["sections"], {"000": "viewer.html"})
            clock = json.loads((folder / "launcher.json").read_text())
            self.assertEqual(clock["options"], config)
            self.assertIn("setup_seconds", clock)
            self.assertFalse(state)

    def test_keep_one_snapshot_and_change_preset_without_copying_from_drive(self):
        source = self.root / "x4.insv"
        source.write_bytes(b"unchanged runtime bytes")
        scratch = self.root / "scratch"
        state = {}
        modules = {
            "studio_viewer": types.SimpleNamespace(stop=lambda: None),
            "IPython.display": types.SimpleNamespace(clear_output=lambda **kw: None),
            "google.colab": types.SimpleNamespace(drive=None),
        }
        results = []

        def simulate(args, log, *, extra_env):
            local = Path(args[args.index("--source") + 1])
            folder = Path(args[args.index("--drive") + 1])
            self.assertEqual(local.read_bytes(), b"unchanged runtime bytes")
            with patch.dict(os.environ, extra_env):
                self.assertEqual(
                    worker.video_hash(local),
                    hashlib.sha256(local.read_bytes()).hexdigest(),
                )
            self.assertNotIn("--keepVideo", args)
            for name in launcher.SCENE_FILES:
                (folder / name).write_text("{}")
            results.append(folder)

        keep = dict(launcher.DEFAULTS, keepVideo=True)
        with (
            patch.dict(sys.modules, modules),
            patch.object(launcher, "DRIVE", self.root),
            patch.object(launcher, "SCRATCH", scratch),
            patch.object(launcher, "PARALLEL_COPY_BYTES", 1),
            patch.object(launcher, "gpu_name", return_value="A100"),
            patch.object(
                launcher, "choose", return_value=("drive", source, keep)
            ) as choose,
            patch.object(launcher, "install", return_value="python"),
            patch.object(launcher, "stage_video", wraps=launcher.stage_video) as stage,
            patch.object(launcher, "run_logged", side_effect=simulate),
            patch.object(launcher, "view"),
        ):
            launcher.launch(state)
            cached = launcher.recent_video(state)
            self.assertTrue(cached.is_file())
            self.assertEqual(list(state), ["recent"])
            source.write_bytes(b"new Drive contents")
            choose.return_value = ("cached", cached, dict(keep, preset="balanced"))
            launcher.launch(state)
            self.assertEqual(cached, launcher.recent_video(state))
            timing = json.loads((results[-1] / "launcher.json").read_text())
            self.assertEqual(timing["input_seconds"], 0)
            self.assertTrue(timing["reused_runtime_input"])
            self.assertFalse(timing["concurrent_setup"])
            self.assertNotEqual(results[0], results[1])
            choose.return_value = ("cached", cached, launcher.DEFAULTS)
            launcher.launch(state)
            stage.assert_called_once()
            self.assertFalse(cached.exists())
            self.assertFalse(state)
            self.assertEqual(source.read_bytes(), b"new Drive contents")

    def test_discard_only_the_unchanged_studio_snapshot(self):
        with patch.object(launcher, "SCRATCH", self.root):
            video = self.root / "source" / "sample.mp4"
            video.parent.mkdir()
            video.write_bytes(b"clip")
            state = {}
            launcher.finish_video(state, video, self.root, True)
            kept = launcher.recent_video(state)
            extra = kept.parent / "unrelated"
            extra.write_bytes(b"keep")
            launcher.forget_video(state)
            self.assertFalse(kept.exists())
            self.assertTrue(extra.exists())
            video.write_bytes(b"another")
            launcher.finish_video(state, video, self.root, True)
            changed = launcher.recent_video(state)
            changed.write_bytes(b"replaced file")
            launcher.forget_video(state)
            self.assertTrue(changed.exists())
            self.assertFalse(state)

    def test_parallel_staging_hash_and_setup_are_bound_to_unchanged_source(self):
        source = self.root / "route.insv"
        source.write_bytes(b"test camera payload")
        incoming = self.root / "input"
        incoming.mkdir()
        state = {}
        copying = threading.Event()
        started = threading.Event()
        original = launcher.stage_video

        def stage(*args):
            copying.set()
            self.assertTrue(started.wait(5))
            return original(*args)

        def setup(_):
            started.set()
            self.assertTrue(copying.wait(5))
            return "python"

        with (
            patch.object(launcher, "PARALLEL_COPY_BYTES", 1),
            patch.object(launcher, "install", side_effect=setup),
            patch.object(launcher, "stage_video", side_effect=stage),
        ):
            local, _, ready = launcher.prepare_input(source, incoming, self.root, state)
        self.assertEqual(ready.result()[0], "python")
        with (
            patch.dict(
                os.environ, SPLAT_STAGED_INPUT=json.dumps(state["staged_input"])
            ),
            patch.object(worker, "digest", side_effect=AssertionError("read twice")),
        ):
            self.assertEqual(
                worker.video_hash(local),
                hashlib.sha256(source.read_bytes()).hexdigest(),
            )
            replaced = self.root / "replacement"
            replaced.write_bytes(b"x" * source.stat().st_size)
            replaced.replace(local)
            with self.assertRaisesRegex(ValueError, "changed"):
                worker.video_hash(local)

    def test_bad_setup_allows_retry_after_finishing_copy(self):
        source = self.root / "camera.insv"
        source.write_bytes(b"x")
        incoming = self.root / "input"
        incoming.mkdir()
        state = {}
        with (
            patch.object(launcher, "PARALLEL_COPY_BYTES", 1),
            patch.object(launcher, "install", side_effect=RuntimeError("preflight")),
        ):
            local, _, setup = launcher.prepare_input(source, incoming, self.root, state)
        with self.assertRaisesRegex(RuntimeError, "preflight"):
            setup.result()
        self.assertEqual(local.read_bytes(), b"x")
        self.assertIn("staged_input", state)

    def test_notebook_unpacks_and_worker_accepts_cli(self):
        template = self.root / "template.html"
        template.write_text("__COLAB_SCENE_JSON__")
        payload = build_studio.package(template)
        self.assertEqual(payload, build_studio.package(template))
        doc = build_studio.notebook(payload, "L4")
        self.assertEqual(
            doc["metadata"]["colab"], {"gpuType": "L4", "private_outputs": True}
        )
        src = "".join(doc["cells"][-1]["source"])
        self.assertEqual(
            base64.b64decode(src.split('b"""')[1].split('"""')[0]), payload
        )
        with zipfile.ZipFile(io.BytesIO(payload)) as z:
            self.assertIsNone(z.testzip())
            self.assertIn("scripts/colab/viewer-template.html", z.namelist())
            self.assertIn("scripts/colab/studio_picker.js", z.namelist())
            self.assertIn("scripts/x4/pair_sampling.py", z.namelist())
            self.assertIn("scripts/source_clock.py", z.namelist())
            self.assertIn("scripts/x4/flight_horizon.py", z.namelist())
            for name in (
                "run_linux.sh",
                "gpu_train_bench.py",
                "route_camera.py",
                "route_collect.py",
                "large_depth.py",
                "large_geometry.py",
                "route_prepare.py",
                "route_train.py",
                "route_finish.py",
                "route_index.py",
                "route_index.html",
            ):
                self.assertIn(f"scripts/colab/{name}", z.namelist())
            for name in z.namelist():
                # large_job exposes the standalone I/O helpers. Its legacy
                # multi-map CLI is not part of this worker.
                if (
                    not name.startswith("scripts/colab/")
                    or not name.endswith(".py")
                    or name == "scripts/colab/large_job.py"
                ):
                    continue
                for statement in ast.walk(ast.parse(z.read(name))):
                    modules = []
                    if isinstance(statement, ast.ImportFrom) and statement.module:
                        modules = [statement.module]
                    elif isinstance(statement, ast.Import):
                        modules = [a.name for a in statement.names]
                    for module in modules:
                        for parent in (COLAB, COLAB.parent):
                            target = parent / (module.replace(".", "/") + ".py")
                            if target.is_file():
                                self.assertIn(
                                    target.relative_to(COLAB.parents[1]).as_posix(),
                                    z.namelist(),
                                    name,
                                )
            self.assertFalse(
                any(not name.startswith("scripts/") for name in z.namelist())
            )
            z.extractall(self.root)
        linux = subprocess.run(
            ["bash", self.root / "scripts/colab/run_linux.sh", "--help"],
            text=True,
            capture_output=True,
            check=True,
        )
        self.assertIn("--output", linux.stdout)
        self.assertIn("route", linux.stdout)
        result = subprocess.run(
            [sys.executable, self.root / "scripts/colab/studio_worker.py", "--help"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("--duration", result.stdout)
        self.assertEqual(json.loads(json.dumps(doc))["cells"][1]["outputs"], [])


if __name__ == "__main__":
    unittest.main()
