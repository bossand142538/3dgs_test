"""Verify the offline, lightweight export without a GPU or any user media."""

import json
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts/colab"), str(ROOT / "scripts")]

from large_job import digest, put_json
from processing_summary import colab_processing
from route_collect import (
    FILES,
    collect,
    inspect_section,
    payload_digest,
    refresh,
    viewer_template,
)
from route_finish import summarize
from route_refresh import file_meta, update, update_detail


class RouteCollectTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "input"
        self.output = self.root.parent / "result"
        self.folder = self.root / "sections" / "000"
        self.folder.mkdir(parents=True)
        self.source = {
            "source": "example.insv",
            "source_sha256": "source",
            "fps": 1,
            "duration_seconds": 1,
            "windows": [[0, 1, 1, 1, 1]],
            "count": 1,
            "cached": False,
        }
        put_json(self.root / "source.json", self.source)
        prep = {
            "source_sha256": "source",
            "core_range": [1, 1],
            "core_indices": [1],
            "preview_range": [0, 1],
            "sampled_captures": 1,
            "registered_captures": 1,
            "input_kind": "x4",
        }
        split = {
            "scene_sha256": "scene",
            "size": 704,
            "steps": 16000,
            "train_views": 2,
            "scored_views": 1,
            "total_withheld_views": 1,
            "total_registered_views": 3,
            "holdout_capture_indices": [99],
        }
        quality = dict(
            split,
            evaluations=[{"name": "held-out"}],
            preview={"frames": 24},
            gaussian_count=23,
            metrics={"final_psnr": 23.4, "final_ssim": 0.67},
        )
        timing = {"stage_seconds": {"train": 15, "reframe": 2}, "elapsed_seconds": 17}
        put_json(self.folder / "preparation.json", prep)
        put_json(self.folder / "timing.json", timing)
        put_json(self.folder / "quality.json", quality)
        put_json(
            self.folder / "split.json",
            dict(split, scored=["held-out"], withheld=["held-out"]),
        )
        self.video = self.folder / "preview.mp4"
        self.video.write_bytes(b"test clip")
        self.template = self.root.parent / "template.html"
        self.template.write_text(
            '<script type="application/json" id="embedded-scene">__COLAB_SCENE_JSON__</script>\n'
            '<script type="text/plain">shell</script>'
        )
        self.viewer = self.folder / "viewer.html"
        chunks = (
            '{"scene":{"title":"ทดสอบ"},"assets":{"photo":"unchanged"},"modelBytes":6}'
            '</script><script type="application/octet-stream" class="splat-chunk">YWJj'
            '</script><script type="application/octet-stream" class="splat-chunk">ZGVm'
        )
        self.viewer.write_text(
            self.template.read_text().replace("__COLAB_SCENE_JSON__", chunks)
        )
        self.row = dict(
            prep,
            id="000",
            index=0,
            size=704,
            steps=16000,
            scene_sha256="scene",
            gaussians=23,
            metrics=quality["metrics"],
            ready={"started": 0, "finished": 5},
            trained={"started": 5, "finished": 20},
            published=20,
            reframe={"started": 21, "finished": 23},
            processing=colab_processing(prep, quality, timing),
        )
        self.sign()

    def sign(self):
        self.row["files"] = {
            f: {
                "sha256": digest(self.folder / f),
                "size": (self.folder / f).stat().st_size,
            }
            for f in FILES
        }
        put_json(self.folder / "verified.json", self.row)

    def refresh_fixture(self):
        block = self.root.parent / "work" / "000"
        out = block / "result"
        out.mkdir(parents=True)
        stream = self.folder / "viewer-stream.html"
        shutil.copyfile(self.viewer, stream)
        self.row["files"][stream.name] = file_meta(stream)
        put_json(self.folder / "verified.json", self.row)
        for name in ["preparation.json", "timing.json", "verified.json"]:
            shutil.copyfile(self.folder / name, block / name)
        for name in ["quality.json", "viewer.html", "viewer-stream.html"]:
            shutil.copyfile(self.folder / name, out / name)
        self.template.write_text(self.template.read_text().replace("shell", "updated"))
        return block

    def test_page_refresh_keeps_immutable_assets_and_is_idempotent(self):
        block = self.refresh_fixture()
        before = payload_digest(self.viewer)
        self.assertEqual(update(block, self.folder, self.template), 4)
        self.assertNotIn("updated", self.viewer.read_text())
        self.assertEqual(update(block, self.folder, self.template, publish=True), 4)
        self.assertEqual(update(block, self.folder, self.template, publish=True), 0)
        self.assertEqual(payload_digest(self.viewer), before)
        self.assertIn("updated", self.viewer.read_text())
        self.assertEqual(
            (self.folder / "verified.json").read_bytes(),
            (block / "verified.json").read_bytes(),
        )
        inspect_section(self.folder)

    def test_alternate_upgrade_preserves_primary_and_spz(self):
        block = self.refresh_fixture()
        self.row["files"]["scene.ply"] = {"sha256": "verified"}
        put_json(self.folder / "verified.json", self.row)
        put_json(block / "verified.json", self.row)
        detail = self.folder / "detail"
        detail.mkdir()
        (detail / "scene.spz").write_bytes(b"spz data")
        for name in ["viewer.html", "viewer-stream.html"]:
            shutil.copyfile(self.viewer, detail / name)
        manifest = {
            "id": "000",
            "source_sha256": "source",
            "current_sha256": "verified",
            "processing": {**self.row["processing"], "archive": True},
            "files": {f.name: file_meta(f) for f in detail.iterdir()},
        }
        put_json(detail / "verified.json", manifest)
        primary = digest(self.viewer)
        self.assertEqual(update_detail(block, self.folder, self.template), 4)
        self.assertEqual(
            update_detail(block, self.folder, self.template, publish=True), 4
        )
        self.assertEqual(
            update_detail(block, self.folder, self.template, publish=True), 0
        )
        self.assertIn("updated", (detail / "viewer.html").read_text())
        self.assertEqual((detail / "scene.spz").read_bytes(), b"spz data")
        self.assertEqual(primary, digest(self.viewer))

    def test_refresh_aborts_before_propagating_corrupt_viewer(self):
        block = self.refresh_fixture()
        src = block / "result" / "viewer.html"
        before = self.viewer.read_bytes()
        # A changed asset could look valid after reskinning an unchecked page.
        src.write_bytes(before.replace(b"YWJj", b"ZGVm"))
        with self.assertRaisesRegex(ValueError, "Unverified"):
            update(block, self.folder, self.template, publish=True)
        self.assertEqual(before, self.viewer.read_bytes())
        src.write_bytes(before)
        put_json(self.folder / "verified.json", {**self.row, "id": "001"})
        with self.assertRaisesRegex(ValueError, "Different publication"):
            update(block, self.folder, self.template, publish=True)
        self.assertEqual(before, self.viewer.read_bytes())

    def test_refresh_resumes_after_each_interrupted_copy(self):
        from large_job import copy_checked

        block = self.refresh_fixture()
        for i in range(4):

            def failing(src, dest):
                copy_checked(src, dest)
                raise OSError("interruption")

            with (
                patch("route_refresh.copy_checked", side_effect=failing),
                self.assertRaises(OSError),
            ):
                update(block, self.folder, self.template, publish=True)
            self.assertEqual(update(block, self.folder, self.template), 3 - i)
        update(block, self.folder, self.template, publish=True)
        self.assertEqual(
            (block / "verified.json").read_bytes(),
            (self.folder / "verified.json").read_bytes(),
        )
        inspect_section(self.folder)

    def test_hash_includes_all_chunks_and_excludes_the_controls(self):
        out = self.output / "new.html"
        expected = payload_digest(self.viewer)
        self.assertEqual(
            refresh(self.viewer, out, {"fresh": True}, self.template)["assets_sha256"],
            expected,
        )
        self.assertIn('"fresh":true', out.read_text())
        self.assertNotIn('"fresh"', self.viewer.read_text())
        out.write_text(out.read_text().replace("ZGVm", "Y2Jh"))
        self.assertNotEqual(payload_digest(out), expected)

    def test_template_priority_and_python_only_checkout(self):
        here = self.output / "scripts/colab"
        here.mkdir(parents=True)
        self.assertIsNone(viewer_template(None, self.output, here))
        bundled = here / "viewer-template.html"
        bundled.write_text("built for Linux")
        self.assertEqual(viewer_template(None, self.output, here), bundled)
        self.assertEqual(
            viewer_template(self.template, self.output, here), self.template
        )
        bundled.unlink()
        web = self.output / "web"
        (web / "node_modules").mkdir(parents=True)
        (web / "offline.js").touch()
        with (
            patch("route_collect.shutil.which", return_value="/node"),
            patch("build_bundle.build_viewer_template") as build,
        ):
            current = viewer_template(None, self.output, here)
            build.assert_called_once_with(current)

    def test_partial_is_labeled_and_never_writes_inside_source(self):
        with self.assertRaisesRegex(ValueError, "complete route"):
            collect(self.root, self.output)
        with self.assertRaisesRegex(ValueError, "outside"):
            collect(self.root, self.root / "temp", partial=True)
        result = collect(self.root, self.output, partial=True, template=self.template)
        self.assertTrue(result["partial"])
        self.assertEqual(result["summary"]["active_seconds"], 22)
        self.assertTrue((self.output / "index.html").exists())
        self.assertFalse((self.output / "preview.mp4").exists())
        offline = self.output / "sections/000/viewer.html"
        self.assertIn('"navigation":{"index":0', offline.read_text())
        self.assertNotIn('"navigation"', self.viewer.read_text())

    def test_rejects_replaced_assets_and_mismatched_holdout(self):
        self.video.write_bytes(b"bad video")
        with self.assertRaisesRegex(ValueError, "publication check"):
            inspect_section(self.folder)
        split = json.loads((self.folder / "split.json").read_text())
        put_json(self.folder / "split.json", dict(split, withheld=["wrong"]))
        self.sign()
        with self.assertRaisesRegex(ValueError, "evaluation"):
            inspect_section(self.folder)

    def test_disagrees_with_final_rollup_even_if_local_checks_pass(self):
        report = {
            "source": self.source,
            "sections": [self.row],
            "summary": summarize(self.source, [self.row]),
        }
        report["summary"]["train_views"] += 1
        put_json(self.root / "report.json", report)
        with self.assertRaisesRegex(ValueError, "train_views"):
            collect(self.root, self.output)

    @unittest.skipUnless(
        shutil.which("ffmpeg") and shutil.which("ffprobe"), "needs FFmpeg"
    )
    def test_complete_route_with_local_lossless_remux(self):
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-y",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=black:size=32x48:duration=1:rate=24",
                "-c:v",
                "libx264",
                str(self.video),
            ],
            check=True,
        )
        self.sign()
        summary = summarize(self.source, [self.row])
        summary["movie"] = {
            "width": 32,
            "height": 48,
            "codec_name": "h264",
            "nb_read_packets": "24",
        }
        summary["stage_seconds"]["assemble_video"] = 0.5
        put_json(
            self.root / "report.json",
            {"source": self.source, "sections": [self.row], "summary": summary},
        )
        result = collect(self.root, self.output, template=self.template)
        self.assertFalse(result["partial"])
        manifest = json.loads((self.output / "library.json").read_text())
        self.assertEqual(
            manifest["movie"]["sha256"], digest(self.output / "preview.mp4")
        )
        self.assertEqual(
            manifest["sections"]["000"]["assets_sha256"], payload_digest(self.viewer)
        )


if __name__ == "__main__":
    unittest.main()
