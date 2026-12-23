"""Local checks for both Studio viewer variants without a notebook or GPU."""

import base64
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import urlopen

import numpy as np
from PIL import Image
from plyfile import PlyData, PlyElement

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/colab"))

import publish
import studio_viewer


class ColabViewerTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / "out"
        self.out.mkdir()
        self.addCleanup(studio_viewer.stop)
        (self.root / "viewer-template.html").write_text("<script>__COLAB_SCENE_JSON__</script>")

    def fixture(self, rig):
        prefix = "a_mid" if rig else "main"
        sparse = self.root / "colmap/sparse"
        sparse.mkdir(parents=True)
        (sparse / "cameras.txt").write_text("1 PINHOLE 640 360 400 400 320 180\n")
        (sparse / "points3D.txt").write_text("")
        (sparse / "images.txt").write_text(
            "".join(f"{i} 1 0 0 0 {i} 0 0 1 {prefix}/frame_{i:05d}.jpg\n\n" for i in range(1, 4))
        )
        thumbs = self.out / "viewer-thumbs" / prefix
        thumbs.mkdir(parents=True)
        for i in range(1, 4):
            Image.new("RGB", (8, 8), "red").save(thumbs / f"frame_{i:05d}.webp")
        prep = {
            "input_kind": "x4" if rig else "perspective",
            "sample_fps": 2,
            "start_seconds": 8,
            "registered_captures": 3,
            "sampled_captures": 4,
            "sparse_points": 100,
            "reprojection_error_px": 0.7,
        }
        (self.root / "preparation.json").write_text(json.dumps(prep))
        report = {"width": 640, "height": 360, "holdout_capture_indices": [2]}
        (self.out / "quality.json").write_text(json.dumps(report))
        fields = ("x", "y", "z", "f_dc_0", "scale_2", "rot_3", "opacity")
        data = np.zeros(3, dtype=[(key, "<f4") for key in fields])
        PlyData([PlyElement.describe(data, "vertex")]).write(self.out / "scene.ply")
        return prep

    def read_payload(self, filename):
        html = (self.out / filename).read_text()
        self.assertEqual(html.count("</script>"), 1)
        return json.loads(html.removeprefix("<script>").removesuffix("</script>"))

    def test_scaled_spz_roundtrip_keeps_camera_units_and_original_ply(self):
        try:
            import spz
        except ImportError:
            self.skipTest("Optional SPZ codec unavailable")
        fields = ["x", "y", "z", "nx", "ny", "nz"]
        fields += [f"f_dc_{i}" for i in range(3)]
        fields += [f"f_rest_{i}" for i in range(45)]
        fields += ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
        points = np.zeros(4, dtype=[(key, "<f4") for key in fields])
        points["x"] = [2200.1, -3010.1, 55, 0]
        points["y"] = [-2.5, 0.1, 22, 0]
        points["rot_0"] = 1
        original = self.out / "scene.ply"
        PlyData([PlyElement.describe(points, "vertex")], byte_order="<").write(original)
        before = original.read_bytes()
        file, scale = publish.viewer_model(original, points)
        self.assertEqual((file.suffix, scale), (".spz", 2))
        unpack = spz.UnpackOptions()
        unpack.to_coord = spz.RDF
        decoded = spz.load_spz(str(file), unpack)
        self.assertEqual(len(points), decoded.num_points)
        xyz = np.stack([points[k] for k in ("x", "y", "z")], -1)
        np.testing.assert_allclose(
            np.asarray(decoded.positions).reshape(-1, 3) * scale, xyz, rtol=0, atol=0.00025
        )
        np.testing.assert_allclose(np.asarray(decoded.scales) + np.log(scale), 0, atol=0.032)
        self.assertEqual(original.read_bytes(), before)

    def test_level_gallery_uses_original_centers_instead_of_original_tilt(self):
        prep = self.fixture(True)
        rotation = {"look": [1, 0, 0], "up": [0, -1, 0]}
        result = {"preview": {
            "guidance": {"up": [0, -1, 0]},
            "gallery": {"a_mid/frame_00002.jpg": rotation},
        }}
        scene, assets = publish.camera_gallery(self.root, self.out, prep, result)
        self.assertEqual(len(assets), 1)
        shot = scene["shots"][0]
        self.assertEqual(shot["position"], [-2, 0, 0])
        self.assertEqual(shot["up"], [0, -1, 0])
        np.testing.assert_array_equal(
            np.array(shot["target"]) - shot["position"], [scene["radius"], 0, 0]
        )

    def test_perspective_camera_times_offline_bytes_and_private_stream_agree(self):
        self.fixture(False)
        clock = {"stage_seconds": {"train": 3.1, "render": 2.8}, "elapsed_seconds": 6.03}
        (self.root / "timing.json").write_text(json.dumps(clock))
        with (
            patch.object(publish, "__file__", str(self.root / "publish.py")),
            patch.object(publish, "video_metadata", return_value={}),
            patch.object(publish, "export_spz", side_effect=ImportError),
        ):
            publish.publish(Path("video.mov"), self.root, self.out, 640, 900)
        full = self.read_payload("viewer.html")
        stream = self.read_payload("viewer-stream.html")
        self.assertEqual(full["scene"], stream["scene"])
        self.assertEqual(full["assets"], stream["assets"])
        self.assertNotIn("model", stream)
        self.assertNotIn("stream", full)
        payload = (self.out / "scene.ply").read_bytes()
        self.assertEqual(base64.b64decode(full["model"], validate=True), payload)
        self.assertEqual(stream["stream"]["bytes"], len(payload))
        scene = full["scene"]
        self.assertEqual(scene["processing"]["counts"]["registeredCaptures"], 3)
        self.assertEqual(scene["processing"]["counts"]["sampledCaptures"], 4)
        self.assertEqual(scene["processing"]["elapsedSeconds"], 6.03)
        self.assertEqual(scene["processing"]["stages"][-1], {"id": "render", "seconds": 2.8})
        self.assertTrue(scene["automatic"]["renderedViewsOnly"])
        self.assertEqual(scene["models"][0]["height"], 360)
        self.assertEqual([shot["time"] for shot in scene["shots"]], [8, 8.5, 9])
        self.assertTrue(scene["shots"][1]["withheld"])
        self.assertAlmostEqual(scene["shots"][0]["fov"], np.degrees(2 * np.arctan(180 / 400)))

    def test_x4_walk_and_missing_render_never_falls_back_to_raw_frames(self):
        prep = self.fixture(True)
        prep["registered_timestamps"] = {"1": 8.143}
        gallery, assets = publish.camera_gallery(self.root, self.out, prep, {})
        self.assertTrue(gallery["walk"])
        self.assertEqual(gallery["shots"][0]["time"], 8.143)
        self.assertEqual(len(assets), 3)
        self.assertEqual(gallery["shots"][0]["fov"], 76)
        (self.out / "viewer-thumbs/a_mid/frame_00001.webp").unlink()
        raw = self.root / "colmap/images/a_mid"
        raw.mkdir(parents=True)
        Image.new("RGB", (8, 8), "blue").save(raw / "frame_00001.jpg")
        with self.assertRaises(FileNotFoundError):
            publish.camera_gallery(self.root, self.out, prep, {})

    def test_large_offline_payload_preserves_chunk_boundaries_and_escapes_markup(self):
        model = self.out / "scene.spz"
        model.write_bytes(b"abc" * (1024 * 1024) + b"z")
        scene = {"title": "</script><script>sample"}
        with patch.object(publish, "__file__", str(self.root / "publish.py")):
            publish.write_viewers(self.out, scene, {}, model, stream=True)
        payload = self.read_payload("viewer.html")
        self.assertEqual(payload["scene"], scene)
        self.assertEqual(base64.b64decode(payload["model"], validate=True), model.read_bytes())

    def test_ply_fallback_can_be_decoded_without_one_large_json_string(self):
        model = self.out / "scene.ply"
        model.write_bytes(b"123456789AB")
        with (
            patch.object(publish, "__file__", str(self.root / "publish.py")),
            patch.object(publish, "INLINE_LIMIT", 9),
            patch.object(publish, "MODEL_BLOCK", 6),
        ):
            publish.write_viewers(self.out, {}, {}, model, stream=True)
        html = (self.out / "viewer.html").read_text()
        meta, *pieces = html.removesuffix("</script>").split(
            '</script><script type="application/octet-stream" class="splat-chunk">'
        )
        self.assertEqual(json.loads(meta.removeprefix("<script>"))["modelBytes"], 11)
        self.assertEqual(len(pieces), 2)
        self.assertEqual(b"".join(base64.b64decode(piece) for piece in pieces), model.read_bytes())

    def test_legacy_viewer_uses_measured_clocks_and_no_drive_code(self):
        self.fixture(False)
        payload = {"scene": {"models": [{"model": "scene.spz"}]}, "assets": {}}
        html = self.out / "viewer.html"
        html.write_text(
            '<script id="embedded-scene">'
            + json.dumps(payload)
            + "</script><script>unsafe()</script>"
        )
        (self.out / "preparation.json").write_text((self.root / "preparation.json").read_text())
        (self.out / "launcher.json").write_text(
            '{"processing_seconds":18.4,"setup_seconds":5,"input_seconds":1}'
        )
        (self.out / "status.json").write_text('{"seconds":{"prepare":8,"train":10}}')
        data = studio_viewer._trusted_view(html, b"__COLAB_SCENE_JSON__")
        record = json.loads(data)
        self.assertNotIn(b"unsafe()", data)
        self.assertEqual(record["scene"]["models"][0]["model"], "scene.ply")
        self.assertEqual(record["scene"]["processing"]["elapsedSeconds"], 18.4)
        self.assertEqual(record["scene"]["processing"]["counts"]["registeredCaptures"], 3)
        self.assertEqual(record["scene"]["processing"]["stages"][-1]["seconds"], 10)

    def test_route_serves_only_trusted_documents_and_verified_sections(self):
        base = self.out / "sections"
        (base / "002").mkdir(parents=True)
        (base / "003").symlink_to(self.root, target_is_directory=True)
        folder = base / "000-1"
        folder.mkdir()
        payload = {
            "scene": {"models": [{"model": "scene.ply"}], "title": "</script><img>"},
            "assets": {"thumb": "data:image/webp;base64,aGVsbG8="},
        }
        html = (
            '<script id="embedded-scene">'
            + json.dumps(payload)
            + "</script><script>unsafe()</script>"
        )
        (folder / "viewer.html").write_text(html)
        (folder / "quality.json").write_text("{}")
        (folder / "scene.ply").write_bytes(b"abcdef")
        (folder / "verified.json").write_text('{"processing":{"elapsedSeconds":7}}')
        self.assertEqual(studio_viewer.route_sections(self.out), {"000-1": "viewer.html"})
        (folder / "viewer-stream.html").write_text(html)
        (self.out / "index.html").write_text("<script>unsafe()</script>")
        report = {
            "source": {"source": "test_043.insv", "fps": 2, "duration_seconds": 6},
            "summary": {},
            "sections": [
                {
                    "id": "000-1",
                    "preview_range": [0, 6],
                    "processing": {"counts": {}},
                    "core_indices": [1],
                    "core_range": [1, 12],
                    "metrics": {},
                }
            ],
        }
        (self.out / "report.json").write_text(json.dumps(report))
        sections = studio_viewer.route_sections(self.out)
        self.assertEqual(sections, {"000-1": "viewer-stream.html"})
        with patch.object(studio_viewer, "TEMPLATE", self.root / "viewer-template.html"):
            server = studio_viewer.start(self.out, sections=sections)
        url = f"http://127.0.0.1:{server.server_port}/"

        def fetch(path):
            with urlopen(url + path, timeout=5) as response:
                return response.read().decode()

        self.assertIn("รายงานทุกช่วง", fetch(""))
        index = fetch("index.html")
        self.assertNotIn("unsafe()", index)
        self.assertIn("sections/000-1/viewer-stream.html", index)
        stream = fetch("sections/000-1/viewer-stream.html")
        self.assertNotIn("unsafe()", stream)
        self.assertNotIn("<img>", stream)
        self.assertIn('"elapsedSeconds":7', stream)
        self.assertIn('"bytes":6', stream)
        self.assertEqual(fetch("sections/000-1/scene.ply?at=2&bytes=3"), "cde")
        with urlopen(url + "sections/000-1/viewer.html", timeout=5) as response:
            self.assertEqual(response.headers.get_content_type(), "application/octet-stream")
        for private in ("report.json", "sections/000-1/quality.json", "sections/003/scene.ply"):
            with self.assertRaises(HTTPError) as e:
                fetch(private)
            self.assertEqual(e.exception.code, 404)
            e.exception.close()

    def test_private_handler_supports_chunked_reads_and_rejects_non_viewer_files(self):
        (self.out / "viewer.html").write_bytes(b"offline")
        (self.out / "viewer-stream.html").write_bytes(b"small")
        (self.out / "scene.ply").write_bytes(b"abcdef")
        (self.out / "private.log").write_bytes(b"private")
        (self.out / "scene.spz").symlink_to(self.out / "private.log")
        server = studio_viewer.start(self.out)
        self.assertEqual(server.server_address[0], "127.0.0.1")
        url = f"http://127.0.0.1:{server.server_port}/"
        with urlopen(url, timeout=5) as response:
            self.assertEqual(response.read(), b"small")
        with urlopen(url + "scene.ply?at=1&bytes=3", timeout=5) as response:
            self.assertEqual(response.status, 206)
            self.assertEqual(response.read(), b"bcd")
            self.assertEqual(response.headers["Content-Range"], "bytes 1-3/6")
        for path, status in [
            ("private.log", 404),
            ("scene.spz", 404),
            ("../private.log", 404),
            ("scene.ply?at=-1&bytes=1", 416),
            ("scene.ply?at=6&bytes=1", 416),
        ]:
            with self.assertRaises(HTTPError) as failure:
                urlopen(url + path, timeout=5)
            self.assertEqual(failure.exception.code, status)
            failure.exception.close()


if __name__ == "__main__":
    unittest.main()
