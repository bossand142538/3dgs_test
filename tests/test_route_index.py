"""Route pages must be safe to open as local HTML, even with no video file."""

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/colab"))

from route_index import write_library, write_route


def sample_report():
    counts = {"trainViews": 960, "scoredViews": 80}
    metrics = {"final_psnr": 21.1256, "final_ssim": 0.83531}
    return {
        "source": {
            "source": "VID_<unsafe>_043.insv",
            "fps": 2,
            "cached": True,
            "duration_seconds": 52,
        },
        "sections": [
            {
                "id": "000-1",
                "processing": {"counts": counts, "elapsedSeconds": 78.5},
                "metrics": metrics,
                "preview_range": [0, 52],
                "core_range": [1, 104],
                "core_indices": list(range(1, 105)),
            }
        ],
        "summary": {
            "registered_captures": 104,
            "expected_captures": 104,
            "train_views": 960,
            "total_views": 1040,
            "scored_views": 80,
            "withheld_views": 80,
            "setup_seconds": 70,
            "input_seconds": 30.1,
            "run_seconds": 82.5,
            "wall_seconds": 152.5,
            "stage_seconds": {
                "load_prepared": 12.3,
                "load": 1,
                "train": 24.5,
                "render": 9.4,
            },
            "metrics": metrics,
        },
        "drive_url": "https://drive.google.com/drive/folders/example",
    }


class RouteIndexTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.folder = self.base / "043"
        self.report = sample_report()
        self.clips = [{"id": "043", "report": self.report}]

    def test_archived_model_has_independent_counts_and_measured_clocks(self):
        previous = {
            "metrics": {"final_psnr": 21.9, "final_ssim": 0.86},
            "processing": {
                "counts": {"trainViews": 941, "scoredViews": 80},
                "stages": [{"id": "train_native", "seconds": 81.125}],
                "recordedTrainingSeconds": 81.125,
                "device": "NVIDIA L4",
            },
            "size": 1920,
            "steps": 32000,
        }
        self.report["alternatives"] = {"000-1": previous}
        page = write_route(self.folder, self.report).read_text()
        for token in (
            "ฝึก 941 ภาพ",
            "คะแนนสูงกว่าทั้งสองค่า",
            "NVIDIA L4",
            "81.125 วินาที",
            "ฝึกความละเอียดเต็ม",
            "ไม่มีเวลารวม",
        ):
            self.assertIn(token, page)
        previous["metrics"]["final_ssim"] = 0.71
        self.assertNotIn(
            "คะแนนสูงกว่าทั้งสองค่า", write_route(self.folder, self.report).read_text()
        )

    def test_route_is_standalone_and_uses_actual_counts_and_clocks(self):
        page = write_route(self.folder, self.report).read_text()
        for text in (
            "104 / 104",
            "1,040",
            "960",
            "21.13",
            "0.8353",
            "ใช้ค่ากล้องเดิม",
            "โหลดและถอดรหัสภาพฝึก",
            "1 นาที 23 วิ",
            "2 นาที 33 วิ",
            "VID_&lt;unsafe&gt;_043.insv",
            'href="sections/000-1/viewer.html"',
            'href="https://drive.google.com/drive/folders/example"',
        ):
            self.assertIn(text, page)
        for text in ("<unsafe>", "<script", "<video", 'src="https:', "file:"):
            self.assertNotIn(text, page)
        index = write_library(self.base, self.clips).read_text()
        self.assertIn('href="043/index.html"', index)
        self.assertIn("ไม่รวมเวลาปรับเทียบครั้งก่อน", index)

    def test_cover_requires_rendered_metadata_and_does_not_include_the_model(self):
        viewer = self.folder / "sections/000-1/viewer.html"
        viewer.parent.mkdir(parents=True)
        self.report["video"] = "preview.mp4"
        asset = "data:image/webp;base64,aGVsbG8="
        for rendered in (False, True):
            payload = {
                "scene": {"automatic": {"renderedViewsOnly": rendered}},
                "assets": {"shot": asset},
                "model": "private-model",
            }
            viewer.write_text(
                '<script id="embedded-scene">' + json.dumps(payload) + "</script>"
            )
            page = write_route(self.folder, self.report).read_text()
            index = write_library(self.base, self.clips).read_text()
            self.assertEqual(asset in page, rendered)
            self.assertEqual(asset in index, rendered)
            self.assertIn('preload="none" src="preview.mp4"', page)
            self.assertNotIn("private-model", page + index)

    def test_rejects_path_traversal_and_omits_unsafe_links(self):
        self.report["drive_url"] = "javascript:alert(3)"
        self.report["video"] = "https://example.com/stream.mp4"
        page = write_route(self.folder, self.report).read_text()
        self.assertNotIn("javascript:", page)
        self.assertNotIn("example.com", page)
        self.report["sections"][0]["id"] = "../invalid"
        with self.assertRaises(ValueError):
            write_route(self.folder, self.report)


if __name__ == "__main__":
    unittest.main()
