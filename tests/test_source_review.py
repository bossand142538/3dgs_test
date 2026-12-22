import base64
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from display_sampling import selection_views
from source_review import embedded, review_views, write_page
from x4.stereo_seeds import capture


class PhotoReviewTest(unittest.TestCase):
    def test_only_uses_independent_reporting_exposures(self):
        held = [7, 20, 33, 46, 59, 72, 85, 98]
        names = [
            f"{lens}_{side}/frame_{t:05d}.jpg"
            for lens in "ab"
            for side in ("left", "mid", "right", "up", "down")
            for t in held
        ]
        split = dict(
            size=1792,
            withheld=names,
            fully_masked_views=[names[0]],
            holdout_capture_indices=held[::-1],
        )
        chosen = review_views(split)
        self.assertEqual({capture(n) for n in chosen}, set(held[::2]))
        self.assertNotIn(names[0], chosen)
        self.assertFalse(set(chosen) & set(selection_views(split)))
        self.assertLessEqual(len(chosen) * 1792**2, 32_000_000)
        self.assertEqual(len(chosen), len(set(chosen)))
        self.assertEqual(review_views(dict(split, fully_masked_views=names)), [])

    def test_lossless_valid_pixels_and_no_hidden_rgb(self):
        rng = np.random.default_rng(8)
        pixels = rng.integers(0, 256, (47, 128, 4), dtype="u1")
        pixels[:23, :, 3] = 255
        untouched = pixels.copy()
        for source in (pixels, pixels[:, :, :3]):
            encoded = embedded(source).split(",")[1]
            image = np.asarray(Image.open(io.BytesIO(base64.b64decode(encoded))))
            if source.shape[2] == 3:
                np.testing.assert_array_equal(image, source)
                continue
            visible = source[..., 3] == 255
            self.assertFalse(image[~visible].any())
            np.testing.assert_array_equal(image[visible], source[visible])
        np.testing.assert_array_equal(pixels, untouched)

    def test_single_file_safe_names_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            dst = Path(d) / "source-review.html"
            pairs = [dict(group="</script>"), dict(group="มุมสอง")]
            write_page(dst, iter(pairs))
            text = dst.read_text().split("const panels=")[1].split(";")[0]
            self.assertNotIn("<", text)
            self.assertEqual(json.loads(text), pairs)
            with self.assertRaises(FileExistsError):
                write_page(dst, pairs)
