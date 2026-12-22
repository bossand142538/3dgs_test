"""Show the chosen model next to real, unused colour observations.

This local report is generated after selection. Neither its pixels nor its
camera choices feed back into the reconstruction. It is never bundled with
the shareable scene.
"""

import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from display_sampling import spread_views
from source_clock import capture_times
from x4.active_region import display_variance, render_full
from x4.stereo_seeds import capture


def review_views(split):
    times = sorted(split["holdout_capture_indices"])[::2]
    size = split["size"] * split.get("height", split["size"])
    # Bound the number of lossless image pairs in the self-contained page.
    return spread_views(split, times, limit=max(1, min(10, 32_000_000 // size)))


def embedded(pixels):
    """Do not include RGB hidden under a person or invalid-pixel mask."""
    if pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[2] not in (3, 4):
        raise ValueError("Expected an RGB or masked RGBA image")
    if pixels.shape[2] == 4:
        pixels = pixels.copy()
        pixels[pixels[:, :, 3] != 255] = 0
    buf = io.BytesIO()
    Image.fromarray(pixels).save(buf, format="WEBP", lossless=True, exact=True, method=1)
    return "data:image/webp;base64," + base64.b64encode(buf.getbuffer()).decode("ascii")


def write_page(output, pairs):
    """Stream camera pairs, keeping only one pair in memory at a time."""
    start, end = Path(__file__).with_name("inspection.html").read_text().split("/*PANELS*/")
    with output.open("x", encoding="utf-8") as stream:
        stream.write(start + "[")
        for i, pair in enumerate(pairs):
            if i:
                stream.write(",")
            stream.write(json.dumps(pair, ensure_ascii=False).replace("<", "\\u003c"))
        stream.write("]" + end)


def review(work, checkpoint, split, settings, output):
    names = review_views(split)
    if not names:
        return
    import mlx.core as mx
    from refine_room import camera_batch_arrays, load_colmap_scene
    from train_360_points_multiview_3dgs_mlx import load_sh_checkpoint
    from x4.train_x4 import image_rgba, with_observations

    width, height = split["size"], split.get("height", split["size"])
    data = work / "colmap"
    scene = load_colmap_scene(data, 1, width, height, normalize_world_space=False)
    cameras = {c.image_name: c for c in scene.cameras}
    selected = with_observations(
        [cameras[n] for n in names], split.get("observations"), (width, height)
    )
    times = capture_times(json.loads((work / "sampling.json").read_text()))
    with np.load(checkpoint, allow_pickle=False) as saved:
        degree = int(saved["active_sh_degree"])
    model = load_sh_checkpoint(checkpoint, degree)
    proxy = mx.zeros((1, 1, model.means.shape[1], 2), dtype=mx.float32)

    def pages():
        for camera in selected:
            time = capture(camera.image_name)
            view, k = camera_batch_arrays([camera], [0])
            variance = display_variance(camera.K, settings)
            rendered = render_full(
                model, proxy, view, k, width, height, 16, degree, preblur=variance
            )
            pixels = np.asarray(rendered["render_colors"][0])
            if not np.isfinite(pixels).all():
                raise ValueError("Non-finite colour in the selected checkpoint")
            photo = image_rgba(camera, width, height, data / "masks")
            yield dict(
                photo=True,
                group=camera.image_name,
                time=time,
                seconds=times.get(time),
                width=width,
                height=height,
                coverage=round(float(np.mean(photo[:, :, 3] == 255)) * 100, 1),
                before=embedded(photo),
                after=embedded(np.rint(np.clip(pixels, 0, 1) * 255).astype(np.uint8)),
            )

    write_page(output, pages())
