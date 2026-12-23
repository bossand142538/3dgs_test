"""Embed the CUDA-trained splats and registered cameras in Splat Studio's offline viewer."""

import argparse
import base64
import json
import math
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pycolmap
from PIL import Image
from plyfile import PlyData, PlyElement

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from export_scene import camera_shot, export_spz, framing, video_metadata
from processing_summary import colab_processing, read_record

# Keep a large PLY fallback below browsers' single-string limit after base64.
INLINE_LIMIT = 96 * 1024 * 1024
MODEL_BLOCK = 3 * 1024 * 1024


def viewer_model(ply, vertices):
    """Compress a display copy, retaining the original PLY and all camera units."""
    packed = ply.with_suffix(".spz")
    try:
        # SPZ v3 uses 24-bit signed coordinates with 12 fractional bits.
        peak = max(float(np.max(np.abs(vertices[axis]))) for axis in ("x", "y", "z"))
        if not np.isfinite(peak) or peak >= 2047.99 * 16:
            raise ValueError("Scene exceeds SPZ coordinate range")
        scale = 1
        while peak / scale >= 2047.99:
            scale *= 2
        with TemporaryDirectory(dir=ply.parent) as staging:
            candidate = Path(staging) / packed.name
            source = ply
            if scale > 1:
                # Use an exact binary scaling of positions, with the matching
                # change to log standard deviations. The mesh restores the scale.
                source = Path(staging) / ply.name
                display = vertices.copy()
                for axis in ("x", "y", "z"):
                    display[axis] /= scale
                for axis in ("scale_0", "scale_1", "scale_2"):
                    display[axis] -= math.log(scale)
                PlyData([PlyElement.describe(display, "vertex")], byte_order="<").write(source)
                del display
            export_spz(source, candidate, len(vertices))
            candidate.replace(packed)
    except (ImportError, AttributeError, RuntimeError, OSError, ValueError) as error:
        packed.unlink(missing_ok=True)
        print(f"SPZ export unavailable ({error}); embedding {ply.name}.", flush=True)
        return ply, 1
    print(
        f"Packed {ply.stat().st_size:,} PLY bytes into {packed.stat().st_size:,} SPZ bytes.",
        flush=True,
    )
    return packed, scale


def camera_gallery(work, out, prep, result):
    model = pycolmap.Reconstruction(work / "colmap/sparse")
    rig = prep.get("input_kind", "x4") == "x4"
    prefix = "a_mid/" if rig else "main/"
    views = sorted(
        (im for im in model.images.values() if im.has_pose and im.name.startswith(prefix)),
        key=lambda im: im.name,
    )
    if not views:
        raise ValueError(f"No registered {prefix} cameras for the gallery")
    focus, radius, up, walk = framing(views, rig)
    held = set(result.get("holdout_capture_indices", []))
    preview = result.get("preview") or {}
    aimed = preview.get("gallery") if rig else None
    if aimed:
        views = [im for im in views if im.name in aimed]
        if not views or len(views) != len(aimed) or len(views) > 8:
            raise ValueError("Gallery differs from the calibrated playback cameras")
        if "up" in preview.get("guidance", {}):
            up = np.asarray(preview["guidance"]["up"])
    shots, assets = [], {}
    with TemporaryDirectory() as thumbs:
        for index in np.linspace(0, len(views) - 1, min(8, len(views))).round().astype(int):
            im = views[index]
            aim = (
                im.projection_center() + radius * im.cam_from_world().rotation.matrix()[2]
                if walk
                else focus
            )
            # New Studio jobs include only rendered thumbnails. Older X4 workers
            # supplied source images to camera_shot, so keep their legacy path.
            thumbnail = None
            if "input_kind" in prep:
                rendered = out / "viewer-thumbs" / Path(im.name).with_suffix(".webp")
                with Image.open(rendered) as image:
                    thumbnail = image.copy()
            shot = camera_shot(
                im,
                model.cameras[im.camera_id],
                work / "colmap",
                Path(thumbs),
                aim,
                radius,
                prep["sample_fps"],
                True,
                thumbnail=thumbnail,
            )
            if rig:
                shot["fov"] = 76
            if aimed:
                ray = np.asarray(aimed[im.name]["look"])
                shot["target"] = (im.projection_center() + radius * ray).tolist()
                shot["up"] = aimed[im.name]["up"]
            capture = int(Path(im.name).stem.split("_")[-1])
            # X4 picks the sharpest frame per time bin. Use that actual source
            # timestamp when available, including the selected clip offset.
            shot["time"] = prep.get("registered_timestamps", {}).get(
                str(capture), shot["time"] + prep.get("start_seconds", 0)
            )
            if capture in held:
                shot["withheld"] = True
            path = Path(thumbs) / shot["image"]
            assets[shot["image"]] = (
                "data:image/webp;base64," + base64.b64encode(path.read_bytes()).decode()
            )
            shots.append(shot)
    return {
        "homeView": shots[0]["name"],
        "shots": shots,
        "walk": walk,
        "focus": focus.tolist(),
        "radius": radius,
        "up": up.tolist(),
    }, assets


def write_viewers(out, scene, assets, model_file, *, stream):
    template = Path(os.getenv("SPLAT_VIEWER_TEMPLATE", Path(__file__).with_name("viewer-template.html"))).read_bytes()
    before, after = template.split(b"__COLAB_SCENE_JSON__")
    metadata = json.dumps({"scene": scene, "assets": assets}, allow_nan=False).replace(
        "<", "\\u003c"
    )
    prefix = before + metadata[:-1].encode()
    target = out / "viewer.html"
    temporary = target.with_suffix(".part")
    size = model_file.stat().st_size
    with temporary.open("wb") as html, model_file.open("rb") as model_stream:
        if stream and size > INLINE_LIMIT:
            html.write(prefix + b',"modelBytes":' + str(size).encode() + b"}")
            while block := model_stream.read(MODEL_BLOCK):
                html.write(b'</script><script type="application/octet-stream" class="splat-chunk">')
                html.write(base64.b64encode(block))
        else:
            html.write(prefix + b',"model":"')
            while block := model_stream.read(MODEL_BLOCK):
                html.write(base64.b64encode(block))
            html.write(b'"}')
        html.write(after)
    temporary.replace(target)
    if stream:
        # Keep the model out of the initial Colab iframe response. Large scenes
        # otherwise exceed the notebook proxy's per-response limits.
        stream_file = out / "viewer-stream.html"
        partial = stream_file.with_suffix(".part")
        info = json.dumps({"bytes": size}).encode()
        partial.write_bytes(prefix + b',"stream":' + info + b"}" + after)
        partial.replace(stream_file)


def publish(source, work, out, size, steps):
    prep = json.loads((work / "preparation.json").read_text())
    result = json.loads((out / "quality.json").read_text())
    model_file = out / "scene.ply"
    vertices = PlyData.read(model_file)["vertex"].data
    fields = set(vertices.dtype.names)
    if not len(vertices) or not {"x", "y", "z", "f_dc_0", "scale_2", "rot_3", "opacity"}.issubset(
        fields
    ):
        raise ValueError("Missing 3DGS fields in scene.ply")
    gallery, assets = camera_gallery(work, out, prep, result)
    count = len(vertices)
    model_file, world_scale = viewer_model(model_file, vertices)
    variant = {
        "id": "cuda",
        "width": result.get("width", size),
        "height": result.get("height", size),
        "model": model_file.name,
        "splats": count,
        "steps": steps,
        "engine": "gsplat / NVIDIA CUDA",
    }
    if model_file.suffix == ".spz":
        variant["rotation"] = [1, 0, 0, 0]
        if world_scale != 1:
            variant["spzWorldScale"] = world_scale
    # Long routes already have verified source metadata. Probing the original
    # remote 20–50 GB video again for every section can stall all Drive writes.
    if prep.get("input_kind") == "x4" and prep.get("source_lens_width") and prep.get("source_seconds"):
        video = {"width": prep["source_lens_width"], "height": prep["source_lens_width"],
                 "duration": prep["source_seconds"]}
    else:
        video = video_metadata(source)
    scene = dict(
        title=source.stem,
        processing=colab_processing(prep, result, read_record(work / "timing.json")),
        models=[variant],
        defaultModel="cuda",
        **gallery,
        video=dict(name=source.name, **video),
        stats={
            "frames": prep["registered_captures"],
            "sampledFrames": prep["sampled_captures"],
            "points": prep["sparse_points"],
            "reprojectionError": prep["reprojection_error_px"],
        },
    )
    if "input_kind" in prep:
        scene["automatic"] = {"camera": prep["input_kind"], "renderedViewsOnly": True}
    if "metrics" in result and "final_psnr" in result["metrics"]:
        variant.update(
            evalPsnr=result["metrics"]["final_psnr"], evalSize=result.get("eval_size", size)
        )
        scene["evalFrames"] = len(result.get("evaluations", []))
    write_viewers(out, scene, assets, model_file, stream="input_kind" in prep)
    print(
        f"Offline viewer: {out / 'viewer.html'} ({count:,} splats, {len(scene['shots'])} cameras)",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "work", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--size", type=int, required=True)
    p.add_argument("--steps", type=int, required=True)
    publish(**vars(p.parse_args()))
