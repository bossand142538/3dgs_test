"""Embed the CUDA-trained splats and registered cameras in Splat Studio's offline viewer."""

import argparse
import base64
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pycolmap
from plyfile import PlyData

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from export_scene import camera_shot, export_spz, video_metadata


def viewer_model(ply, count):
    packed = ply.with_suffix(".spz")
    try:
        with TemporaryDirectory(dir=ply.parent) as staging:
            candidate = Path(staging) / packed.name
            export_spz(ply, candidate, count)
            candidate.replace(packed)
    except (ImportError, AttributeError, RuntimeError, OSError, ValueError) as error:
        packed.unlink(missing_ok=True)
        print(f"SPZ export unavailable ({error}); embedding {ply.name}.", flush=True)
        return ply
    print(f"Packed {ply.stat().st_size:,} PLY bytes into {packed.stat().st_size:,} SPZ bytes.", flush=True)
    return packed


def publish(source, work, out, size, steps):
    prep = json.loads((work / "preparation.json").read_text())
    result = json.loads((out / "quality.json").read_text())
    model_file = out / "scene.ply"
    ply = PlyData.read(model_file)
    fields = set(ply["vertex"].data.dtype.names)
    if not {"f_dc_0", "f_rest_0", "scale_2", "rot_3", "opacity"}.issubset(fields):
        raise ValueError("Missing 3DGS fields in scene.ply")
    model = pycolmap.Reconstruction(work / "colmap/sparse")
    views = sorted((im for im in model.images.values() if im.name.startswith("a_mid/")), key=lambda im: im.name)
    positions = np.array([im.projection_center() for im in views])
    focus = positions.mean(axis=0)
    radius = max(float(np.median(np.linalg.norm(positions - focus, axis=1))), .01)
    up = -np.mean([im.cam_from_world().rotation.matrix()[1] for im in views], axis=0)
    up /= max(np.linalg.norm(up), 1e-8)
    shots, assets = [], {}
    with TemporaryDirectory() as thumbs:
        for index in np.linspace(0, len(views) - 1, min(8, len(views))).round().astype(int):
            im = views[index]
            aim = im.projection_center() + radius * im.cam_from_world().rotation.matrix()[2]
            shot = camera_shot(im, model.cameras[im.camera_id], work / "colmap", Path(thumbs),
                               aim, radius, prep["sample_fps"], True)
            shot["fov"] = 72
            path = Path(thumbs) / shot["image"]
            assets[shot["image"]] = "data:image/webp;base64," + base64.b64encode(path.read_bytes()).decode()
            shots.append(shot)

    count = int(ply["vertex"].count)
    model_file = viewer_model(model_file, count)
    variant = dict(id="cuda", width=size, height=size, model=model_file.name,
                   splats=count, steps=steps, engine="gsplat / NVIDIA CUDA")
    if model_file.suffix == ".spz":
        variant["rotation"] = [1, 0, 0, 0]
    scene = dict(title=source.stem, walk=True, models=[variant], defaultModel="cuda",
                 homeView=shots[0]["name"], shots=shots, focus=focus.tolist(),
                 radius=radius, up=up.tolist(), video=dict(name=source.name, **video_metadata(source)),
                 stats=dict(frames=prep["registered_captures"], sampledFrames=prep["sampled_captures"],
                            points=prep["sparse_points"], reprojectionError=prep["reprojection_error_px"]))
    if "metrics" in result and "final_psnr" in result["metrics"]:
        variant.update(evalPsnr=result["metrics"]["final_psnr"], evalSize=result.get("eval_size", size))
        scene["evalFrames"] = len(result.get("evaluations", []))
    template = Path(__file__).with_name("viewer-template.html").read_bytes()
    before, after = template.split(b"__COLAB_SCENE_JSON__")
    metadata = json.dumps({"scene": scene, "assets": assets}, allow_nan=False).replace("<", "\\u003c")
    target = out / "viewer.html"
    temporary = target.with_suffix(".part")
    with temporary.open("wb") as html, model_file.open("rb") as model_stream:
        html.write(before + metadata[:-1].encode() + b',"model":"')
        while block := model_stream.read(3 * 1024 * 1024):
            html.write(base64.b64encode(block))
        html.write(b'"}' + after)
    temporary.replace(target)
    print(f"Offline viewer: {target} ({variant['splats']:,} splats, {len(shots)} cameras)", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "work", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--size", type=int, required=True)
    p.add_argument("--steps", type=int, required=True)
    publish(**vars(p.parse_args()))
