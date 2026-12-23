"""Build three self-contained viewers for one matched X4 SfM benchmark repeat."""

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import pycolmap
from export_scene import camera_shot, export_model, framing, write_metadata
from PIL import Image
from processing_summary import benchmark_processing
from source_clock import capture_times
from verify_scene import validate_geometry, validate_offline

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("incremental", "global", "hybrid")


def read(path):
    return json.loads(path.read_text())


def held_shots(trial, destination, quality, times, fps):
    """Use only the last, rendered panel, never a frame from the input movie."""
    if quality["comparison_panels"] != ["reference", "before refinement", "after refinement"]:
        raise ValueError("Unknown comparison layout")
    data = trial / "colmap"
    model = pycolmap.Reconstruction(data / "sparse")
    images = {
        im.name: im for im in model.images.values() if im.has_pose and im.name.startswith("a_mid/")
    }
    focus, radius, up, _ = framing(list(images.values()), True)
    selected = [row for row in quality["evaluations"] if row["direction"] == "a_mid"]
    shots = []
    width, height = quality["size"], quality["height"]
    for row in sorted(selected, key=lambda item: item["capture"]):
        image = images[row["name"]]
        if row["capture"] not in quality["holdout_capture_indices"]:
            raise ValueError("Camera was not withheld from photometric training")
        with Image.open(trial / "training" / row["comparison"]) as panels:
            if panels.size != (3 * width + 12, height):
                raise ValueError("Expected three render panels separated by two six-pixel gaps")
            thumbnail = panels.crop((panels.width - width, 0, panels.width, height))
        aim = image.projection_center() + radius * image.cam_from_world().rotation.matrix()[2]
        shot = camera_shot(
            image,
            model.cameras[image.camera_id],
            data,
            destination,
            aim,
            radius,
            fps,
            True,
            thumbnail=thumbnail,
        )
        shot.update(withheld=True, time=times[row["capture"]], fov=76)
        shots.append(shot)
    if not shots:
        raise ValueError("Missing held-out forward camera renders")
    return {
        "shots": shots,
        "homeView": shots[0]["name"],
        "walk": True,
        "focus": focus.tolist(),
        "radius": radius,
        "up": up.tolist(),
        "farClip": 1600.0,
    }


def build(work, repeat=1):
    comparison = read(work / "comparison.json")
    prep = comparison["preparation"]
    probe = prep["probe"]
    stream = probe["streams"][0]
    times = capture_times(read(work / "sampling.json"))
    runs = {r["method"]: r for r in comparison["runs"] if r["repeat"] == repeat}
    folder = work / f"photos-{repeat}"
    measurements = read(folder / "images.json")
    expected = None
    with TemporaryDirectory(dir=folder) as staging:
        for method in METHODS:
            target = Path(staging) / method
            target.mkdir()
            trial = folder / method
            training = trial / "training"
            summary = read(training / "training_summary.json")
            quality = read(training / "quality.json")
            gallery = held_shots(trial, target, quality, times, prep["fps"])
            timeline = [(shot["name"], shot["time"]) for shot in gallery["shots"]]
            if expected is not None and timeline != expected:
                raise ValueError("Preview camera times differ across methods")
            expected = timeline
            variant = export_model(training, summary, target, "model", precise=True)
            if variant["splats"] != quality["gaussian_count"]:
                raise ValueError("Unexpected trained Gaussian count")
            validate_geometry(target, variant, training / "trained_model_params.npz")
            variant.update(
                id="automatic",
                engine="Apple M3 Pro · MLX / Metal",
                evalPsnr=quality["metrics"]["final_psnr"],
                evalSize=quality["size"],
            )
            run = runs[method]
            meta = {
                **gallery,
                "title": f"{method.title()} · X4 SfM · Mac M3 Pro",
                "surfaceNote": f"พรีวิว · เทรน {variant['steps']:,} รอบ",
                "models": [variant],
                "defaultModel": variant["id"],
                "automatic": {"camera": "x4", "renderedViewsOnly": True},
                "processing": benchmark_processing(
                    prep, run, quality, measurements[method]["seconds"]
                ),
                "evalFrames": quality["scored_views"],
                "video": {
                    "name": "Insta360 X4",
                    "width": stream["width"],
                    "height": stream["height"],
                    "duration": float(probe["format"]["duration"]),
                },
                "stats": {
                    "frames": run["captures"],
                    "sampledFrames": prep["count"],
                    "points": run["points"],
                    "reprojectionError": run["error"],
                },
            }
            write_metadata(meta, target / "scene.json")
            html = target / "viewer.html"
            subprocess.run(["node", ROOT / "web/publish-offline.js", target, html], check=True)
            validate_offline(target, meta, html)
            print(f"{method}: {len(timeline)} cameras, {html.stat().st_size:,} bytes")
        for method in METHODS:
            (Path(staging) / method / "viewer.html").replace(folder / method / "viewer.html")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()
    build(args.work.resolve(), args.repeat)
