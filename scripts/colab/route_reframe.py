"""Re-render an already verified CUDA route with level, supported camera headings.

Defaults to a local staging area. --publish updates presentation assets and
timings only, leaving PLY, SPZ, camera calibration and held-out scoring intact.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from large_job import copy_checked, digest, put_json, read_json
from route_finish import SECTION

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from processing_summary import colab_processing


def checked(file, meta):
    if file.stat().st_size != meta["size"] or digest(file) != meta["sha256"]:
        raise ValueError(f"Publication digest differs for {file}")


def reframe(folder, target, source, scratch, *, publish=False):
    """Prepare from a local PLY and an independent copy of the verified manifest."""
    from large_merge_qa import upload
    from publish import camera_gallery, write_viewers
    from route_camera import render_views
    from train_data import load_scene

    row = read_json(folder / "verified.json")
    if row.get("reframe"):
        return
    if read_json(target / "verified.json") != row:
        raise ValueError(f"Source and publication manifest differ in {target}")
    if row["id"] != folder.name or not SECTION.fullmatch(folder.name):
        raise ValueError("Section identity mismatch")
    start = time.time()
    out = folder / "result"
    files = row["files"]
    model = "scene.spz" if "scene.spz" in files else "scene.ply"
    for name in {"scene.ply", model, "quality.json", "viewer-stream.html"}:
        checked(out / name, files[name])
    for name in ("timing.json", "preparation.json"):
        checked(folder / name, files[name])
    prep, timing = [
        read_json(folder / name) for name in ("preparation.json", "timing.json")
    ]
    quality = read_json(out / "quality.json")
    if (
        prep["source"] != source.name
        or row["source_sha256"] != prep["source_sha256"]
        or quality["metrics"] != row["metrics"]
        or quality["scene_sha256"] != row["scene_sha256"]
    ):
        raise ValueError("Source or model identity mismatch")

    # Always render to a side directory. No published model is re-encoded.
    scratch.mkdir(parents=True, exist_ok=True)
    data = folder / "colmap"
    views = load_scene(data, row["size"], None)[0]
    params, degree = upload([out / "scene.ply"])
    if len(params["means"]) != row["gaussians"]:
        raise ValueError("PLY Gaussian count differs from the export")
    args = SimpleNamespace(
        data=data,
        out=scratch,
        size=row["size"],
        studio=True,
        route=True,
        capture_fps=prep["sample_fps"],
    )
    movie = render_views(params, views, args, degree, source)
    if movie["frames"] != quality["preview"]["frames"] or movie["fps"] != 24:
        raise ValueError("Playback clock changed")
    quality["preview"] = movie
    put_json(scratch / "quality.json", quality)
    gallery, assets = camera_gallery(folder, scratch, prep, quality)
    text = (out / "viewer-stream.html").read_text()
    embedded = text.split('id="embedded-scene">', 1)[1].split("</script>", 1)[0]
    scene = json.loads(embedded)["scene"]
    if scene["models"][0]["model"] != model:
        raise ValueError("Unexpected viewer asset")
    scene.update(gallery)
    elapsed = time.time() - start
    timing["stage_seconds"]["reframe"] = round(elapsed, 3)
    timing["elapsed_seconds"] = round(timing["elapsed_seconds"] + elapsed, 3)
    scene["processing"] = colab_processing(prep, quality, timing)
    write_viewers(scratch, scene, assets, out / model, stream=True)
    print(
        "Reframed",
        folder.name,
        movie.get("guidance"),
        "frames",
        movie["frames"],
        "elapsed",
        round(time.time() - start, 3),
        flush=True,
    )
    if not publish:
        return

    # A separate restartable publication updates the manifest last. Retain
    # original local assets until the replacement has been verified.
    names = ("quality.json", "viewer-stream.html", "viewer.html", "preview.mp4")
    for name in names:
        copy_checked(scratch / name, target / name)
    finished = time.time()
    elapsed = round(finished - start - elapsed, 3)
    timing["stage_seconds"]["save_reframe"] = elapsed
    timing["elapsed_seconds"] = round(timing["elapsed_seconds"] + elapsed, 3)
    put_json(scratch / "timing.json", timing)
    copy_checked(scratch / "timing.json", target / "timing.json")
    updated = copy.deepcopy(row)
    updated["reframe"] = {
        "started": start,
        "finished": finished,
        "guidance": movie.get("guidance"),
    }
    updated["processing"] = colab_processing(prep, quality, timing)
    for name in (*names, "timing.json"):
        item = scratch / name
        updated["files"][name] = {"size": item.stat().st_size, "sha256": digest(item)}
        checked(target / name, updated["files"][name])
    put_json(scratch / "verified.json", updated)
    put_json(scratch / "previous.json", row)
    # Verified results in 'scratch' permit recovery after a failed Drive write.
    put_json(target / "verified.json", updated)
    for name in names:
        copy_checked(scratch / name, out / name)
    copy_checked(scratch / "timing.json", folder / "timing.json")
    put_json(folder / "verified.json", updated)
    print("Published presentation", folder.name, round(finished - start, 3), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "source", "output", "stage"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--only", action="append")
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    info = read_json(args.work / "source.json")
    if (
        info != read_json(args.output / "source.json")
        or info["source"] != args.source.name
        or info["input_bytes"] != args.source.stat().st_size
    ):
        raise ValueError("Work, source and output directories do not match")
    if args.publish and (args.output / "report.json").exists():
        raise ValueError("Use a new output for an already completed route")
    stage = args.stage.resolve()
    for location in (args.work.resolve(), args.output.resolve()):
        if stage == location or location in stage.parents or stage in location.parents:
            raise ValueError("Use an independent staging directory")
    for marker in sorted((args.work / "blocks").glob("*/verified.json")):
        folder = marker.parent
        if args.only and folder.name not in args.only:
            continue
        reframe(
            folder,
            args.output / "sections" / folder.name,
            args.source,
            stage / folder.name,
            publish=args.publish,
        )


if __name__ == "__main__":
    main()
