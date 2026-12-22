"""Publish a single automatically chosen scene, rendered thumbnails and camera path."""

import json
from pathlib import Path

import numpy as np
import pycolmap
from export_scene import camera_shot, export_model, write_metadata
from source_clock import capture_times
from x4.active_region import FAR_CLIP
from x4.render_flight import render_thumbnails
from x4.stereo_seeds import capture


def framing(views, rig):
    """Use orbit controls only for cameras converging on a common subject."""
    positions = np.stack([im.projection_center() for im in views])
    rotations = np.stack([im.cam_from_world().rotation.matrix() for im in views])
    up = -np.mean(rotations[:, 1], axis=0)
    if np.linalg.norm(up) < 0.35:
        up = -rotations[0, 1]
    up /= np.linalg.norm(up)
    center = np.median(positions, axis=0)
    scale = max(0.01, float(np.median(np.linalg.norm(positions - center, axis=1))))
    if rig:
        return center, scale, up, True
    directions = rotations[:, 2]
    cross_sections = np.eye(3) - directions[:, :, None] * directions[:, None, :]
    rays = np.einsum("nij,nj->ni", cross_sections, positions)
    focus = np.linalg.lstsq(cross_sections.sum(0), rays.sum(0), rcond=None)[0]
    delta = focus - positions
    distances = np.linalg.norm(delta, axis=1)
    cosines = np.sum(directions * delta, axis=1) / np.maximum(distances, 1e-8)
    if np.mean(cosines > 0.76) < 0.75 or np.linalg.norm(focus - center) > 2.8 * scale:
        return center, scale, up, True
    return focus, max(0.01, float(np.median(distances))), up, False


def choose_views(views, rig, people):
    """Include regular views plus the strongest moving-foreground example per lens."""
    selected = []
    for direction in ["a_mid", "b_mid"] if rig else ["."]:
        group = [im for im in views if Path(im.name).parent.as_posix() == direction]
        if not group:
            continue
        slots = 7 if direction == "a_mid" else 4 if rig else 14
        keys = np.linspace(0, len(group) - 1, min(slots, len(group))).round().astype(int)
        indices = set(keys.tolist())

        def area(im, direction=direction):
            name = f"{direction[0]}/{Path(im.name).name}" if rig else im.name
            return people.get(name, 0)

        strongest = max(range(len(group)), key=lambda i: area(group[i]))
        if area(group[strongest]) > 0:
            indices.add(strongest)
        selected.extend(group[i] for i in sorted(indices))
    return selected


def publish(source, work, model, probe, fps, stats, steps, decision, report, commands):
    scene = work / "publishing"
    scene.mkdir()
    rig = source.suffix.lower() == ".insv"
    duration = float(probe["format"]["duration"])
    stream = probe["streams"][0]
    quality = decision["test"]
    seed_path = work / "detail-seeds/summary.json"
    variant = export_model(model, report, scene, "model", precise=seed_path.is_file())
    seeds = json.loads(seed_path.read_text()) if seed_path.is_file() else {}
    captures = work / "observations/summary.json"
    native = json.loads(captures.read_text()) if captures.is_file() else {}
    variant.update(
        id="automatic",
        label="อัตโนมัติ",
        steps=steps + report["steps"],
        evalPsnr=quality["enhanced"].get("psnr", decision["allHeldOut"]["psnr"]),
        evalSize=max(report["width"], report["height"]),
    )
    registered = pycolmap.Reconstruction(work / "colmap/sparse")
    views = sorted(
        (
            im
            for im in registered.images.values()
            if not rig or im.name.startswith(("a_mid/", "b_mid/"))
        ),
        key=lambda im: im.name,
    )
    primary = [im for im in views if not rig or im.name.startswith("a_mid/")]
    focus, radius, up, walk = framing(primary, rig)
    people = json.loads((work / "people.json").read_text())
    selected = choose_views(views, rig, people)
    times = capture_times(json.loads((work / "sampling.json").read_text()))
    checkpoint = model / "trained_model_params.npz"
    display = json.loads((work / "display.json").read_text())["settings"]
    thumbnails = render_thumbnails(checkpoint, registered, selected, side=720, display=display)
    shots = []
    for im, thumbnail in zip(selected, thumbnails, strict=True):
        target = (
            im.projection_center() + radius * im.cam_from_world().rotation.matrix()[2]
            if walk
            else focus
        )
        shot = camera_shot(
            im,
            registered.cameras[im.camera_id],
            work / "colmap",
            scene,
            target,
            radius,
            fps,
            True,
            thumbnail=thumbnail,
        )
        if times:
            shot["time"] = times[capture(im.name)]
        if rig:
            shot["fov"] = 76
        shots.append(shot)
    if not shots:
        raise ValueError("No renderable calibrated views")
    seconds = np.clip(duration * (0.85 if rig else 0.4), 5, 32)
    commands.script(
        "render_flight",
        "--data",
        work / "colmap",
        "--checkpoint",
        checkpoint,
        "--out-dir",
        scene,
        "--automatic",
        "--display",
        work / "display.json",
        "--view",
        "a_mid" if rig else ".",
        "--seconds",
        str(float(seconds)),
        "--long-edge",
        str(1920 if (work / "observations").is_dir() else min(1600, max(960, int(1.25 * variant["evalSize"])))),
    )
    if not (scene / "preview.mp4").is_file():
        raise RuntimeError("Camera preview was not generated")
    repair = report["occlusionRepair"]
    initialization = json.loads((work / "colmap-stereo/initialization.json").read_text())
    measured = initialization.get("observedEdges", {})
    info = dict(
        title=source.stem,
        walk=walk,
        preview="preview.mp4",
        evalFrames=quality["rgb_views"],
        models=[variant],
        defaultModel=variant["id"],
        homeView=shots[0]["name"],
        shots=shots,
        focus=focus.tolist(),
        radius=radius,
        farClip=FAR_CLIP,
        up=up.tolist(),
        stats=stats,
        video=dict(
            name=source.name, width=stream["width"], height=stream["height"], duration=duration
        ),
        automatic=dict(
            camera="x4" if rig else "perspective",
            display=display,
            renderedViewsOnly=True,
            detectedVolumes=len(repair["volumes"]),
            removedSplats=repair["removed"],
            multiviewFloorSeeds=report["interpolatedSeeds"],
            estimatedFloorSeeds=repair["interpolatedFloor"],
            estimatedSurfaceSeeds=repair["interpolatedSurfaces"],
            estimatedBackgroundSeeds=repair["interpolatedBackground"],
            personFilter=repair["mode"],
            observedEdgeSeeds=measured.get("added", 0),
            observedEdgePixels=measured.get("releasedPixels", 0),
            distantSkySeeds=seeds.get("sky", {}).get("added", 0),
            distantSceneSeeds=seeds.get("farField", {}).get("added", 0),
            trainingGrid=[report["width"], report["height"]],
            verifiedViews=native.get("views", 0),
            selectedStage=decision["checkpoint"],
        ),
    )
    write_metadata(info, scene / "scene.json")
    return info
