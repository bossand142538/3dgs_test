"""Localize omitted video frames in a fixed scene and compare two Gaussian checkpoints."""

import argparse
import json
import os
from pathlib import Path
from shutil import copy2
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw
import pycolmap

from surface_evidence import build_depth


def reconstruction(dataset):
    sparse = dataset / "sparse"
    return pycolmap.Reconstruction(str(sparse if (sparse / "cameras.bin").is_file() else sparse / "0"))


def prepare(run, frames, output):
    if output.resolve() == run.resolve():
        raise ValueError("Use an evaluation directory separate from the training run")
    original = reconstruction(run / "colmap")
    retained = sorted(im.name for im in original.images.values())
    model_record = run / "sparse-model.txt"
    if model_record.is_file():
        candidates = [run / model_record.read_text().strip() / "cameras.bin"]
    else:
        candidates = sorted((run / "sparse").rglob("cameras.bin"))
    for camera_file in candidates:
        raw_dir = camera_file.parent
        raw = pycolmap.Reconstruction(str(raw_dir))
        if sorted(im.name for im in raw.images.values()) == retained:
            break
    else:
        raise ValueError("Cannot match the retained undistorted images to a raw sparse model")
    if raw.num_cameras() != 1:
        raise ValueError("Video localization expects the single shared camera used by reconstruct.sh")
    source_names = {p.relative_to(run / "frames").as_posix() for p in (run / "frames").rglob("*.jpg")}
    full_names = {p.relative_to(frames).as_posix() for p in frames.rglob("*.jpg")}
    heldout = sorted(full_names - source_names)
    if not heldout or not source_names <= full_names:
        raise ValueError("Expected a complete frames directory including additional withheld JPGs")
    ordered = {name: index for index, name in enumerate(sorted(full_names))}
    output.mkdir(parents=True, exist_ok=True)
    merged = output / "registered"
    merged.mkdir(exist_ok=True)
    dataset = output / "colmap"
    dataset.mkdir(exist_ok=True)
    additions, pairs, db = output / "heldout.txt", output / "match-pairs.txt", output / "localize.db"
    additions.write_text("".join(name + "\n" for name in heldout))
    with pairs.open("w") as f:
        for name in heldout:
            nearby = sorted(retained, key=lambda other: abs(ordered[name] - ordered[other]))
            for peer in nearby[:18]:
                f.write(f"{name} {peer}\n")
    copy2(run / "database.db", db)
    binary = Path(__file__).resolve().parents[1] / ".tools/colmap-metal-deps/build/src/colmap/exe/colmap"
    use_metal = (raw_dir / "rigs.bin").is_file() and binary.is_file()
    cmd = str(binary) if use_metal else "colmap"
    options = subprocess.check_output([cmd, "feature_extractor", "-h"], stderr=subprocess.STDOUT, text=True)
    use_modern = "--FeatureExtraction.use_gpu" in options
    flags = "1" if use_metal else "0"
    features = (["--FeatureExtraction.use_gpu", flags, "--FeatureExtraction.max_image_size", "1600"]
                if use_modern else ["--SiftExtraction.use_gpu", "0", "--SiftExtraction.max_image_size", "1600"])
    matching = ["--FeatureMatching.use_gpu", flags] if use_modern else ["--SiftMatching.use_gpu", "0"]

    def call(stage, *options):
        with (output / f"{stage}.log").open("w") as log:
            subprocess.run([cmd, stage, *map(str, options)], stdout=log, stderr=subprocess.STDOUT, check=True)

    call("feature_extractor", "--database_path", db, "--image_path", frames,
         "--image_list_path", additions, "--ImageReader.existing_camera_id", next(iter(raw.cameras.keys())),
         "--SiftExtraction.max_num_features", 6144, *features)
    call("matches_importer", "--database_path", db, "--match_list_path", pairs, "--match_type", "pairs", *matching)
    call("image_registrator", "--database_path", db, "--input_path", raw_dir, "--output_path", merged,
         "--Mapper.ba_refine_focal_length", 0, "--Mapper.ba_refine_extra_params", 0,
         "--Mapper.ba_refine_principal_point", 0, "--Mapper.abs_pose_max_error", 4,
         "--Mapper.fix_existing_frames" if use_modern else "--Mapper.fix_existing_images", 1,
         "--Mapper.num_threads", 6)
    call("image_undistorter", "--input_path", merged, "--output_path", dataset, "--image_path", frames,
         "--output_type", "COLMAP", "--max_image_size", 1600)
    audit = reconstruction(dataset)
    fixed_ids = list(original.points3D.keys())
    np.testing.assert_allclose(np.stack([audit.points3D[i].xyz for i in fixed_ids]),
                               np.stack([original.points3D[i].xyz for i in fixed_ids]),
                               rtol=0, atol=1e-9)
    merged_by_name = {im.name: im for im in audit.images.values()}
    for image in original.images.values():
        aligned = merged_by_name[image.name]
        np.testing.assert_allclose(aligned.cam_from_world().matrix(), image.cam_from_world().matrix(), rtol=0, atol=1e-9)
        np.testing.assert_allclose(audit.cameras[aligned.camera_id].params, original.cameras[image.camera_id].params,
                                   rtol=0, atol=1e-8)
    localized = [name for name in heldout if name in merged_by_name]
    if not localized:
        raise RuntimeError("Could not localize any omitted frame in the training coordinate system")
    peers = {name for i, name in enumerate(retained) if i % 12 != 0}
    depth = build_depth(dataset, output / "depth", max_views=len(localized), audit=True,
                        holdout_names=localized, peer_names=peers)
    summary = {"withheld": heldout, "localized": localized, "checkedTrainingCameras": len(retained),
               "checkedTrainingPoints": len(fixed_ids), "auditDepthMaps": depth["count"]}
    (output / "registration.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


def prepare_internal(run, output):
    """Use the trainer's saved validation indices; peers come only from its training split."""
    dataset = run / "colmap"
    source = json.loads((run / "training/training_summary.json").read_text())
    cameras = reconstruction(dataset)
    ordered = sorted(im.name for im in cameras.images.values())
    interval = source["test_every"]
    refs = [ordered[frame["frame_index"]] for frame in source["eval_frame_summaries"]]
    peers = {name for i, name in enumerate(ordered) if i % interval != 0}
    if not refs or peers.intersection(refs):
        raise ValueError("The checkpoint must have a disjoint evaluation split")
    summary = build_depth(dataset, output / "depth", max_views=len(refs), test_every=interval,
                          audit=True, holdout_names=refs, peer_names=peers)
    metadata = {"localized": refs, "split": "trainer-validation", "dataset": os.path.relpath(dataset, output),
                "referenceSampling": "trainer-bilinear", "auditDepthMaps": summary["count"]}
    (output / "registration.json").write_text(json.dumps(metadata, indent=2) + "\n")


def compare(evaluation, before, after, output, width=None, height=None):
    import mlx.core as mx
    from refine_room import FILE_FIELDS, camera_batch_arrays, load_colmap_scene, model_from, render
    from scanner_points_training_utils import ssim_index

    def load(path):
        with np.load(path) as model:
            metadata = json.loads(str(model["summary_json"]))
            if metadata.get("normalize_world_space"):
                raise ValueError("Checkpoint must use the coordinates of the registered cameras")
            return (model_from([model[k] for k in FILE_FIELDS]), int(model["active_sh_degree"]),
                    (int(metadata["width"]), int(metadata["height"])))

    mx.set_default_device(mx.gpu)
    mx.set_cache_limit(2 * 1024 ** 3)
    original, proposed = load(before), load(after)
    width, height = width or original[2][0], height or original[2][1]
    if min(width, height) <= 0:
        raise ValueError("Expected positive image size")
    registration = json.loads((evaluation / "registration.json").read_text())
    scene = load_colmap_scene(evaluation / registration.get("dataset", "colmap"), factor=1, width=width, height=height,
                              normalize_world_space=False)
    audit = json.loads((evaluation / "depth/summary.json").read_text())
    if audit.get("split") != "audit":
        raise ValueError("Depth comparison needs independent audit images")
    names = set(registration["localized"])
    valid_depth = {row["view"] for row in audit["maps"]}
    if not valid_depth <= names:
        raise ValueError("Depth manifest contains cameras outside the evaluation split")
    models = [("baseline", original), ("enhanced", proposed)]
    proxies = {label: mx.zeros((1, 1, model.means.shape[1], 2)) for label, (model, _, _) in models}
    cameras = [camera for camera in scene.cameras if camera.image_name in names]
    if len(cameras) != len(names) or not cameras:
        raise ValueError("Missing withheld evaluation cameras")
    showcase = {0, len(cameras) // 2, len(cameras) - 1}
    rows, pictures, overlays = [], [], []
    for i, camera in enumerate(cameras):
        name = camera.image_name
        if registration.get("referenceSampling") == "trainer-bilinear":
            with Image.open(camera.image_path) as image:
                photo = np.asarray(image.convert("RGB").resize((width, height), Image.Resampling.BILINEAR))
        else:
            raw = cv2.imread(str(camera.image_path))
            if raw is None:
                raise FileNotFoundError(camera.image_path)
            photo = cv2.resize(cv2.cvtColor(raw, cv2.COLOR_BGR2RGB), (width, height), interpolation=cv2.INTER_AREA)
        target = mx.array(photo[None]).astype(mx.float32) / 255
        view, intrinsic = camera_batch_arrays([camera], [0])
        row, images = {"view": name}, [photo]
        map_images = []
        measured = None
        if name in valid_depth:
            with np.load(evaluation / "depth" / Path(name).with_suffix(".npz")) as field:
                measured = field["depth"]
            mask = measured > 0
            row["validDepthPixels"] = int(mask.sum())
            row["depthCoverage"] = float(mask.mean())
            if i in showcase:
                thumb = cv2.resize(photo, measured.shape[::-1], interpolation=cv2.INTER_AREA)
                # Dim unmeasured pixels so blank audit regions cannot read as correct surfaces.
                field_overlay = np.where(mask[..., None], thumb, thumb * 0.18).astype(np.uint8)
                map_images.append(field_overlay)
        for label, (model, degree, _) in models:
            pred, inverse = render(model, view, intrinsic, width, height, proxies[label],
                                   with_depth=measured is not None, sh_degree=degree)
            mse = mx.mean(mx.square(pred - target))
            ssim = ssim_index(pred, target, 11)
            scores = {"psnr": float((-10 * mx.log10(mx.maximum(mse, 1e-15))).item()),
                      "ssim": float(ssim.item())}
            if measured is not None:
                # Sample alpha-normalized rendered inverse depth at the audited pixel centers.
                downsampled = cv2.resize(np.asarray(inverse)[0], measured.shape[::-1], interpolation=cv2.INTER_LINEAR)
                ratio = 1 / np.maximum(downsampled[mask] * measured[mask], 1e-8)
                too_near = ratio < 0.8
                scores.update(medianRelativeDepthError=float(np.median(abs(ratio - 1))),
                              tooNearFraction=float(np.mean(too_near)))
                if i in showcase:
                    overlay = field_overlay.copy()
                    flagged = np.zeros_like(mask)
                    flagged[mask] = too_near
                    overlay[flagged] = overlay[flagged] * 0.25 + np.array([255, 53, 29]) * 0.75
                    map_images.append(overlay)
            row[label] = scores
            if i in showcase:
                images.append(np.uint8(np.clip(np.asarray(pred)[0] * 255 + 0.5, 0, 255)))
        rows.append(row)
        if i in showcase:
            pictures.append((name, images))
            if map_images:
                overlays.append((name, map_images))

    aggregate = {}
    for label, _ in models:
        keys = {metric for row in rows for metric in row[label]}
        aggregate[label] = {k: float(np.mean([row[label][k] for row in rows if k in row[label]]))
                            for k in sorted(keys)}
    summary = {"renderSize": [width, height], "rgbViews": len(rows), "depthViews": len(valid_depth),
               "baseline": str(before), "enhanced": str(after), "meanPerView": aggregate,
               "depthRule": "Alpha-normalized inverse depth; too near when rendered Z < 0.8 * stereo Z.",
               "rows": rows}
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    tile = (min(580, width), max(1, round(height * min(580, width) / width)))
    def panels(samples, labels, path):
        page = Image.new("RGB", (3 * tile[0], len(samples) * (24 + tile[1])), "#1d2324")
        draw = ImageDraw.Draw(page)
        for j, (name, images) in enumerate(samples):
            y = j * (tile[1] + 24)
            for i, (label, pixels) in enumerate(zip(labels, images, strict=True)):
                x = i * tile[0]
                draw.text((x + 8, y + 5), f"{label}  |  {name}", fill="white")
                page.paste(Image.fromarray(pixels).resize(tile, Image.Resampling.LANCZOS), (x, y + 24))
        page.save(path, quality=94)

    panels(pictures, ("Withheld video frame", "Baseline", "Enhanced"), output / "comparison.jpg")
    if overlays:
        panels(overlays, ("Stereo coverage", "Baseline: red = over 20% too near",
                          "Enhanced: red = over 20% too near"), output / "depth-comparison.jpg")
    print(json.dumps({"rgbViews": len(rows), "depthViews": len(valid_depth), **aggregate}), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    prep = modes.add_parser("prepare", help="Localize the missing frames using a separate copy of the SfM database")
    prep.add_argument("--run", type=Path, required=True, help="Training run built from the retained frames")
    prep.add_argument("--frames", type=Path, required=True, help="Complete original sequence of JPGs")
    prep.add_argument("--output", type=Path, required=True)
    internal = modes.add_parser("internal", help="Prepare the trainer's saved RGB validation frames and audit depths")
    internal.add_argument("--run", type=Path, required=True)
    internal.add_argument("--output", type=Path, required=True)
    comparison = modes.add_parser("compare", help="Render paired checkpoints at the localized withheld cameras")
    comparison.add_argument("--evaluation", type=Path, required=True)
    comparison.add_argument("--baseline", type=Path, required=True, help="Checkpoint trained without the omitted frames")
    comparison.add_argument("--enhanced", type=Path, required=True)
    comparison.add_argument("--output", type=Path, required=True)
    comparison.add_argument("--width", type=int, help="Defaults to baseline training dimensions")
    comparison.add_argument("--height", type=int)
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args.run, args.frames, args.output)
    elif args.mode == "internal":
        prepare_internal(args.run, args.output)
    else:
        compare(args.evaluation, args.baseline, args.enhanced, args.output, args.width, args.height)


if __name__ == "__main__":
    main()
