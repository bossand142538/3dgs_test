"""Bind the actual training images, masks, geometry and depth to a new Studio run."""

import json
from concurrent.futures import ThreadPoolExecutor

from verify_scene import digest, file_record, write_json
from x4.stereo_seeds import capture

NAME = "training-inputs.json"


def record_path(root, model, create):
    """Use the trainer's registered cameras, never preview interpolation or extrapolation."""
    from live_scene import camera_records

    path = root / "camera-track.json"
    if not create and not path.exists():
        return False  # Older input manifests did not include the inspector.
    sample = json.loads((root / "sampling.json").read_text())
    if sample.get("clock") != "decoded":
        return False
    track = {k: sample[k] for k in ("clock", "indices", "selected", "sourceFrames", "times")}
    track.update(paired=bool(sample.get("paired")), cameras=camera_records(model))
    if create:
        with path.open("x") as stream:
            json.dump(track, stream, allow_nan=False, separators=(",", ":"))
    elif path.is_symlink() or json.loads(path.read_text()) != track:
        raise ValueError("The recorded camera path or capture time changed")
    return True


def inputs(work, *, create_track=False):
    """Inventory only the data consumed by this run, before any model is fitted."""
    import pycolmap

    root = work.resolve()
    data = root / "colmap-stereo"
    init = json.loads((data / "initialization.json").read_text())
    held = set(init["holdoutTimes"])
    photos = root / "colmap/images"
    masks = root / "colmap/masks"
    if (data / "images").resolve() != photos:
        raise ValueError("The initial trainer must use this run's original rectified photos")
    folders = [photos, masks, root / "colmap/sparse", data / "sparse", root / "stereo"]
    if (root / "moving").is_dir():
        folders += [root / f for f in ("raw", "moving", "sfm/sparse")]
        if (root / "sfm/pose-support.json").is_file():
            from x4.rig_support import verify as verify_support
            verify_support(root)
        if (root / "sfm/lens-review.json").is_file():
            from x4.refine_lenses import verify

            verify(root / "sfm", held)
    else:
        folders += [root / "frames", root / (root / "sparse-model.txt").read_text().strip()]
    if init.get("observedEdges") is not None:
        folders.append(root / "occlusion-observations")
    names = {"sampling.json", "colmap-stereo/initialization.json"}
    if (root / "silhouette-review.json").is_file():
        names.add("silhouette-review.json")
        folders.append(root / "feature-masks")
        if (root / "partial-masks").is_dir():
            folders.append(root / "partial-masks")
    if (root / "loop-closure.json").is_file():
        names.update(("loop-closure.json", "registration.json", "sparse-model.txt"))
    for name in (
        "sfm/calibrated-rig.json", "sfm/factory-rig.json", "sfm/lens-review.json",
        "sfm/pair-selection.json", "sfm/pose-support.json",
    ):
        if (root / name).is_file():
            names.add(name)
    if (root / "sfm/factory-sparse").is_dir():
        folders.append(root / "sfm/factory-sparse")
    for folder in folders:
        if not folder.resolve().is_relative_to(root) or not folder.is_dir():
            raise ValueError(f"Missing capture data or external path at {folder}")
        for f in folder.rglob("*"):
            if f.name.startswith(".") or f.name == "proof.json" or not f.is_file():
                continue
            names.add(f.relative_to(root).as_posix())

    def item(name):
        f = root / name
        if not f.resolve().is_relative_to(root):
            raise ValueError(f"External file in training inputs: {name}")
        return name, file_record(f)

    # Each mask either directly references the original or was derived inside
    # this job. No other job's data, even if it has the same capture numbers.
    model = pycolmap.Reconstruction(data / "sparse")
    if record_path(root, model, create_track):
        names.add("camera-track.json")
    frames = sorted(im.name for im in model.images.values())
    if not frames:
        raise ValueError("Missing rectified photographs")
    for name in frames:
        if "colmap/images/" + name not in names:
            raise ValueError("Registered view has no recorded photograph")
        names.add("colmap-stereo/masks/" + name + ".png")
    with ThreadPoolExecutor(3) as pool:
        values = dict(pool.map(item, sorted(names)))
    for name in frames:
        mask = "masks/" + name + ".png"
        if capture(name) in held and values["colmap-stereo/" + mask] != values["colmap/" + mask]:
            raise ValueError("A withheld mask changed during training preparation")
    return dict(photos=len(frames), heldOut=sorted(held), files=values)


def record_inputs(work):
    path = work / NAME
    if path.exists():
        raise FileExistsError("Refusing to replace the input manifest")
    write_json(path, inputs(work, create_track=True))


def verify_inputs(work):
    path = work / NAME
    if path.is_symlink():
        raise ValueError("Missing local record of training inputs")
    expected = json.loads(path.read_text())
    observed = inputs(work)
    if expected != observed:
        raise ValueError("Training inputs changed after preparation")
    split = json.loads((work / "training/split.json").read_text())
    if observed["heldOut"] != sorted(split["holdout_capture_indices"]):
        raise ValueError("Training and preparation reserved different exposures")
    return dict(
        manifestSHA256=digest(path), photos=observed["photos"], files=len(observed["files"])
    )
