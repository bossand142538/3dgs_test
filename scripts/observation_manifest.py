"""Bind original exposures, camera calibration and training photographs together."""

import json
from pathlib import Path

from verify_scene import digest, inventory, write_json


def record(folder, source, work, rows, names):
    photos = inventory(folder / "images")
    if set(photos) != set(names):
        raise ValueError("Incomplete or unexpected full-resolution views")
    inputs = ["sampling.json", "colmap/sparse/cameras.bin", "colmap/sparse/images.bin"]
    if (work / "sfm/calibrated-rig.json").is_file():
        inputs.append("sfm/calibrated-rig.json")
    else:
        inputs.append("sparse-model.txt")
        model = (work / "sparse-model.txt").read_text().strip()
        inputs.extend([f"{model}/cameras.bin", f"{model}/images.bin"])
    manifest = {
        "source": digest(source),
        "registration": {key: digest(work / key) for key in inputs},
        "exposures": rows,
        "images": photos,
    }
    write_json(folder / "manifest.json", manifest)
    return digest(folder / "manifest.json")


def observations(folder, size, *, source=None, work=None):
    folder = Path(folder)
    info = json.loads((folder / "summary.json").read_text())
    path = folder / "manifest.json"
    if (info["width"], info["height"]) != tuple(size):
        raise ValueError("Mismatch between training and decoded observation grids")
    if path.is_symlink() or info.get("manifestSHA256") != digest(path):
        raise ValueError("Unexpected full-resolution image manifest")
    manifest = json.loads(path.read_text())
    if len(manifest["images"]) != info["views"] or not manifest["images"]:
        raise ValueError("Incomplete full-resolution observation inventory")
    if source is not None and source != manifest["source"]:
        raise ValueError("The observation pass used a different input file")
    if work is not None:
        if inventory(folder / "images") != manifest["images"]:
            raise ValueError("A full-resolution image changed after decoding")
        for key, expected in manifest["registration"].items():
            f = work / key
            if not f.resolve().is_relative_to(work.resolve()) or digest(f) != expected:
                raise ValueError("The calibration changed after decoding")
        sampling = json.loads((work / "sampling.json").read_text())
        if sampling.get("clock") != "decoded":
            raise ValueError("The observation pass requires presentation timestamps")
        from detail_views import exposures

        times = {int(Path(name).stem.split("_")[-1]) for name in manifest["images"]}
        if [list(row) for row in exposures(sampling, times)] != manifest["exposures"]:
            raise ValueError("The photographs are from different exposures")
    return manifest["images"]


def verify_job(work, source_hash):
    settings = json.loads((work / "schedule.json").read_text())
    if not settings.get("original_views"):
        return
    folder = work / "observations"
    photos = observations(folder, settings["detail"], source=source_hash, work=work)
    split = json.loads((work / "detail/split.json").read_text())
    if (
        split.get("observationManifest") != digest(folder / "manifest.json")
        or split.get("total_registered_views") != len(photos)
        or not set(split.get("withheld", [])) <= photos.keys()
    ):
        raise ValueError("The detailed model did not use the recorded images")
