"""Evaluate two verified Studio jobs without opening or changing their output files for writing."""

import argparse
import json
from pathlib import Path

from verify_scene import verify
from x4.evaluate_cleanup import compare


def inputs(folder):
    proof = verify(folder)
    work = folder / "reconstruction"
    record = json.loads((work / "provenance.json").read_text())
    choice = json.loads((work / "selection.json").read_text())["checkpoint"]
    model = choice + "/trained_model_params.npz"
    split = (
        "detail/split.json" if "detail/split.json" in record["evidence"] else "training/split.json"
    )
    if model not in record["evidence"] or split not in record["evidence"]:
        raise ValueError("The selected model and split need to be in the job evidence")
    metadata = json.loads((folder / "scene/scene.json").read_text())["automatic"]
    if metadata["selectedStage"] != choice:
        raise ValueError("Published model selection differs from the job evidence")
    return proof["sourceSHA256"], metadata["camera"], work / model, work / split


def compare_jobs(previous, current, output):
    """Use the current job's resolution and stereo audit with a common set of held-out views."""
    if output.exists() or any(
        output.resolve().is_relative_to(folder.resolve()) for folder in (previous, current)
    ):
        raise ValueError("Write the comparison to a new directory outside both jobs")
    prior_source, prior_camera, before, old_split = inputs(previous)
    source, camera, after, split = inputs(current)
    if prior_source != source or prior_camera != camera:
        raise ValueError("Both jobs must start from the same source and camera type")
    data = json.loads(split.read_text())
    compare(
        current / "reconstruction",
        split,
        before,
        after,
        output,
        size=data["size"],
        height=data.get("height", data["size"]),
        images=False,
        baseline_work=previous / "reconstruction",
        baseline_split=old_split,
        same_sensor=camera == "perspective",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("previous", "current", "output"):
        parser.add_argument(arg, type=Path)
    compare_jobs(**vars(parser.parse_args()))
