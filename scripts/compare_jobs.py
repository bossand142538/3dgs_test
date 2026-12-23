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


def compare_jobs(
    previous,
    current,
    output,
    grid="current",
    labels=None,
    opacity_audit=False,
    review=False,
    boundary_review=False,
    rgb_only=False,
    common_test=False,
):
    """Compare on a common grid. The stereo audit always comes from the current job."""
    if common_test and (not rgb_only or labels):
        raise ValueError("Common reporting views require --rgb-only without labels")
    if rgb_only and (opacity_audit or boundary_review):
        raise ValueError("Depth and boundary diagnostics require aligned trajectories")
    if grid not in ("current", "previous", "observations"):
        raise ValueError("Unknown evaluation grid")
    if output.exists() or any(
        output.resolve().is_relative_to(folder.resolve()) for folder in (previous, current)
    ):
        raise ValueError("Write the comparison to a new directory outside both jobs")
    prior_source, prior_camera, before, old_split = inputs(previous)
    source, camera, after, split = inputs(current)
    if prior_source != source or prior_camera != camera:
        raise ValueError("Both jobs must start from the same source and camera type")
    data = json.loads((old_split if grid == "previous" else split).read_text())
    # Use the current run's actual colour targets. A larger render of the
    # small registration JPEG cannot test recovery of fine sensor detail.
    observations = None
    if grid != "previous" and data.get("observationManifest"):
        observations = current / "reconstruction/observations"
    elif grid == "observations":
        raise ValueError("This job did not record original exposure observations")
    writer = None
    if rgb_only and review:
        from sensor_review import SensorReview

        writer = SensorReview(output)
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
        same_sensor=camera in {"perspective", "x4"},
        labels=labels,
        opacity_audit=opacity_audit,
        rgb_only=rgb_only,
        common_test=common_test,
        review_pixels=writer,
        observations=observations,
    )
    if writer is not None:
        writer.finish()
    elif review:
        from inspection_views import inspection

        inspection(previous / "reconstruction", current / "reconstruction", before, after, output)
    if boundary_review:
        from occlusion_review import review_boundaries

        review_boundaries(
            previous / "reconstruction", current / "reconstruction", before, after, output
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("previous", "current", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument(
        "--rgb-only",
        action="store_true",
        help="Compare the same physical exposures even when trajectories differ. Excludes depth.",
    )
    parser.add_argument(
        "--common-test",
        action="store_true",
        help="Use only views reserved for final reporting in both jobs. Requires --rgb-only.",
    )
    parser.add_argument("--opacity-audit", action="store_true")
    parser.add_argument(
        "--boundary-review", action="store_true", help="Measure visible pixels inside coarse masks"
    )
    parser.add_argument(
        "--review", action="store_true", help="Render matched views and a local review page"
    )
    parser.add_argument(
        "--grid", choices=("previous", "current", "observations"), default="current"
    )
    parser.add_argument(
        "--labels", type=Path, help="Also measure semantic regions on all held-out views"
    )
    compare_jobs(**vars(parser.parse_args()))
