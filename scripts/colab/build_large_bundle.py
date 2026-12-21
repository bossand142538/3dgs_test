"""Build the portable long-capture Colab worker and its offline web viewer."""

import argparse
import subprocess
import tempfile
import zipfile
from pathlib import Path

from build_bundle import ROOT, SHARED, build_viewer_template


def build(destination):
    worker = ROOT / "scripts/colab"
    shared = [ROOT / "scripts" / (name + ".py") for name in [*SHARED, "x4/add_seeds"]]
    reused = [
        "setup.sh",
        "compare_local_008.py",
        "local_008_candidate.py",
        "local_008_renderer.py",
        "publish.py",
        "large_view_lod.sh",
        "prepare.py",
        "prepare_masks.py",
        "train.py",
        "train_data.py",
        "train_detail.py",
    ]
    files = (
        shared
        + [worker / name for name in reused]
        + sorted(worker.glob("large_*.py"))
        + sorted(worker.glob("gpu_*.py"))
    )
    for required in [
        "large_prepare.py",
        "large_train.py",
        "large_train_merge.py",
        "large_view.py",
        "large_job.py",
    ]:
        if worker / required not in files:
            raise FileNotFoundError(required)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as directory:
        viewer = Path(directory) / "large_view_template.html"
        subprocess.run(
            ["node", str(worker / "large_view_build.mjs"), str(viewer)], check=True
        )
        single_scene_viewer = Path(directory) / "viewer-template.html"
        build_viewer_template(single_scene_viewer)
        partial = destination.with_suffix(".partial")
        with zipfile.ZipFile(partial, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in files:
                archive.write(path, path.relative_to(ROOT))
            archive.write(viewer, "scripts/colab/large_view_template.html")
            archive.write(single_scene_viewer, "scripts/colab/viewer-template.html")
        with zipfile.ZipFile(partial) as archive:
            if archive.testzip() is not None:
                raise ValueError("Worker archive failed CRC validation")
        partial.replace(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output)
