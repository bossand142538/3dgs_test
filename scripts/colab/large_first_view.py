"""Publish an aligned single-block preview while the rest of the capture trains."""

import argparse
import json
import tempfile
import zipfile
from pathlib import Path

from large_train_merge import merge
from large_view import PACK, SHELL, build


def clock(seconds):
    minutes, seconds = divmod(round(seconds * 10), 600)
    return f"{minutes:02d}:{seconds // 10:02d},{seconds % 10}"


def publish_first(work, models, block, out, template=None):
    work, models, out = work.resolve(), models.resolve(), out.resolve()
    if out == work / "viewer":
        raise ValueError(
            "Choose a separate output directory for the first-block preview"
        )
    preparation = json.loads((work / "large_preparation.json").read_text())
    row = next((b for b in preparation["blocks"] if str(b["id"]) == block), None)
    if row is None:
        raise ValueError(f"Block {block} is absent from the preparation manifest")
    if not (models / block / "scene.ply").is_file():
        raise FileNotFoundError(models / block / "scene.ply")
    times = [float(row["timestamps"][str(i)]) for i in row["core_indices"]]
    if not times:
        raise ValueError(f"Block {block} has no core camera timestamps")
    name = Path(
        preparation.get("source_name") or preparation.get("source") or "X4"
    ).stem
    title = f"{name} · พรีวิวบล็อก {block} · {clock(min(times))}–{clock(max(times))}"

    # The parent manifest is updated by the running reconstruction. This snapshot
    # uses only verified model geometry and reads the original calibrated cameras.
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".first-view-") as temp:
        staging = Path(temp)
        partial = {
            **preparation,
            "source_name": title,
            "blocks": [{**row, "path": str((work / row["path"]).resolve())}],
        }
        (staging / "large_preparation.json").write_text(json.dumps(partial))
        merged, viewer = staging / "merged", staging / "viewer"
        merge(staging, models, merged)
        build(staging, merged, viewer, template=template, lod_tool="off")
        with zipfile.ZipFile(viewer / PACK) as archive:
            if (
                archive.testzip()
                or archive.read(SHELL) != (viewer / SHELL).read_bytes()
            ):
                raise OSError("First-block archive failed its offline viewer readback")
        if not out.exists():
            viewer.replace(out)
        else:
            (viewer / PACK).replace(out / PACK)
            (viewer / SHELL).replace(out / SHELL)
    print(f"Published {title} in {out}", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("work", "models", "out"):
        cli.add_argument("--" + arg, required=True, type=Path)
    cli.add_argument("--block", required=True)
    cli.add_argument("--template", type=Path)
    publish_first(**vars(cli.parse_args()))
