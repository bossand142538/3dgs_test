"""Connect completed X4 route exports. No GPU, training session or source video needed."""
import argparse
import json
import re
import subprocess
from pathlib import Path

from large_job import digest, put_json, read_json

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / "viewer-template.html"
SLOT = b"__COLAB_SCENE_JSON__"


def inputs(root, windows=None):
    """Read a thin subset of the publication. Never execute imported HTML."""
    from studio_viewer import _metadata

    def safe(path):
        if not path.is_file() or path.resolve() != path:
            raise ValueError(f"Missing or indirect route file: {path.name}")
        return path

    root = Path(root).resolve()
    report = read_json(safe(root / "report.json"))
    blocks, scenes, records = [], [], []
    for row in report["sections"]:
        name = row["id"]
        if not re.fullmatch(r"[0-9]{3,6}", name):
            raise ValueError("Expected one connected block per window")
        folder = root / "sections" / name
        if read_json(safe(folder / "verified.json")) != row:
            raise ValueError("Published model has changed: " + name)
        data = read_json(safe(root / "geometry" / (name + ".json")))
        block, = data["blocks"]
        if windows and not block.get("poses"):
            saved, = read_json(safe(Path(windows).resolve() / (name + ".json")))["blocks"]
            if any(saved[k] != block[k] for k in ("id", "timestamps", "source_frames", "core_indices")):
                raise ValueError("Calibration cache mismatch: " + name)
            block["poses"] = saved["poses"]
        page = folder / "viewer-stream.html"
        scene = _metadata(safe(page if page.exists() else folder / "viewer.html"))["scene"]
        scenes.append({k: scene[k] for k in ("models", "up", "shots", "video")})
        records.append({k: row[k] for k in ("id", "source_sha256", "gaussians", "core_indices",
                                              "preview_range", "files")})
        blocks.append(block)
    return dict(blocks=blocks, scenes=scenes, report=dict(source=report["source"], sections=records))


def assemble(data):
    """Use exactly the same fitting code as the interactive Colab viewer."""
    result = subprocess.run(
        ["node", str(HERE / "route_merge_cli.mjs")], input=json.dumps(data, allow_nan=False),
        text=True, stdout=subprocess.PIPE, check=True,
    )
    return json.loads(result.stdout)


def viewer(meta, template=TEMPLATE):
    shell = Path(template).read_bytes()
    if shell.count(SLOT) != 1:
        raise ValueError("Invalid walk viewer template")
    encoded = json.dumps({"walk": meta}, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    return shell.replace(SLOT, encoded.encode())


def bake(root, data, route, out):
    """Optional physical export with SH rotation and exclusive spatial ownership."""
    from large_train_merge import merge

    # Never overwrite an earlier export or stage into the source library.
    if out.exists() or root.resolve() in out.resolve().parents:
        raise ValueError("Use a new output directory outside the source route")
    blocks = []
    for part, block in zip(route["parts"], data["blocks"], strict=True):
        name = part["id"]
        model = root / "sections" / name / "scene.ply"
        if model.resolve() != model.absolute() or digest(model) != part["ply"]["sha256"]:
            raise ValueError("Mismatched PLY: " + name)
        if not block.get("poses"):
            raise ValueError("Dense archive required for PLY export. Provide --windows.")
        centers = [[row[3] for row in block["poses"][str(n)]] for n in block["core_indices"]]
        blocks.append(dict(id=name, component=0, world_from_block=part["transform"],
                           core_centers=centers, core_indices=block["core_indices"]))
    out.mkdir(parents=True)
    put_json(out / "large_preparation.json", {"blocks": blocks})
    merge(out, root / "sections", out, join=True, verify_writes=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="Route with report.json, geometry/ and sections/")
    p.add_argument("manifest", type=Path, help="Output walk.json in the matching library")
    p.add_argument("--windows", type=Path, help="Original calibrated windows for legacy archives")
    p.add_argument("--ply-out", type=Path, help="Additionally bake an owned component PLY")
    args = p.parse_args()
    if args.manifest.name != "walk.json":
        p.error("Expected walk.json")
    data = inputs(args.root, args.windows)
    meta = assemble(data)
    put_json(args.manifest, meta)
    print(len(meta["parts"]), "blocks,", len(meta["track"]), "camera positions")
    if args.ply_out:
        bake(args.root, data, meta, args.ply_out)


if __name__ == "__main__":
    main()
