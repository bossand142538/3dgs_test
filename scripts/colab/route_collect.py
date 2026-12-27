"""Build an offline library from verified route exports without downloading source PLYs."""

from __future__ import annotations

import argparse
import hashlib
import mmap
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from large_job import digest, put_json, read_json
from route_finish import (
    SECTION,
    alternate,
    intervals,
    movie,
    occupied_seconds,
    summarize,
)
from route_index import _id, write_library, write_route

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from processing_summary import colab_processing, update_viewer

# These files are sufficient even when a Drive route also contains large PLYs and
# calibration archives. Every file used here is checked against its publication hash.
FILES = (
    "viewer.html",
    "preview.mp4",
    "quality.json",
    "preparation.json",
    "timing.json",
    "split.json",
)


def inspect_section(folder):
    row = read_json(folder / "verified.json")
    if (
        folder.is_symlink()
        or folder.name != row["id"]
        or not SECTION.fullmatch(row["id"])
    ):
        raise ValueError(f"Wrong section in {folder}")
    for name in FILES:
        path = folder / name
        meta = row["files"][name]
        if (
            path.is_symlink()
            or not path.is_file()
            or path.stat().st_size != meta["size"]
            or digest(path) != meta["sha256"]
        ):
            raise ValueError(f"Failed publication check for {path}")
    quality = read_json(folder / "quality.json")
    split = read_json(folder / "split.json")
    prep = read_json(folder / "preparation.json")
    timing = read_json(folder / "timing.json")
    if not (
        prep["source_sha256"] == row["source_sha256"]
        and row["scene_sha256"] == quality["scene_sha256"] == split["scene_sha256"]
        and row["metrics"] == quality["metrics"]
        and row["steps"] == quality["steps"] == split["steps"]
        and row["size"] == quality["size"] == split["size"]
        and row["gaussians"] == quality["gaussian_count"]
        and row["core_indices"] == prep["core_indices"]
        and row["core_range"] == prep["core_range"]
        and row["preview_range"] == prep["preview_range"]
        and all(
            split[k] == quality[k]
            for k in (
                "train_views",
                "total_registered_views",
                "scored_views",
                "total_withheld_views",
                "holdout_capture_indices",
            )
        )
        and len(set(split["scored"])) == len(split["scored"]) == split["scored_views"]
        and len(set(split["withheld"]))
        == len(split["withheld"])
        == split["total_withheld_views"]
        and [v["name"] for v in quality["evaluations"]] == split["scored"]
        and set(split["scored"]).issubset(split["withheld"])
    ):
        raise ValueError(f"Inconsistent model or evaluation in {folder}")
    info = colab_processing(prep, quality, timing)
    if info["counts"] != row["processing"]["counts"]:
        raise ValueError(f"Image count mismatch in {folder}")
    return row, info, quality["preview"]["frames"]


def payload_digest(path):
    """The asset and model bytes must be identical after refreshing the metadata."""
    chunk = b'</script><script type="application/octet-stream" class="splat-chunk">'
    with (
        path.open("rb") as file,
        mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as page,
    ):
        marker = page.find(b'id="embedded-scene">')
        start = page.find(b'"assets":', max(0, marker))
        end = page.find(b"</script>", max(0, start))
        # A large PLY is encoded in adjacent script tags. Hash all its blocks,
        # including the final one, without copying the file into Python memory.
        while end >= 0 and page[end : end + len(chunk)] == chunk:
            end = page.find(b"</script>", end + len(chunk))
        if min(marker, start, end) < 0 or not marker < start < end:
            raise ValueError(f"Missing Studio viewer assets in {path}")
        with memoryview(page) as data:
            return hashlib.sha256(data[start:end]).hexdigest()


def refresh(original, out, info, template):
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as scratch:
        temp = Path(scratch) / "viewer.html"
        shutil.copyfile(original, temp)
        update_viewer(temp, info, template=template)
        before = payload_digest(original)
        if payload_digest(temp) != before:
            raise ValueError(f"Viewer data changed in {original}")
        temp.replace(out)
    return {"viewer_sha256": digest(out), "assets_sha256": before}


def collect(root, directory, *, partial=False, template=None, drive_url=None):
    """Finish a verified local copy or mark an incomplete snapshot explicitly."""
    if (
        root.resolve() == directory.resolve()
        or root.resolve() in directory.resolve().parents
    ):
        raise ValueError("Export the library outside the original route")
    source = read_json(root / "source.json")
    final = root / "report.json"
    report = read_json(final) if final.exists() else None
    if not report and not partial:
        raise ValueError("A complete route requires report.json")
    if report and report["source"] != source:
        raise ValueError("Final report is for a different source")
    sections = root / "sections"
    manifests = sorted(sections.glob("*/verified.json"))
    records, previews, copies, clocks, alternatives = [], {}, {}, {}, {}
    for manifest in manifests:
        folder = manifest.parent
        row, info, frames = inspect_section(folder)
        name = row["id"]
        records.append(row)
        previews[name] = folder / "preview.mp4", frames
        clocks[name] = info
        detail = alternate(folder / "detail", row, offline=True)
        if detail:
            alternatives[name] = detail
    records.sort(key=lambda r: (r["core_range"][0], r["preview_range"][0]))
    summary = summarize(source, records, allow_partial=not report)
    if report:
        if report.get("alternatives", {}) != alternatives:
            raise ValueError("Missing or mismatched alternate model")
        if report["sections"] != records:
            raise ValueError(
                "One or more downloaded sections differ from the final report"
            )
        for key, value in summary.items():
            actual = report["summary"][key]
            if key == "stage_seconds":
                actual = {k: v for k, v in actual.items() if k != "assemble_video"}
            if key != "scope" and actual != value:
                raise ValueError(f"Route summary mismatch in {key}")
        summary = report["summary"]
    else:
        summary["active_seconds"] = occupied_seconds(
            span for row in records for span in intervals(row)
        )

    # Keep the standalone pages on Drive independent. Only local library
    # copies know which neighbours have already been downloaded and verified.
    navigation = [
        {"id": row["id"], "detail": row["id"] in alternatives} for row in records
    ]
    for index, row in enumerate(records):
        name = row["id"]
        original = sections / name / "viewer.html"
        out = directory / "sections" / name / "viewer.html"
        row["processing"] = clocks[name]
        nav = {"index": index, "items": navigation}
        copies[name] = refresh(
            original, out, {**clocks[name], "navigation": nav}, template
        )
        copies[name]["source_sha256"] = row["files"]["viewer.html"]["sha256"]
        if name in alternatives:
            other = alternatives[name]
            copies[name]["detail"] = refresh(
                original.parent / "detail/viewer.html",
                out.parent / "detail/viewer.html",
                {**other["processing"], "navigation": nav},
                template,
            )
            copies[name]["detail"]["source_sha256"] = other["files"]["viewer.html"][
                "sha256"
            ]

    display = {
        "source": source,
        "summary": summary,
        "sections": records,
        "alternatives": alternatives,
        "partial": not report,
        "library": True,
        "drive_url": drive_url or (report or {}).get("drive_url"),
    }
    manifest = {"partial": not report, "sections": copies}
    if report:
        local = directory / "preview.mp4"
        # Remux without re-encoding. Different FFmpeg versions can change the
        # container metadata so verify the codec, dimensions and frame count.
        built = movie([previews[r["id"]] for r in records], local)
        remote = summary["movie"]
        keys = ("nb_read_packets", "codec_name", "width", "height")
        if any(built[k] != remote[k] for k in keys):
            raise ValueError("Local movie does not match published stream properties")
        manifest["movie"] = built
        display["video"] = "preview.mp4"
    put_json(directory / "library.json", manifest)
    write_route(directory, display)
    return display


def viewer_template(requested, temporary, here=None):
    """Supply current navigation even when the downloaded viewer predates it."""
    if requested is not None:
        return requested
    here = here or Path(__file__).resolve().parent
    bundled = here / "viewer-template.html"
    if bundled.is_file():
        return bundled
    web = here.parents[1] / "web"
    if (
        (web / "offline.js").is_file()
        and (web / "node_modules").is_dir()
        and shutil.which("node")
    ):
        from build_bundle import build_viewer_template

        template = Path(temporary) / "viewer-template.html"
        build_viewer_template(template)
        return template
    # A Python-only checkout can still reuse a viewer produced by Studio.
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--template",
        type=Path,
        help="Override the bundled or locally built viewer shell",
    )
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--walk", action="store_true",
                        help="Require matching overlap geometry and assemble a continuous route")
    parser.add_argument("--drive-url", action="append", default=[])
    parser.add_argument("routes", nargs="+", type=Path)
    args = parser.parse_args()
    if args.partial and args.walk:
        parser.error("A walk requires complete sections")
    if args.drive_url and len(args.drive_url) != len(args.routes):
        parser.error("Supply one --drive-url per route, or none")
    names = [_id(root.name) for root in args.routes]
    if len(set(names)) != len(names):
        parser.error("Duplicate route names")
    if any(
        (args.output / name).resolve().is_relative_to(root.resolve())
        for name in names
        for root in args.routes
    ):
        parser.error("Export the library outside all original routes")
    clips = []
    with TemporaryDirectory() as temporary:
        template = viewer_template(args.template, temporary)
        for i, (name, root) in enumerate(zip(names, args.routes)):
            report = collect(
                root,
                args.output / name,
                partial=args.partial,
                template=template,
                drive_url=args.drive_url[i] if args.drive_url else None,
            )
            if args.walk:
                from route_walk import assemble, inputs

                put_json(args.output / name / "walk.json", assemble(inputs(root)))
            clips.append({"id": name, "report": report})
            print(
                name,
                "partial" if report["partial"] else "verified",
                len(report["sections"]),
            )
    print(write_library(args.output, clips))


if __name__ == "__main__":
    main()
