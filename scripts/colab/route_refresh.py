"""Upgrade the viewer on a staged route without touching its geometry, scores or movie."""

from __future__ import annotations

import argparse
import copy
import sys
import tempfile
import time
from pathlib import Path

from large_job import copy_checked, digest, put_json, read_json
from route_collect import refresh
from route_finish import SECTION, alternate

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from processing_summary import colab_processing

PAGES = ("viewer.html", "viewer-stream.html")


def file_meta(item):
    if not item.is_file() or item.is_symlink():
        raise ValueError(f"Missing or invalid viewer asset {item}")
    return {"size": item.stat().st_size, "sha256": digest(item)}


def update(block, target, template, *, publish=False):
    """Close the commit window with the manifest last. Repeating a partial run is safe."""
    local = block / "verified.json"
    row = read_json(local)
    if not (block.name == row["id"] == target.name and SECTION.fullmatch(block.name)):
        raise ValueError("Unexpected section identifier")
    if not row.get("reframe"):
        raise ValueError("Only reframed sections can be refreshed")
    out = block / "result"

    def measured(path):
        if file_meta(path) != row["files"][path.name]:
            raise ValueError(f"Input differs from publication {path}")
        return read_json(path)

    info = colab_processing(
        measured(block / "preparation.json"),
        measured(out / "quality.json"),
        measured(block / "timing.json"),
    )
    return _pages(local, out, target, row, info, template, publish)


def update_detail(block, target, template, *, publish=False):
    """Keep an authenticated local recovery copy until both remote pages are committed."""
    current = read_json(block / "verified.json")
    if not (
        block.name == current["id"] == target.name and SECTION.fullmatch(block.name)
    ):
        raise ValueError("Unexpected section identifier")
    if not current.get("reframe") or read_json(target / "verified.json") != current:
        raise ValueError("Mismatched primary section")
    out = block / "detail-presentation"
    if out.is_symlink():
        raise ValueError("Unexpected staging directory")
    local = out / "verified.json"
    detail = target / "detail"
    if not local.exists():
        original = alternate(detail, current)
        if original is None:
            raise ValueError("Missing alternate model")
        for name in PAGES:
            copy_checked(detail / name, out / name)
        put_json(local, original)
    row = read_json(local)
    if not (
        row["id"] == current["id"]
        and row["source_sha256"] == current["source_sha256"]
        and row["current_sha256"] == current["files"]["scene.ply"]["sha256"]
        and row["processing"]["archive"] is True
    ):
        raise ValueError("Mismatched alternate section")
    return _pages(local, out, detail, row, row["processing"], template, publish)


def _pages(local, out, target, row, info, template, publish):
    remote = target / "verified.json"
    published = read_json(remote)
    if info["counts"] != row["processing"]["counts"]:
        raise ValueError(
            "Updating a viewer cannot change evaluation or training counts"
        )
    revised = copy.deepcopy(row)
    revised["processing"] = info
    section = target.parent if target.name == "detail" else target
    directory = section.parent.parent
    if (directory / "report.json").exists():
        raise ValueError("Refresh each viewer before final route assembly")
    with tempfile.TemporaryDirectory(dir=local.parent) as tmp:
        stage = Path(tmp)
        for name in PAGES:
            src = out / name
            # A local replacement is allowed only after the new remote
            # manifest was committed, including after an interrupted copy.
            if file_meta(src) not in (row["files"][name], published["files"][name]):
                raise ValueError(f"Unverified page {src}")
            item = stage / name
            # Temporary file name differs for the stream metadata, but both
            # sources have the same scene header and immutable asset boundary.
            refresh(src, item, info, template)
            revised["files"][name] = file_meta(item)
        if published not in (row, revised):
            raise ValueError("Different publication already exists")
        # Validate all source and destination files before replacing any page.
        pending = []
        for name in PAGES:
            for base in (target, out):
                current = file_meta(base / name)
                if current == revised["files"][name]:
                    continue
                if current != row["files"][name]:
                    raise ValueError(f"Unverified page {base / name}")
                pending.append((stage / name, base / name))
        if publish and (pending or row != revised):
            for src, dest in pending:
                if dest.parent == target:
                    copy_checked(src, dest)
            put_json(remote, revised)
            for src, dest in pending:
                if dest.parent == out:
                    copy_checked(src, dest)
            put_json(local, revised)
        return len(pending)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "output", "template"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--only", nargs="+")
    parser.add_argument("--publish", action="store_true")
    parser.add_argument(
        "--detail",
        action="store_true",
        help="Apply the template to alternate viewers only",
    )
    args = parser.parse_args()
    if read_json(args.work / "source.json") != read_json(args.output / "source.json"):
        raise ValueError("Incorrect output directory")
    for marker in sorted((args.work / "blocks").glob("*/verified.json")):
        block = marker.parent
        if args.only and block.name not in args.only:
            continue
        if not read_json(marker).get("reframe") and not args.only:
            continue
        start = time.monotonic()
        target = args.output / "sections" / block.name
        if (
            args.detail
            and not args.only
            and not (target / "detail/verified.json").is_file()
        ):
            continue
        apply_template = update_detail if args.detail else update
        changed = apply_template(
            block,
            target,
            args.template,
            publish=args.publish,
        )
        print(
            "Published" if args.publish else "Dry run",
            block.name,
            changed,
            "pages",
            round(time.monotonic() - start, 3),
            "s",
            flush=True,
        )


if __name__ == "__main__":
    main()
