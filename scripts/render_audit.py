"""Measure human detections on like-for-like calibrated source and model views."""

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pycolmap
from PIL import Image, ImageOps
from x4.render_flight import render_thumbnails
from x4.stereo_seeds import capture


def audit_views(images, split, people):
    # Include every scored view and the most obscured exposure in each
    # interval. Both forward and rear lenses are eligible on the X4.
    names = set(split["scored"])
    groups = {}
    for name in images:
        parent = Path(name).parent.as_posix()
        if parent in (".", "a_mid", "b_mid"):
            groups.setdefault(parent, []).append(name)
    for parent, rows in groups.items():

        def coverage(n, parent=parent):
            key = f"{parent[0]}/{Path(n).name}" if parent != "." else n
            return people.get(key, 0)

        rows = sorted(rows, key=capture)
        for chunk in np.array_split(rows, min(12, len(rows))):
            names.add(str(max(chunk, key=coverage)))
        if rows:
            names.update(sorted(rows, key=coverage, reverse=True)[:6])
    return sorted(names)


def scan_tiles(paths, evidence):
    """Check smaller subjects too, with identical sampling on both sides."""
    import cv2
    from person_detector import detections, detector, regions, tiles

    run, engine = detector()
    for path, row in zip(paths, evidence, strict=True):
        image = cv2.imread(str(path))
        if image is None:
            raise FileNotFoundError(path)
        h, w = image.shape[:2]
        factor = 960 / max(w, h)
        w, h = round(w * factor), round(h * factor)
        photo = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
        if w == h:
            layout = [(x, h // 4, w // 2) for x in (0, w // 4, w // 2)]
        else:
            layout = regions(w, h, False)
        candidates = detections(run(tiles(photo, layout)), layout, threshold=0.25)
        row["tilePeople"] = sum(score >= 0.55 for *_, score in candidates)
        row["tilePeak"] = max((score for *_, score in candidates), default=None)
    return engine


def run_audit(work, checkpoint, output):
    data = work / "colmap"
    scene = pycolmap.Reconstruction(data / "sparse")
    images = {im.name: im for im in scene.images.values()}
    split = work / ("detail" if (work / "detail/split.json").exists() else "training") / "split.json"
    saved = json.loads(split.read_text())
    people = json.loads((work / "people.json").read_text())
    names = audit_views(images, saved, people)
    views = [images[n] for n in names]
    spec = work / "display.json"
    display = json.loads(spec.read_text())["settings"] if spec.is_file() else None
    with TemporaryDirectory(dir=work, prefix="checks-") as directory:
        temp = Path(directory)
        detector = temp / "audit"
        subprocess.run(
            ["swiftc", "-O", Path(__file__).with_name("audit_people.swift"), "-o", detector], check=True
        )
        paths = []
        sheet = Image.new("RGB", (4 * 288, ((len(views) + 3) // 4) * 216), "#181b20")
        thumbnails = render_thumbnails(checkpoint, scene, views, side=960, display=display)
        for i, photo in enumerate(thumbnails):
            path = temp / f"view-{i}.png"
            photo.save(path, compress_level=1)
            paths.extend([data / "images" / names[i], path])
            sheet.paste(
                ImageOps.pad(photo, (288, 216), color="#181b20"), ((i % 4) * 288, (i // 4) * 216)
            )
        if len(paths) != 2 * len(views):
            raise ValueError("Incomplete render audit")

        def scan(batch):
            lines = subprocess.check_output([detector, *batch], text=True).splitlines()
            if len(lines) != len(batch):
                raise ValueError("Incomplete human detection report")
            return [json.loads(line) for line in lines]

        with ThreadPoolExecutor(2) as pool:
            evidence = [
                item
                for batch in pool.map(scan, [paths[i : i + 24] for i in range(0, len(paths), 24)])
                for item in batch
            ]
        report = work / "distant.json"
        engine = None
        if report.exists() and json.loads(report.read_text())["engine"] != "unavailable":
            engine = scan_tiles(paths, evidence)
    rows = [
        dict(name=n, heldOut=n in saved["withheld"], source=src, rendered=rendered)
        for n, src, rendered in zip(names, evidence[::2], evidence[1::2], strict=True)
    ]

    def summary(label):
        keys = ["bodies", "poses", "rectangles"]
        if engine:
            keys.append("tilePeople")
        return {key: sum(r[label][key] > 0 for r in rows) for key in keys}

    result = dict(
        views=len(names),
        sourceViewsWith=summary("source"),
        renderedViewsWith=summary("rendered"),
        tileEngine=engine,
        rule="Flag a 6-joint pose with an overlapping human rectangle, or a tiled YOLOX detection of at least 0.55. False positives, missed detections and partial silhouettes remain possible.",
        flagged=[
            r["name"]
            for r in rows
            if r["rendered"]["bodies"] > 0 or r["rendered"].get("tilePeople", 0) > 0
        ],
        observations=rows,
    )
    sheet.save(output.with_suffix(".jpg"), quality=94, subsampling=0)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "observations"}), flush=True)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "checkpoint", "output"):
        cli.add_argument("--" + key, required=True, type=Path)
    run_audit(**vars(cli.parse_args()))
