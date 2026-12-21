"""Detect distant people in parallel with Vision; combine masks before SfM."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from person_detector import SHA256, detections, detector, regions, tiles


def read_photo(path, rig):
    photo = cv2.imread(str(path), cv2.IMREAD_REDUCED_COLOR_2 if rig else cv2.IMREAD_COLOR)
    if photo is None:
        raise FileNotFoundError(path)
    return photo


def small_box(box, width, height, rig):
    x, y, w, h, score = box
    # Large subjects are already handled by segmentation. A broad rectangle
    # around them would also erase structures in front of the person.
    if not (0.16 < w / max(1, h) < 1.9 and min(w, h) > 3 and x + w * 0.5 > 0 and y + h * 0.5 > 0):
        return False
    if rig:
        return w < 0.075 * width and h < 0.14 * height
    return w < 0.14 * width and h < 0.32 * height


def match(before, after, center, half, search):
    """Local appearance correspondence with bounded displacement."""
    x, y = center
    a, b = half
    h, w = before.shape
    if x - a < 0 or y - b < 0 or x + a > w or y + b > h:
        return None
    left, top = max(0, x - a - search), max(0, y - b - search // 2)
    template = before[y - b : y + b, x - a : x + a]
    target = after[top : y + b + search // 2, left : x + a + search]
    if template.std() < 10:
        return None
    score = cv2.matchTemplate(target, template, cv2.TM_CCOEFF_NORMED)
    _, peak, _, (u, v) = cv2.minMaxLoc(score)
    if peak < 0.76:
        return None
    return (u + a + left, v + b + top), peak


def locate_neighbor(before, after, row):
    """Round-trip check on nearby photos, returning a new box or None."""
    x, y, w, h, score = row
    center = round(x + w / 2), round(y + h / 2)
    half = max(7, round(0.72 * w)), max(7, round(0.66 * h))
    search = round(max(before.shape) * 0.145)
    hit = match(before, after, center, half, search)
    if hit is None:
        return None
    point, quality = hit
    reverse = match(after, before, point, half, search)
    if reverse is None or np.linalg.norm(np.subtract(center, reverse[0])) > max(2, min(w, h) * 0.15):
        return None
    return (point[0] - w / 2, point[1] - h / 2, w, h, score), min(quality, reverse[1])


def agrees(a, b):
    x, y, w, h, _ = a
    u, v, s, t, _ = b
    return (
        abs((x + w / 2) - (u + s / 2)) < 0.55 * max(w, s)
        and abs((y + h / 2) - (v + t / 2)) < 0.55 * max(h, t)
        and 0.3 < w * h / (s * t) < 3.3
    )


def corroborate(frames, boxes, ids):
    """Use two real detections for low scores. Do not chain weak predictions."""
    accepted = [[] for _ in boxes]
    inferred = [[] for _ in boxes]
    gap = max(2, 2.5 * np.median(np.diff(ids))) if len(ids) > 1 else 0
    for i, current in enumerate(boxes):
        for box in current:
            strong = box[-1] >= 0.38
            corroborated = False
            for direction in (-1, 1):
                peer = i + direction
                if not 0 <= peer < len(boxes) or abs(ids[peer] - ids[i]) > gap:
                    continue
                if not strong and not boxes[peer]:
                    continue
                m = locate_neighbor(frames[i], frames[peer], box)
                if m is None:
                    continue
                mapped, quality = m
                matches = [other for other in boxes[peer] if agrees(mapped, other)]
                if matches and max(other[-1] for other in matches) + box[-1] >= 0.52:
                    corroborated = True
                elif strong and quality >= 0.85 and not matches:
                    inferred[peer].append(mapped)
            if strong or corroborated:
                accepted[i].append(box)
    return accepted, inferred


def detect(work, rig):
    start = perf_counter()
    cv2.setNumThreads(1)
    try:
        run, engine = detector()
    except OSError as exc:
        print(exc, flush=True)
        (work / "distant.json").write_text(
            json.dumps(dict(engine="unavailable", reason=str(exc), frames={}))
        )
        return
    records = {}
    for key in ("a", "b") if rig else (".",):
        root = work / "raw" / key if rig else work / "frames"
        paths = sorted(root.glob("*.jpg"))
        if not paths:
            raise ValueError("No decoded photos for person detection")

        def read(path):
            photo = read_photo(path, rig)
            height, width = photo.shape[:2]
            layout = regions(width, height, rig)
            small = cv2.resize(
                photo, (round(width * 0.5), round(height * 0.5)), interpolation=cv2.INTER_AREA
            )
            return tiles(photo, layout), layout, cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (width, height)

        # One overlap frame on each side is sufficient for the two-way check.
        # Bound CPU preprocessing and Metal batches independently of clip length.
        with ThreadPoolExecutor(2) as pool:
            previous = []
            for base in range(0, len(paths), 36):
                end = min(len(paths), base + 36)
                begin = max(0, base - 1)
                samples = previous.copy()
                for offset in range(begin + len(samples), min(len(paths), end + 1), 6):
                    for batch, layout, thumb, (w, h) in pool.map(
                        read, paths[offset : min(offset + 6, end + 1)]
                    ):
                        boxes = [
                            (x / 2, y / 2, bw / 2, bh / 2, prob)
                            for x, y, bw, bh, prob in detections(run(batch), layout)
                            if small_box((x, y, bw, bh, prob), w, h, rig)
                        ]
                        samples.append((thumb, boxes))
                previous = samples[-2:]
                ids = [int(p.stem.split("_")[-1]) for p in paths[begin : end + 1]]
                frames, boxes = zip(*samples, strict=True)
                accepted, extras = corroborate(frames, boxes, ids)
                for index in range(base, end):
                    i = index - begin
                    name = f"frame_{ids[i]:05}.jpg" if rig else paths[index].name
                    height, width = frames[i].shape
                    records[str(Path(key) / name)] = dict(
                        size=(width, height),
                        candidates=len(boxes[i]),
                        confirmed=accepted[i],
                        tracked=extras[i],
                    )
                print(
                    f"{key} {end}/{len(paths)} frames scanned {perf_counter() - start:.1f}s", flush=True
                )
    result = dict(
        engine=engine,
        modelSHA256=SHA256,
        frames=records,
        confirmed=sum(len(r["confirmed"]) for r in records.values()),
        tracked=sum(len(r["tracked"]) for r in records.values()),
    )
    (work / "distant.json").write_text(json.dumps(result, allow_nan=False) + "\n")


def extend(mask, entry):
    w, h = entry["size"]
    sy, sx = mask.shape[0] / h, mask.shape[1] / w
    for x, y, width, height, _ in entry["confirmed"] + entry["tracked"]:
        pad_x = 0.17 * width + 1.25
        pad_y = 0.10 * height + 1.25
        a, b = max(0, int((x - pad_x) * sx)), max(0, int((y - pad_y) * sy))
        c, d = int(np.ceil((x + width + pad_x) * sx)), int(np.ceil((y + height + pad_y) * sy))
        if c > a and d > b:
            mask[b:d, a:c] = 255
    return mask


def merge(work, rig):
    report = json.loads((work / "distant.json").read_text())
    records = report["frames"]
    people = json.loads((work / "people.json").read_text())
    if not records:
        return
    if set(records) != set(people):
        raise ValueError("Mismatched small-person and full-image detections")
    cv2.setNumThreads(1)

    def update(name):
        row = records[name]
        if not row["confirmed"] and not row["tracked"]:
            return name, people[name]
        if rig:
            lens, base = name.split("/")
            index = int(Path(base).stem.split("_")[-1])
            path = work / "moving" / lens / f"{index:04}.png"
        else:
            path = work / "feature-masks" / (name + ".png")
        previous = cv2.imread(str(path), 0)
        if previous is None:
            raise FileNotFoundError(path)
        result = extend(previous.copy() if rig else 255 - previous, row)
        if not cv2.imwrite(str(path), result if rig else 255 - result):
            raise OSError(path)
        if rig:
            sfm = work / "sfm/masks" / (name + ".png")
            valid = cv2.imread(str(sfm), 0)
            if valid is None:
                raise FileNotFoundError(sfm)
            valid[cv2.resize(result, valid.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0] = 0
            if not cv2.imwrite(str(sfm), valid):
                raise OSError(sfm)
        return name, float(np.mean(result > 0))

    with ThreadPoolExecutor(4) as pool:
        revised = dict(pool.map(update, records))
    report.update(
        extendedViews=sum(revised[n] > people[n] for n in people),
        meanAdditionalArea=float(np.mean([revised[n] - people[n] for n in people])),
    )
    (work / "distant.json").write_text(json.dumps(report, allow_nan=False) + "\n")
    (work / "people.json").write_text(json.dumps(revised, indent=2) + "\n")
    print({k: v for k, v in report.items() if k != "frames"}, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path)
    cli.add_argument("--rig", action="store_true")
    cli.add_argument("--merge", action="store_true")
    options = cli.parse_args()
    (merge if options.merge else detect)(options.work, options.rig)
