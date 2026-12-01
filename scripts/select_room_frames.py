"""Add sharp source frames between the 5 fps COLMAP views."""

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from room_pipeline import ROOM, publish

ROOT = Path("work/room")
ORIGINAL = Path("work/frames")


def decode(path, gray=False):
    photo = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR)
    if photo is None:
        raise OSError(f"Could not decode {path}")
    return photo


def link(source, destination):
    if destination.is_symlink() and destination.resolve() == source.resolve():
        return
    destination.symlink_to(source.resolve())


def panel(path, paths, labels):
    width, height = 470, 264
    page = Image.new("RGB", (width * len(paths) + 18, height + 32), "#222922")
    draw = ImageDraw.Draw(page)
    for index, (file, label) in enumerate(zip(paths, labels, strict=True)):
        x = 6 + index * width
        photo = Image.open(file).convert("RGB")
        page.paste(photo.resize((width - 4, height), Image.Resampling.LANCZOS), (x, 26))
        draw.text((x + 2, 7), label, fill="#eef4ed")
    page.save(ROOM / path, quality=91)


def main():
    originals = sorted(ORIGINAL.glob("frame_*.jpg"))
    source = sorted((ROOT / "decoded").glob("native_*.jpg"))
    if len(originals) < 2 or len(source) < len(originals) * 2:
        raise ValueError("The original and decoded frame sequences are required")
    profiles = []
    sharpness = []
    for index, file in enumerate(source):
        gray = decode(file, gray=True)
        tile_image = cv2.resize(gray, (640, 360), interpolation=cv2.INTER_AREA)
        lap = cv2.Laplacian(tile_image, cv2.CV_32F)
        # Compare several image regions so one high-contrast edge cannot drive the selection.
        strength = [
            np.mean(lap[y:y + 90, x:x + 128] ** 2) / (tile_image[y:y + 90, x:x + 128].var() + 40)
            for y in (0, 90, 180, 270) for x in (0, 128, 256, 384, 512)
        ]
        sharpness.append(float(np.median(strength)))
        profiles.append(cv2.resize(tile_image, (96, 54), interpolation=cv2.INTER_AREA).astype(np.float32))
        if index % 90 == 0:
            publish("frames", "running", "กำลังวัดความคมจากขอบในหลายส่วนของภาพ",
                    current=index + 1, total=len(source))
    registered = []
    for index, file in enumerate(originals):
        gray = decode(file, gray=True)
        target = cv2.resize(cv2.resize(gray, (640, 360), interpolation=cv2.INTER_AREA),
                            (96, 54), interpolation=cv2.INTER_AREA).astype(np.float32)
        expected = round(index * len(source) / len(originals))
        candidates = range(max(expected - 3, 0), min(expected + 10, len(source)))
        registered.append(min(candidates, key=lambda j: np.square(profiles[j] - target).mean()))

    folder = ROOT / "frames"
    folder.mkdir(exist_ok=True)
    for file in originals:
        link(file, folder / file.name)
    holdout = [file.name for file in originals[::12]]
    forbidden = set()
    for index in registered[::12]:
        forbidden.update(range(index - 7, index + 8))
    extras = []
    for i, (left, right) in enumerate(zip(registered, registered[1:])):
        candidates = [j for j in range(left + 2, right - 1) if j not in forbidden]
        if not candidates:
            continue
        index = max(candidates, key=sharpness.__getitem__)
        local = sharpness[max(0, left - 3):min(right + 4, len(source))]
        if sharpness[index] < 0.80 * np.median(local):
            continue
        name = f"{originals[i].stem}_extra.jpg"
        link(source[index], folder / name)
        extras.append({"file": name, "sourceIndex": index, "sharpness": sharpness[index],
                       "candidates": candidates, "previous": originals[i].name})
    if len(extras) < 35:
        raise ValueError(f"Only {len(extras)} useful supplemental frames")
    (ROOT / "additions.txt").write_text("".join(item["file"] + "\n" for item in extras))
    (ROOT / "selection.json").write_text(json.dumps({"originalFrames": len(originals), "sourceFrames": len(source),
        "holdout": holdout, "supplemental": extras}, indent=2) + "\n")
    gallery = []
    for sample in np.linspace(0, len(extras)-1, 5).round().astype(int):
        item = extras[sample]
        weak = min(item["candidates"], key=sharpness.__getitem__)
        label = f"เฟรมที่คัดจากช่วงเดียวกัน · เฟรมต้นฉบับ {item['sourceIndex'] + 1}"
        file = f"frames-{sample:02d}.webp"
        panel(file, [ORIGINAL / item["previous"], source[weak], source[item["sourceIndex"]]],
              ["Existing 5 fps view", f"Candidate  {sharpness[weak]:.3f}", f"Selected  {item['sharpness']:.3f}"])
        gallery.append({"path": file, "label": label})
    publish("frames", "done", "คัดเฟรมจริงที่คมจากช่องว่างระหว่างเฟรมเดิม และเว้นช่วงใกล้เฟรมทดสอบ",
            current=len(source), total=len(source), images=gallery,
            metrics={"เฟรมต้นฉบับ": len(source), "เฟรมที่เลือกเพิ่ม": len(extras), "เฟรมเก็บไว้ทดสอบ": len(holdout)})
    print(f"{len(source)} source frames, {len(extras)} selected", flush=True)


if __name__ == "__main__":
    main()
