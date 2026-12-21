"""Build white-is-excluded masks for the raw, upright, square X4 lens frames on macOS."""

import argparse
import json
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

# Vision ships its person segmentation model with macOS.
SWIFT = (Path(__file__).resolve().parents[1] / "person_masks.swift").read_text()
SIZE = 800
THUMB = 200


def persistent_regions(gray, masks):
    """Find repeatedly detected, camera-fixed foreground on one physical lens."""
    if len(gray) < 8:
        return []
    template = np.median(gray, axis=0).astype(np.uint8)
    # A person walking past or standing briefly in one place must not leave
    # a permanent hole. Require votes spread over time and stable appearance.
    matches = np.abs(gray.astype(np.int16) - template) <= 26
    votes = matches & (masks > 0)
    required = max(4, round(0.12 * len(gray)))
    quarters = sum(group.any(axis=0) for group in np.array_split(votes, 4))
    recurring = quarters >= 3
    if required == 4:
        # Sparse clips can have just two clusters of detections. Still require
        # the first and last positive observations to span half the clip.
        span = len(votes) - 1 - votes.argmax(axis=0) - votes[::-1].argmax(axis=0)
        recurring |= span >= len(votes) / 2
    supported = (
        (matches.mean(axis=0) >= 2 / 3) & (votes.sum(axis=0) >= required) & recurring
    )
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        supported.astype("uint8")
    )
    regions = []
    for i in range(1, count):
        # Only extend substantial, localized detections. A few speckles or
        # a failed segmentation covering most of a lens are not a template.
        area = stats[i, cv2.CC_STAT_AREA] / template.size
        if 0.01 <= area <= 0.25:
            region = labels == i
            regions.append((region, template[region]))
    return regions


def fill_missed_regions(mask, gray, regions):
    """Use a template only if the foreground is still present in this frame."""
    result = mask.copy()
    for region, template in regions:
        if np.mean(cv2.absdiff(gray[region], template) <= 34) < 2 / 3:
            continue
        # Include the moving outline (hair, clothing) around the stable core.
        outline = cv2.dilate(
            region.astype("uint8"), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        )
        result[
            cv2.resize(outline, mask.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
        ] = 255
    return result


def apply_masks(root, lens, paths):
    """Share the same physical-lens exclusions across feature extraction and training."""
    if not paths:
        return
    sfm = root / "sfm"

    def name(path):
        return f"frame_{int(path.stem):05d}.jpg"

    def read(path, mode=cv2.IMREAD_GRAYSCALE):
        image = cv2.imread(str(path), mode)
        if image is None:
            raise FileNotFoundError(path)
        return image

    def thumb(path):
        return read(sfm / "images" / lens / name(path), cv2.IMREAD_REDUCED_GRAYSCALE_8)

    # This is pre-registration preprocessing. As with SfM, all capture times
    # are eligible here, before splitting registered views for training.
    # Uniformly subsample long sequences so memory stays bounded per lens.
    indices = np.linspace(0, len(paths) - 1, min(len(paths), 96)).round().astype(int)
    frames = np.stack([thumb(paths[i]) for i in indices])
    masks = np.stack(
        [
            cv2.resize(read(paths[i]), (THUMB, THUMB), interpolation=cv2.INTER_NEAREST)
            for i in indices
        ]
    )
    regions = persistent_regions(frames, masks)
    changed = 0
    for path in paths:
        mask = read(path)
        if regions:
            filled = fill_missed_regions(mask, thumb(path), regions)
            if not np.array_equal(mask, filled):
                if not cv2.imwrite(str(path), filled):
                    raise OSError(f"Could not write {path}")
                changed += 1
            mask = filled
        static_path = sfm / "masks" / lens / (name(path) + ".png")
        static = read(static_path)
        static[
            cv2.resize(mask, static.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
        ] = 0
        if not cv2.imwrite(str(static_path), static):
            raise OSError(f"Could not write {static_path}")
    print(
        f"Lens {lens}: {len(regions)} persistent regions, {changed}/{len(paths)} masks extended",
        flush=True,
    )


def make_masks(root, stride):
    cv2.setNumThreads(2)
    records = []
    for lens in ("a", "b"):
        out = root / "moving" / lens
        out.mkdir(parents=True, exist_ok=True)
        for image in sorted(
            (root / "raw" / lens).glob("*.jpg"), key=lambda p: int(p.stem)
        )[::stride]:
            records.append((lens, image, out / (image.stem + ".png")))
    with tempfile.TemporaryDirectory(prefix="x4-person-") as temp:
        temp = Path(temp)
        swift = temp / "segment.swift"
        swift.write_text(SWIFT)
        binary = temp / "segment"
        subprocess.run(["swiftc", "-O", str(swift), "-o", str(binary)], check=True)

        def segment(batch):
            params = []
            for lens, image, dest in batch:
                sfm = root / "sfm/images" / lens / f"frame_{int(image.stem):05d}.jpg"
                params.extend(
                    [
                        image,
                        sfm if sfm.is_file() else image,
                        temp / f"{lens}-{dest.name}",
                    ]
                )
            subprocess.run([str(binary), *params], check=True)
            for lens, image, dest in batch:
                path = temp / f"{lens}-{dest.name}"
                soft = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
                if soft is None:
                    raise FileNotFoundError(path)
                path.unlink()
                soft = cv2.resize(soft, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
                mask = np.uint8(soft > 72) * 255
                mask = cv2.dilate(
                    mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
                )
                if not cv2.imwrite(str(dest), mask):
                    raise OSError(f"Could not write {dest}")
            return len(batch)

        # Stagger lens times to balance the amount of person-dependent work.
        # Keep each Vision process and command line bounded for long captures.
        workers = 3
        batches = [
            records[i : i + 72 * workers : workers]
            for start in range(0, len(records), 72 * workers)
            for i in range(start, min(start + workers, len(records)))
        ]
        done = 0
        with ThreadPoolExecutor(workers) as pool:
            for count in pool.map(segment, batches):
                done += count
                print(f"{done}/{len(records)} masks", flush=True)
        rectified = 0
        if (root / "sfm/calibrated-rig.json").is_file():
            if __package__:
                from .rectified_masks import augment
            else:
                from rectified_masks import augment
            rectified = augment(root, records, temp, binary)
    if (root / "sfm/images").is_dir():
        for lens in ("a", "b"):
            apply_masks(root, lens, [path for side, _, path in records if side == lens])

    report = {}
    for lens, image, mask in records:
        data = cv2.imread(str(mask), 0)
        if data is None:
            raise FileNotFoundError(mask)
        report[f"{lens}/frame_{int(image.stem):05d}.jpg"] = float(np.mean(data > 0))
    (root / "people.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"{rectified} lens images supplemented by rectification", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--stride", type=int, default=1)
    args = parser.parse_args()
    make_masks(args.root, args.stride)
