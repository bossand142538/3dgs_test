"""Build perspective masks and transform them through the actual COLMAP cameras."""

import argparse
import json
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from temporal_masks import tracked_regions, with_neighbors


def protect_clipped_foreground(mask):
    """Complete truncated silhouettes at a lower corner, e.g. an isolated shoulder."""
    h, w = mask.shape
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    output = mask.copy()
    for x, y, width, height, area in stats[1:count]:
        if (
            y + height < h - 2
            or min(x, w - x - width) > 0.045 * w
            or width < 0.065 * w
            or width > 0.27 * w
            or width < 1.35 * height
            or area < 0.002 * w * h
        ):
            continue
        # Bound extrapolation and leave the rest of the frame intact.
        reach = int(min(0.22 * h, 0.85 * width))
        left = max(0, x - width // 3)
        right = min(w, x + width + width // 3)
        output[max(0, y - reach) : h, left:right] = 255
    return output


def segment(work):
    start = time.monotonic()
    cv2.setNumThreads(1)
    photos = sorted((work / "frames").glob("frame_*.jpg"))
    target = work / "feature-masks"
    target.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="human-masks-") as d:
        binary = Path(d) / "mask"
        subprocess.run(
            [
                "swiftc",
                "-O",
                "-D",
                "PERSPECTIVE",
                Path(__file__).with_name("person_masks.swift"),
                "-o",
                binary,
            ],
            check=True,
        )

        def batch(frames):
            output = [Path(d) / (p.name + ".png") for p in frames]
            args = [(im, im, f) for im, f in zip(frames, output, strict=True)]
            subprocess.run([binary, *(k for triplet in args for k in triplet)], check=True)
            rows = []
            for path, photo in zip(output, frames, strict=True):
                mask = cv2.imread(str(path), 0)
                if mask is None:
                    raise FileNotFoundError(path)
                people = np.uint8(mask > 64) * 255
                people = cv2.dilate(people, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
                rows.append(protect_clipped_foreground(people))
                path.unlink()
            return rows

        masks = []
        with ThreadPoolExecutor(max_workers=3) as pool:
            for results in pool.map(batch, [photos[i : i + 24] for i in range(0, len(photos), 24)]):
                masks.extend(results)
                print(
                    f"{len(masks)}/{len(photos)} person masks {time.monotonic() - start:.1f}s",
                    flush=True,
                )

    from silhouette_review import review_masks
    from source_clock import capture_times

    sample_path = work / "sampling.json"
    sample = json.loads(sample_path.read_text()) if sample_path.is_file() else {}
    clock = capture_times(sample) if sample.get("clock") == "decoded" else {}
    seconds = [clock.get(int(p.stem.split("_")[-1])) for p in photos]
    training_only = {}
    review_masks(
        work, photos, masks, times=seconds if None not in seconds else None,
        training_only=training_only,
    )
    # Keep the original keypoint filter. A broad extra mask can remove static
    # constraints in difficult scenes and force a much slower camera solve.
    extra = work / "partial-masks"
    if training_only:
        extra.mkdir(exist_ok=True)

    def thumbnail(index):
        frame = cv2.imread(str(photos[index]), cv2.IMREAD_REDUCED_GRAYSCALE_4)
        if frame is None:
            raise FileNotFoundError(photos[index])
        return cv2.resize(frame, masks[index].shape[::-1], interpolation=cv2.INTER_LINEAR)

    times = [int(p.stem.split("_")[-1]) for p in photos]
    max_gap = max(2, np.median(np.diff(times)) * 2.5)
    report = {}
    with ThreadPoolExecutor(5) as pool:
        # Use compact thumbnails for tracking. Limit peak memory on long clips.
        for start_at in range(0, len(photos), 48):
            begin, end = max(0, start_at - 1), min(len(photos), start_at + 49)
            images = list(pool.map(thumbnail, range(begin, end)))
            original = masks[begin:end]

            def save(i, images=images, original=original, begin=begin, end=end):
                photo = photos[i]
                with Image.open(photo) as image:
                    size = image.size
                tracked = with_neighbors(images, original, i - begin, times[begin:end], max_gap)
                valid = cv2.resize(255 - tracked, size, interpolation=cv2.INTER_NEAREST)
                if not cv2.imwrite(str(target / (photo.name + ".png")), valid):
                    raise OSError(f"Cannot write mask {photo.name}")
                if training_only:
                    clipped = training_only.get(i)
                    for j in (i - 1, i + 1):
                        if j not in training_only or abs(seconds[j] - seconds[i]) > 0.50:
                            continue
                        if abs(times[j] - times[i]) > max_gap:
                            continue
                        neighbor = tracked_regions(
                            images[j - begin], images[i - begin], training_only[j]
                        )
                        clipped = neighbor if clipped is None else (clipped | neighbor)
                    if clipped is not None and np.any(clipped & ~tracked):
                        remove = cv2.resize(clipped, size, interpolation=cv2.INTER_NEAREST)
                        if not cv2.imwrite(str(extra / (photo.name + ".png")), remove):
                            raise OSError(f"Cannot write edge mask {photo.name}")
                return photo.name, float(np.mean(tracked > 0))

            report.update(pool.map(save, range(start_at, min(start_at + 48, len(photos)))))
    (work / "people.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        f"{sum(p > 0 for p in report.values())} masked, mean area {np.mean(list(report.values())):.4f}"
    )


def undistort_map(camera, target):
    """Map target pixel centers to distorted frame coordinates on the source lens."""
    w, h = target.width, target.height
    mx = np.empty((h, w, 2), "f4")
    for i in range(0, h, 96):
        y, x = np.mgrid[i : min(i + 96, h), :w]
        uv = np.stack((x, y), -1).reshape(-1, 2) + 0.5
        rays = target.cam_from_img(uv)
        xyz = np.column_stack([rays, np.ones(len(rays))])
        src = camera.img_from_cam(xyz)
        mx[i : i + 96] = (src - 0.5).reshape(-1, w, 2)
    return mx


def training_validity(work, name):
    """Only subtract extra exclusions. The full mask includes distant detections."""
    path = work / "feature-masks" / (name + ".png")
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(path)
    partial = work / "partial-masks" / path.name
    if partial.exists():
        added = cv2.imread(str(partial), cv2.IMREAD_GRAYSCALE)
        if added is None or added.shape != mask.shape:
            raise ValueError(f"Invalid training-only mask for {name}")
        mask[added > 0] = 0
    return mask


def undistort(work):
    # Keep PyTorch and COLMAP OpenMP runtimes in separate processes.
    import pycolmap

    cv2.setNumThreads(1)
    src = pycolmap.Reconstruction(work / (work / "sparse-model.txt").read_text().strip())
    model = pycolmap.Reconstruction(work / "colmap/sparse")
    out = work / "colmap/masks"
    out.mkdir(parents=True, exist_ok=True)
    ids = {im.name: im.camera_id for im in src.images.values()}

    @lru_cache(maxsize=4)
    def mapping(cid, mid):
        return undistort_map(src.cameras[cid], model.cameras[mid])

    def process(im):
        mask = training_validity(work, im.name)
        uv = mapping(ids[im.name], im.camera_id)
        good = cv2.remap(mask, uv, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        if not cv2.imwrite(str(out / (im.name + ".png")), np.uint8(good >= 254) * 255):
            raise OSError(f"Cannot store mask {im.name}")

    for pair in {(ids[im.name], im.camera_id) for im in model.images.values()}:
        mapping(*pair)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(process, model.images.values()))
    print("Mapped", len(model.images), "masks")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path)
    cli.add_argument("--undistort", action="store_true")
    args = cli.parse_args()
    (undistort if args.undistort else segment)(args.work)
