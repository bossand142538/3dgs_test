"""Build white-is-excluded masks for the raw, upright, square X4 lens frames on macOS."""

import argparse
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

# Vision ships its person segmentation model with macOS.
SWIFT = r"""
import AppKit
import CoreML
import Vision
import ImageIO

let context = CIContext(options: [.useSoftwareRenderer: true])
let args = Array(CommandLine.arguments.dropFirst())
let detector = VNDetectHumanRectanglesRequest()
detector.upperBodyOnly = true
for pos in stride(from: 0, to: args.count, by: 3) {
    try autoreleasepool {
        let source = CGImageSourceCreateWithURL(URL(fileURLWithPath: args[pos]) as CFURL, nil)!
        let options: [CFString: Any] = [kCGImageSourceCreateThumbnailFromImageAlways: true,
                                        kCGImageSourceThumbnailMaxPixelSize: 896]
        let image = CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary)!
        func segmented(_ input: CGImage, detail: Bool = false) throws -> CGImage {
        let request = VNGeneratePersonSegmentationRequest()
        request.qualityLevel = detail ? .balanced : .accurate
        request.outputPixelFormat = kCVPixelFormatType_OneComponent8
        if #available(macOS 14.0, *) {
            let devices = try request.supportedComputeStageDevices
            for (stage, options) in devices {
                if let device = options.first(where: { if case .neuralEngine = $0 { return true }; return false }) {
                    request.setComputeDevice(device, for: stage)
                } else if let cpu = options.first(where: { if case .cpu = $0 { return true }; return false }) {
                    request.setComputeDevice(cpu, for: stage)
                }
            }
        }
        try VNImageRequestHandler(cgImage: input).perform([request])
        guard let mask = request.results?.first?.pixelBuffer else { fatalError("Vision produced no mask") }
        let maskImage = CIImage(cvPixelBuffer: mask)
        let cg = context.createCGImage(maskImage, from: maskImage.extent,
                                       format: .L8, colorSpace: CGColorSpaceCreateDeviceGray())!
        return cg
        }

        let w = image.width, h = image.height
        let canvas = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w,
                               space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGImageAlphaInfo.none.rawValue)!
        let full = CGRect(x: 0, y: 0, width: w, height: h)
        canvas.draw(try segmented(image), in: full)
        canvas.setBlendMode(.lighten)
        // Smaller people disappear at full-lens scale. Sweep overlapping
        // horizon tiles on the SfM image and segment each detection once.
        let sfm = CGImageSourceCreateWithURL(URL(fileURLWithPath: args[pos+1]) as CFURL, nil)!
        let photo = CGImageSourceCreateImageAtIndex(sfm, 0, nil)!
        let bounds = CGRect(x: 0, y: 0, width: photo.width, height: photo.height)
        let scale = CGFloat(w) / bounds.width
        var boxes: [(Float, CGRect)] = []
        func detect(_ size: CGFloat, top: CGFloat, count: Int) throws {
            let side = bounds.width * size
            for i in 0..<count {
                let tile = CGRect(x: CGFloat(i) * (bounds.width - side) / CGFloat(count-1),
                                  y: bounds.height * top, width: side, height: side).integral
                guard let crop = photo.cropping(to: tile) else { continue }
                try VNImageRequestHandler(cgImage: crop).perform([detector])
                for person in detector.results ?? [] where person.confidence >= 0.61 {
                    let b = VNImageRectForNormalizedRect(person.boundingBox, crop.width, crop.height)
                    let box = CGRect(x: tile.minX + b.minX, y: tile.minY + tile.height - b.maxY,
                                     width: b.width, height: b.height)
                    boxes.append((person.confidence, box))
                }
            }
        }
        try detect(0.40, top: 0.40, count: 5)  // near
        try detect(0.20, top: 0.44, count: 9)  // distant
        try detect(0.40, top: 0.525, count: 2) // foreshortened lens edges
        func outputRect(_ r: CGRect) -> CGRect {
            CGRect(x: scale*r.minX, y: scale*(bounds.height-r.maxY),
                   width: scale*r.width, height: scale*r.height)
        }
        canvas.setFillColor(gray: 1, alpha: 1)
        var accepted: [CGRect] = []
        for (_, box) in boxes.sorted(by: { $0.0 > $1.0 }) {
            if accepted.contains(where: { $0.contains(CGPoint(x: box.midX, y: box.midY)) }) { continue }
            accepted.append(box)
            let width = max(2.8 * box.width, 1.9 * box.height)
            let rect = CGRect(x: box.midX - width/2, y: box.minY - 0.35 * box.height,
                              width: width, height: 2.85 * box.height).integral.intersection(bounds)
            guard let crop = photo.cropping(to: rect) else { continue }
            canvas.draw(try segmented(crop, detail: true), in: outputRect(rect))
            // Legs near the edge of a fisheye lens can extend past the torso crop.
            // Union a second, wider segmentation without erasing the first mask.
            if abs(box.midX - bounds.midX) > bounds.width * 0.25,
               box.height >= bounds.height * 0.05, width < 2.7 * box.height {
                let wide = CGRect(x: box.midX - 1.35 * box.height,
                                  y: box.minY - 0.35 * box.height,
                                  width: 2.7 * box.height, height: 2.85 * box.height)
                           .integral.intersection(bounds)
                if let detail = photo.cropping(to: wide) {
                    canvas.draw(try segmented(detail, detail: true), in: outputRect(wide))
                }
            }
            // Protect the detected head and torso even when segmentation
            // omits clothes or a seated person's back.
            canvas.fill(outputRect(box.insetBy(dx: -0.22 * box.width, dy: -0.08 * box.height)))
        }
        let cg = canvas.makeImage()!
        let dest = CGImageDestinationCreateWithURL(URL(fileURLWithPath: args[pos+2]) as CFURL,
                                                  "public.png" as CFString, 1, nil)!
        CGImageDestinationAddImage(dest, cg, nil)
        guard CGImageDestinationFinalize(dest) else { fatalError("failed to write mask") }
    }
}
"""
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
    if (root / "sfm/images").is_dir():
        for lens in ("a", "b"):
            apply_masks(root, lens, [path for side, _, path in records if side == lens])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--stride", type=int, default=1)
    args = parser.parse_args()
    make_masks(args.root, args.stride)
