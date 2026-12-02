"""Build white-is-excluded masks for the raw, upright, square X4 lens frames on macOS."""

import argparse
import subprocess
import tempfile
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
for pos in stride(from: 0, to: args.count, by: 2) {
    try autoreleasepool {
        let source = CGImageSourceCreateWithURL(URL(fileURLWithPath: args[pos]) as CFURL, nil)!
        let options: [CFString: Any] = [kCGImageSourceCreateThumbnailFromImageAlways: true,
                                        kCGImageSourceThumbnailMaxPixelSize: 896]
        let image = CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary)!
        func segmented(_ input: CGImage) throws -> CGImage {
        let request = VNGeneratePersonSegmentationRequest()
        request.qualityLevel = .accurate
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
        let detector = VNDetectHumanRectanglesRequest()
        detector.upperBodyOnly = true
        try VNImageRequestHandler(cgImage: image).perform([detector])
        for person in detector.results ?? [] where person.confidence >= 0.50 {
            let box = VNImageRectForNormalizedRect(person.boundingBox, w, h)
            let rect = CGRect(x: box.midX - 1.6 * box.width, y: box.minY - 1.55 * box.height,
                              width: 3.2 * box.width, height: 2.95 * box.height)
                       .integral.intersection(full)
            if rect.width <= 8 || rect.height <= 8 || rect.width > full.width * 0.9 { continue }
            let cropRect = CGRect(x: rect.minX, y: full.height - rect.maxY, width: rect.width, height: rect.height)
            guard let crop = image.cropping(to: cropRect) else { continue }
            canvas.draw(try segmented(crop), in: rect)
        }
        let cg = canvas.makeImage()!
        let dest = CGImageDestinationCreateWithURL(URL(fileURLWithPath: args[pos+1]) as CFURL,
                                                  "public.png" as CFString, 1, nil)!
        CGImageDestinationAddImage(dest, cg, nil)
        guard CGImageDestinationFinalize(dest) else { fatalError("failed to write mask") }
    }
}
"""
SIZE = 800


def make_masks(root, stride):
    cv2.setNumThreads(2)
    records = []
    for lens in ("a", "b"):
        out = root / "moving" / lens
        out.mkdir(parents=True, exist_ok=True)
        for image in sorted((root / "raw" / lens).glob("*.jpg"))[::stride]:
            records.append((lens, image, out / (image.stem + ".png")))
    with tempfile.TemporaryDirectory(prefix="x4-person-") as temp:
        temp = Path(temp)
        swift = temp / "segment.swift"
        swift.write_text(SWIFT)
        binary = temp / "segment"
        subprocess.run(["swiftc", "-O", str(swift), "-o", str(binary)], check=True)
        for start in range(0, len(records), 12):
            batch = records[start : start + 12]
            params = []
            for i, (_, image, _) in enumerate(batch):
                params.extend([str(image), str(temp / f"{i}.png")])
            subprocess.run([str(binary), *params], check=True)
            for i, (lens, image, dest) in enumerate(batch):
                soft = cv2.imread(str(temp / f"{i}.png"), cv2.IMREAD_GRAYSCALE)
                soft = cv2.resize(soft, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
                mask = np.uint8(soft > 72) * 255
                mask = cv2.dilate(
                    mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
                )
                cv2.imwrite(str(dest), mask)
            print(f"{start + len(batch)}/{len(records)} masks", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--stride", type=int, default=1)
    args = parser.parse_args()
    make_masks(args.root, args.stride)
