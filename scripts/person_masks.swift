// Local Apple Vision detection shared by perspective and dual-fisheye jobs.
// Input triples are the original image, a high-resolution scan and output mask.
import AppKit
import CoreML
import Vision
import ImageIO

let context = CIContext(options: [.useSoftwareRenderer: true])
var args = Array(CommandLine.arguments.dropFirst())
let rectified = args.first == "--rectified"
if rectified { args.removeFirst() }
precondition(!args.isEmpty && args.count.isMultiple(of: 3))
let body = VNDetectHumanRectanglesRequest()
body.upperBodyOnly = false
let torso = VNDetectHumanRectanglesRequest()
torso.upperBodyOnly = true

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
    let image = CIImage(cvPixelBuffer: mask)
    return context.createCGImage(image, from: image.extent, format: .L8,
                                 colorSpace: CGColorSpaceCreateDeviceGray())!
}

for pos in stride(from: 0, to: args.count, by: 3) {
    try autoreleasepool {
        let source = CGImageSourceCreateWithURL(URL(fileURLWithPath: args[pos]) as CFURL, nil)!
        let options: [CFString: Any] = [kCGImageSourceCreateThumbnailFromImageAlways: true,
                                         kCGImageSourceThumbnailMaxPixelSize: 896]
        let image = CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary)!
        let w = image.width, h = image.height
        let canvas = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w,
                               space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGImageAlphaInfo.none.rawValue)!
        let full = CGRect(x: 0, y: 0, width: w, height: h)
        canvas.clear(full)
        if !rectified { canvas.draw(try segmented(image), in: full) }
        canvas.setBlendMode(.lighten)
        let sfm = CGImageSourceCreateWithURL(URL(fileURLWithPath: args[pos+1]) as CFURL, nil)!
        let photo = CGImageSourceCreateImageAtIndex(sfm, 0, nil)!
        let bounds = CGRect(x: 0, y: 0, width: photo.width, height: photo.height)
        var boxes: [(Float, CGRect, Bool)] = []
        func scan(_ tile: CGRect, _ requests: [VNDetectHumanRectanglesRequest],
                  minimum: Float) throws {
            guard let crop = photo.cropping(to: tile) else { return }
            try VNImageRequestHandler(cgImage: crop).perform(requests)
            for detector in requests {
                for person in detector.results ?? [] where person.confidence >= minimum {
                    let b = VNImageRectForNormalizedRect(person.boundingBox, crop.width, crop.height)
                    let box = CGRect(x: tile.minX + b.minX, y: tile.minY + tile.height - b.maxY,
                                     width: b.width, height: b.height)
                    boxes.append((person.confidence, box, detector.upperBodyOnly))
                }
            }
        }
        if rectified {
            // These views have a level horizon. Recover legs foreshortened at
            // the fisheye rim, and figures split across overlapping headings.
            try scan(bounds, [body, torso], minimum: 0.68)
            if !boxes.isEmpty { canvas.draw(try segmented(image, detail: true), in: full) }
        } else {
            #if PERSPECTIVE
            try scan(bounds, [body, torso], minimum: 0.58)
            for ratio in [0.66, 0.34] {
                let side = min(bounds.width, bounds.height) * ratio
                let cols = max(1, Int(ceil((bounds.width-side)/(0.75*side))))
                let rows = max(1, Int(ceil((bounds.height-side)/(0.75*side))))
                for row in 0...rows {
                    for col in 0...cols {
                        let tile = CGRect(x: CGFloat(col)*(bounds.width-side)/CGFloat(cols),
                                          y: CGFloat(row)*(bounds.height-side)/CGFloat(rows),
                                          width: side, height: side).integral.intersection(bounds)
                        let edge = row == rows || col == 0 || col == cols
                        try scan(tile, ratio > 0.5 && edge ? [body, torso] : [body], minimum: 0.58)
                    }
                }
            }
            #else
            for (size, top, count) in [(0.40, 0.40, 5), (0.20, 0.44, 9), (0.40, 0.525, 2)] {
                let side = bounds.width * size
                for i in 0..<count {
                    let tile = CGRect(x: CGFloat(i) * (bounds.width - side) / CGFloat(count-1),
                                      y: bounds.height * top, width: side, height: side).integral
                    try scan(tile, [torso], minimum: 0.61)
                }
            }
            #endif
        }
        func outputRect(_ r: CGRect) -> CGRect {
            let sx = full.width / bounds.width, sy = full.height / bounds.height
            return CGRect(x: sx*r.minX, y: sy*(bounds.height-r.maxY),
                          width: sx*r.width, height: sy*r.height)
        }
        canvas.setFillColor(gray: 1, alpha: 1)
        var accepted: [CGRect] = []
        for (confidence, box, upper) in boxes.sorted(by: { $0.0 > $1.0 }) {
            if rectified {
                if !upper || confidence >= 0.81 {
                    canvas.fill(outputRect(box.insetBy(dx: -0.13 * box.width, dy: -0.06 * box.height)))
                }
                continue
            }
            #if PERSPECTIVE
            // Keep both boxes when a tighter upper-body detection overlaps a full body.
            let clipped = box.minX <= 0.035*bounds.width || box.maxX >= 0.965*bounds.width
                          || box.maxY >= 0.965*bounds.height
            // Large, low-confidence detections clipped by an interior crop
            // frequently cover architecture. The whole-image segmentation
            // still protects genuine people. Keep the auxiliary border pass.
            if upper && (!clipped || confidence < 0.67) { continue }
            if !clipped && box.height > 0.16*bounds.height && confidence < 0.69 { continue }
            let padded = box.insetBy(dx: -0.14 * box.width, dy: -0.07 * box.height)
            canvas.fill(outputRect(padded))
            #else
            if accepted.contains(where: { $0.contains(CGPoint(x: box.midX, y: box.midY)) }) { continue }
            accepted.append(box)
            let width = max(2.8 * box.width, 1.9 * box.height)
            let rect = CGRect(x: box.midX - width/2, y: box.minY - 0.35 * box.height,
                              width: width, height: 2.85 * box.height).integral.intersection(bounds)
            guard let crop = photo.cropping(to: rect) else { continue }
            canvas.draw(try segmented(crop, detail: true), in: outputRect(rect))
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
            canvas.fill(outputRect(box.insetBy(dx: -0.22 * box.width, dy: -0.08 * box.height)))
            #endif
        }
        let dest = CGImageDestinationCreateWithURL(URL(fileURLWithPath: args[pos+2]) as CFURL,
                                                   "public.png" as CFString, 1, nil)!
        CGImageDestinationAddImage(dest, canvas.makeImage()!, nil)
        guard CGImageDestinationFinalize(dest) else { fatalError("failed to write mask") }
    }
}
