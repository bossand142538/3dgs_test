// Measure the visible person silhouette on a calibrated view. No RGB is written.
import AppKit
import CoreML
import ImageIO
import Vision

let context = CIContext(options: [.useSoftwareRenderer: true])
let args = Array(CommandLine.arguments.dropFirst())
precondition(!args.isEmpty && args.count.isMultiple(of: 2))
for pos in stride(from: 0, to: args.count, by: 2) {
    try autoreleasepool {
        let input = CGImageSourceCreateWithURL(URL(fileURLWithPath: args[pos]) as CFURL, nil)!
        let photo = CGImageSourceCreateImageAtIndex(input, 0, nil)!
        let instances = VNGeneratePersonInstanceMaskRequest()
        let handler = VNImageRequestHandler(cgImage: photo)
        try handler.perform([instances])
        guard let all = instances.results?.first, !all.allInstances.isEmpty else { return }
        let pixels = try all.generateScaledMaskForImage(forInstances: all.allInstances, from: handler)
        let src = CIImage(cvPixelBuffer: pixels)
        let mono = context.createCGImage(src, from: src.extent, format: .L8,
                                        colorSpace: CGColorSpaceCreateDeviceGray())!
        let dest = CGImageDestinationCreateWithURL(URL(fileURLWithPath: args[pos + 1]) as CFURL,
                                                  "public.png" as CFString, 1, nil)!
        CGImageDestinationAddImage(dest, mono, nil)
        guard CGImageDestinationFinalize(dest) else { fatalError("Cannot store person matte") }
    }
}
