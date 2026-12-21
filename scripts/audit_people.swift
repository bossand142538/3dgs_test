// Independent pose check. Used only after the scene is chosen, never for fitting.
import Foundation
import Vision
import ImageIO

struct Evidence: Codable {
    let bodies: Int
    let rectangles: Int
    let poses: Int
}

func overlap(_ a: CGRect, _ b: CGRect) -> Bool {
    let shared = a.intersection(b)
    if shared.isNull { return false }
    return shared.width * shared.height > 0.35 * min(a.width*a.height, b.width*b.height)
}

func check(_ path: String) throws -> Evidence {
    let src = CGImageSourceCreateWithURL(URL(fileURLWithPath: path) as CFURL, nil)!
    let opts: [CFString: Any] = [kCGImageSourceCreateThumbnailFromImageAlways: true,
                                  kCGImageSourceThumbnailMaxPixelSize: 960]
    let image = CGImageSourceCreateThumbnailAtIndex(src, 0, opts as CFDictionary)!
    let pose = VNDetectHumanBodyPoseRequest()
    let detector = VNDetectHumanRectanglesRequest()
    detector.upperBodyOnly = false
    let torso = VNDetectHumanRectanglesRequest()
    torso.upperBodyOnly = true
    try VNImageRequestHandler(cgImage: image).perform([pose, detector, torso])
    var boxes = (detector.results ?? []).filter { $0.confidence >= 0.61 }.map { $0.boundingBox }
    for body in torso.results ?? [] where body.confidence >= 0.68 {
        if !boxes.contains(where: { overlap(body.boundingBox, $0) }) {
            boxes.append(body.boundingBox)
        }
    }
    var poses = [CGRect]()
    for person in pose.results ?? [] {
        let points = try person.recognizedPoints(.all)
        let reliable = points.filter { $0.value.confidence > 0.30 }
        guard reliable.count >= 6 else { continue }
        let torso: [VNHumanBodyPoseObservation.JointName] = [.neck, .leftShoulder, .rightShoulder,
                                                            .leftHip, .rightHip, .root]
        guard torso.filter({reliable[$0] != nil}).count >= 2 else { continue }
        let xs = reliable.values.map { $0.location.x }
        let ys = reliable.values.map { $0.location.y }
        let box = CGRect(x: xs.min()!, y: ys.min()!, width: xs.max()!-xs.min()!, height: ys.max()!-ys.min()!)
        if box.height > 0.035 && box.width > 0.008 { poses.append(box) }
    }
    let matched = poses.filter { pose in boxes.contains { overlap(pose, $0) } }.count
    return Evidence(bodies: matched, rectangles: boxes.count, poses: poses.count)
}

for path in CommandLine.arguments.dropFirst() {
    try autoreleasepool {
        let result = try check(path)
        print(String(decoding: try JSONEncoder().encode(result), as: UTF8.self))
    }
}
