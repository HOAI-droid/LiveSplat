// Finds people in a photo. On Apple platforms with the system's Vision
// framework, on the device; no model ships with the app.
//
// It runs on the stored photos, not on ARKit's live person segmentation:
// with low priority while scanning (ScanPreparation) or afterwards, so camera
// and tracking come first, older scans work too, and the result is the same
// on the Mac.

import Foundation
#if canImport(Vision)
import CoreVideo
import Vision
#endif

public struct PersonDetector: Sendable {
    public struct Confidence: Sendable {
        public var width: Int
        public var height: Int
        /// 0 = no person, 255 = certain.
        public var values: [UInt8]
        public init(width: Int, height: Int, values: [UInt8]) {
            self.width = width
            self.height = height
            self.values = values
        }
    }

    /// Confidence for an upright photo; its size may differ from the photo's.
    public var detect: @Sendable (ColorImage) throws -> Confidence

    public init(detect: @escaping @Sendable (ColorImage) throws -> Confidence) { self.detect = detect }

    /// People in a sensor image that needs `turns` clockwise quarter turns to
    /// be upright; the detector is much weaker on people lying sideways.
    public func mask(_ image: ColorImage, turns: Int, depth: DepthMap?, cleaning: PersonMask.Cleaning = .init()) throws -> PersonMask {
        let t = ((turns % 4) + 4) % 4
        let upright = image.turned(t), found = try detect(upright)
        guard found.width > 0, found.height > 0, found.values.count == found.width * found.height else { throw DetectorError.noResult }
        var confidence = [UInt8](repeating: 0, count: image.width * image.height)
        for y in 0..<image.height {
            for x in 0..<image.width {
                let (u, v) = ColorImage.turn(x, y, image.width, image.height, t)
                let column = min(found.width - 1, (2 * u + 1) * found.width / (2 * upright.width))
                let row = min(found.height - 1, (2 * v + 1) * found.height / (2 * upright.height))
                confidence[y * image.width + x] = found.values[row * found.width + column]
            }
        }
        return PersonMask(confidence: confidence, width: image.width, height: image.height, depth: depth, cleaning: cleaning)
    }

    public enum DetectorError: Error, CustomStringConvertible {
        case noResult
        public var description: String { "Die Personenerkennung hat kein Ergebnis geliefert." }
    }

    /// The system's detector, nil where there is none.
    public static var system: PersonDetector? {
        #if canImport(Vision)
        return PersonDetector { image in
            var created: CVPixelBuffer?
            CVPixelBufferCreate(nil, image.width, image.height, kCVPixelFormatType_32BGRA,
                                [kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary] as CFDictionary, &created)
            guard let buffer = created else { throw DetectorError.noResult }
            CVPixelBufferLockBaseAddress(buffer, [])
            if let base = CVPixelBufferGetBaseAddress(buffer) {
                let row = CVPixelBufferGetBytesPerRow(buffer)
                for y in 0..<image.height {
                    let p = base.advanced(by: y * row).assumingMemoryBound(to: UInt8.self)
                    for x in 0..<image.width {
                        let o = (y * image.width + x) * 3
                        for c in 0..<3 { p[x * 4 + c] = UInt8(min(max(image.rgb[o + 2 - c], 0), 1) * 255) }
                        p[x * 4 + 3] = 255
                    }
                }
            }
            CVPixelBufferUnlockBaseAddress(buffer, [])

            // A new request per photo: it would smooth over time otherwise,
            // and keyframes are too far apart for that.
            let request = VNGeneratePersonSegmentationRequest()
            request.qualityLevel = .accurate
            request.outputPixelFormat = kCVPixelFormatType_OneComponent8
            try VNImageRequestHandler(cvPixelBuffer: buffer, options: [:]).perform([request])
            guard let result = request.results?.first?.pixelBuffer else { throw DetectorError.noResult }
            CVPixelBufferLockBaseAddress(result, .readOnly)
            defer { CVPixelBufferUnlockBaseAddress(result, .readOnly) }
            let w = CVPixelBufferGetWidth(result), h = CVPixelBufferGetHeight(result), row = CVPixelBufferGetBytesPerRow(result)
            guard let base = CVPixelBufferGetBaseAddress(result) else { throw DetectorError.noResult }
            var values = [UInt8](repeating: 0, count: w * h)
            for y in 0..<h {
                let p = base.advanced(by: y * row).assumingMemoryBound(to: UInt8.self)
                for x in 0..<w { values[y * w + x] = p[x] }
            }
            return Confidence(width: w, height: h, values: values)
        }
        #else
        return nil
        #endif
    }
}
