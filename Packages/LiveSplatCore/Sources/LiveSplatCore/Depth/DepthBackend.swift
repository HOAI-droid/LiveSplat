// Chooses how the live path upsamples depth: on the GPU when the Metal
// kernel matches the CPU reference on a small test scene, otherwise on the
// CPU. The check runs once per scan start (about a millisecond on the GPU).

import Foundation

public struct DepthBackend: Sendable {
    public typealias Upsample = @Sendable (DepthMap, ConfidenceMap?, GrayImage) -> DenseDepth

    public var name: String
    /// Why the GPU is not used, if it is not.
    public var note: String?
    public var upsample: Upsample

    public static func cpu(parameters: DepthUpsampler.Parameters, note: String? = nil) -> DepthBackend {
        var upsampler = DepthUpsampler()
        upsampler.parameters = parameters
        let u = upsampler
        return DepthBackend(name: "CPU", note: note) { depth, confidence, guide in
            u.upsample(depth: depth, confidence: confidence, guide: guide)
        }
    }

    /// GPU if available and consistent with the CPU, else CPU.
    public static func best(parameters: DepthUpsampler.Parameters) -> DepthBackend {
        #if canImport(Metal)
        do {
            let gpu = try MetalDepthUpsampler(parameters: parameters)
            let deviation = try selfCheck(gpu, parameters: parameters)
            guard deviation <= 0.002 else {
                return cpu(parameters: parameters, note: String(format: "GPU weicht ab (%.2f %% der Pixel)", deviation * 100))
            }
            let box = LockedUpsampler(gpu)
            return DepthBackend(name: "GPU", note: nil) { depth, confidence, guide in
                box.upsample(depth: depth, confidence: confidence, guide: guide)
                    ?? DepthUpsampler(parameters: parameters).upsample(depth: depth, confidence: confidence, guide: guide)
            }
        } catch {
            return cpu(parameters: parameters, note: "GPU nicht verfügbar: \(error)")
        }
        #else
        return cpu(parameters: parameters, note: "kein Metal")
        #endif
    }

    /// Test scene: a slanted plane with a step edge and a confidence hole.
    public static func testScene() -> (depth: DepthMap, confidence: ConfidenceMap, guide: GrayImage) {
        let lw = 32, lh = 24, scale = 4
        var meters = [Float](repeating: 0, count: lw * lh)
        var confidence = [UInt8](repeating: 2, count: lw * lh)
        for y in 0..<lh {
            for x in 0..<lw {
                meters[y * lw + x] = x < lw / 2 ? 1 + 0.01 * Float(y) : 2.5 + 0.02 * Float(x)
                if (10..<13).contains(x) && (8..<11).contains(y) { confidence[y * lw + x] = 0 }
            }
        }
        let w = lw * scale, h = lh * scale
        var guide = [Float](repeating: 0, count: w * h)
        for y in 0..<h {
            for x in 0..<w { guide[y * w + x] = x < w / 2 ? 0.2 + 0.001 * Float(y) : 0.8 - 0.002 * Float(x % 17) }
        }
        return (DepthMap(width: lw, height: lh, meters: meters), ConfidenceMap(width: lw, height: lh, values: confidence),
                GrayImage(width: w, height: h, values: guide))
    }

    /// Share of pixels where two results differ by more than 1 mm (or in validity).
    public static func difference(_ a: DenseDepth, _ b: DenseDepth) -> Float {
        guard a.meters.count == b.meters.count, !a.meters.isEmpty else { return 1 }
        var bad = 0
        for (x, y) in zip(a.meters, b.meters) {
            let validA = x > 0 && x.isFinite, validB = y > 0 && y.isFinite
            if validA != validB || (validA && abs(x - y) > 0.001) { bad += 1 }
        }
        return Float(bad) / Float(a.meters.count)
    }

    #if canImport(Metal)
    static func selfCheck(_ gpu: MetalDepthUpsampler, parameters: DepthUpsampler.Parameters) throws -> Float {
        let scene = testScene()
        let fromGPU = try gpu.upsample(depth: scene.depth, confidence: scene.confidence, guide: scene.guide)
        let fromCPU = DepthUpsampler(parameters: parameters).upsample(depth: scene.depth, confidence: scene.confidence, guide: scene.guide)
        return difference(fromGPU, fromCPU)
    }

    /// The Metal upsampler is a class without Sendable; one call at a time.
    final class LockedUpsampler: @unchecked Sendable {
        private let gpu: MetalDepthUpsampler
        private let lock = NSLock()
        init(_ gpu: MetalDepthUpsampler) { self.gpu = gpu }
        func upsample(depth: DepthMap, confidence: ConfidenceMap?, guide: GrayImage) -> DenseDepth? {
            lock.lock()
            defer { lock.unlock() }
            return try? gpu.upsample(depth: depth, confidence: confidence, guide: guide)
        }
    }
    #endif
}
