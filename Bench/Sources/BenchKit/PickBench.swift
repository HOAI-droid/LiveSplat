// Measuring tool (M8): accuracy and time of SplatPicker on the synthetic
// room, where the true surface under every pixel is known.

import Foundation
import LiveSplatCore

public enum PickBench {
    public struct Result: Sendable {
        public var splats: Int
        public var picks: Int
        public var misses: Int
        /// Absolute errors of the hit distance along the ray, meters.
        public var errors: [Float]
        public var milliseconds: [Double]

        public func markdown() -> String {
            let e = errors.sorted(), t = milliseconds.sorted()
            func q(_ a: [Float], _ p: Double) -> Float { a.isEmpty ? .nan : a[min(a.count - 1, Int(p * Double(a.count - 1)))] }
            func qt(_ p: Double) -> Double { t.isEmpty ? .nan : t[min(t.count - 1, Int(p * Double(t.count - 1)))] }
            return """
            | Splats | Antippen | ohne Treffer | Fehler Median | Fehler 95 % | Zeit Median | Zeit max |
            | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
            | \(splats) | \(picks) | \(misses) | \(String(format: "%.1f mm", q(e, 0.5) * 1000)) | \(String(format: "%.1f mm", q(e, 0.95) * 1000)) | \(String(format: "%.1f ms", qt(0.5))) | \(String(format: "%.1f ms", t.last ?? .nan)) |
            """
        }
    }

    /// Picks `count` pixels spread over the held-out views of `frames`.
    public static func run(cloud: GaussianCloud, frames: [InstantBench.Frame], holdoutEvery: Int, count: Int = 200) -> Result {
        let views = stride(from: holdoutEvery - 1, to: frames.count, by: holdoutEvery).map { frames[$0] }
        var errors: [Float] = [], times: [Double] = [], misses = 0
        var rng: UInt64 = 7
        func next() -> Float {
            rng = rng &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            return Float(rng >> 40) / Float(1 << 24)
        }
        let clock = ContinuousClock()
        for n in 0..<count {
            let frame = views[n % views.count]
            let k = frame.intrinsics.scaled(toWidth: frame.color.width, height: frame.color.height)
            let camera = RenderCamera(pose: frame.pose, intrinsics: k, near: 0.05)
            // Stay off the outermost 5 % where the room may be uncovered.
            let pixel = SIMD2(Float(k.width) * (0.05 + 0.9 * next()), Float(k.height) * (0.05 + 0.9 * next()))
            let start = clock.now
            let hit = SplatPicker.pick(cloud, camera: camera, pixel: pixel)
            let d = start.duration(to: clock.now)
            times.append(Double(d.components.seconds) * 1000 + Double(d.components.attoseconds) / 1e15)
            let (origin, direction) = SplatPicker.ray(camera: camera, pixel: pixel)
            guard let truth = SyntheticRoom.hit(origin: origin, direction: direction)?.0 else { continue }
            guard let hit else { misses += 1; continue }
            errors.append(abs(hit.distance - truth))
        }
        return Result(splats: cloud.count, picks: count, misses: misses, errors: errors, milliseconds: times)
    }
}
