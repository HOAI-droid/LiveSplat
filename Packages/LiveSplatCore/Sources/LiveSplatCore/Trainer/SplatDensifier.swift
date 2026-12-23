// Density control for SceneTrainer (E64): removes splats nobody sees and adds
// new ones where the image error pulls hardest on the existing ones.
//
// Works on the trainer's interleaved arrays (layout in SceneTraining.metal).
// Platform independent, tested under Linux.

import Foundation

public struct SplatDensifier: Sendable {
    /// Floats per splat before the higher SH bands.
    public static let baseStride = 14

    public var maxSplats = 1_000_000
    /// Splats below this opacity are removed.
    public var minOpacity: Float = 0.02
    /// Splats larger than this (m) are removed.
    public var maxScale: Float = 0.5
    /// Largest share of new splats per call.
    public var growth: Float = 0.12
    /// Mean center gradient (normalized image units, as 3DGS) that asks for more detail.
    public var gradientThreshold: Float = 0.0002
    /// Below this size (m) a splat is cloned, above it is split in two.
    public var splitScale: Float = 0.01

    public init() {}

    /// For objects seen from close (E77): splits down to `detail` meters, and
    /// asks for less error before it adds splats. Finer settings stay.
    public mutating func refine(to detail: Float) {
        splitScale = min(splitScale, detail)
        growth = max(growth, 0.3)
        gradientThreshold = min(gradientThreshold, 0.0001)
    }

    public struct Result: Sendable {
        /// Old index per new splat; new splats point at their parent.
        public var source: [Int32]
        /// Splats from this index on are new (fresh optimizer state).
        public var firstNew: Int
        public var removed: Int
        public var split: Int
        public var cloned: Int
    }

    /// `gradient(i)`: mean center gradient of splat i, 0 if never seen.
    /// Splits change the parent in place (`params`), children are described by
    /// `children`, `stride` floats each.
    public func plan(params: UnsafeMutablePointer<Float>, count: Int, stride: Int, grow: Bool,
                     gradient: (Int) -> Float, random: inout some RandomNumberGenerator) -> (Result, children: [Float]) {
        var keep = [Int32]()
        keep.reserveCapacity(count)
        var candidates: [(Int32, Float)] = []
        let logit = GaussianCloud.logit(minOpacity), logMax = log(maxScale)
        for i in 0..<count {
            let s = params + i * stride
            let largest = max(s[3], s[4], s[5])
            guard s[10] >= logit, largest <= logMax, s[0].isFinite, s[1].isFinite, s[2].isFinite, s[10].isFinite, largest.isFinite else { continue }
            keep.append(Int32(i))
            if grow {
                let g = gradient(i)
                if g > gradientThreshold { candidates.append((Int32(i), g)) }
            }
        }
        var result = Result(source: keep, firstNew: keep.count, removed: count - keep.count, split: 0, cloned: 0)
        var children: [Float] = []
        let room = min(maxSplats - keep.count, Int(Float(keep.count) * growth) + 1)
        if room > 0, !candidates.isEmpty {
            candidates.sort { $0.1 > $1.1 }
            children.reserveCapacity(min(room, candidates.count) * stride)
            for (index, _) in candidates.prefix(room) {
                let s = params + Int(index) * stride
                let scale = SIMD3(exp(s[3]), exp(s[4]), exp(s[5]))
                let q = SIMD4(s[6], s[7], s[8], s[9])
                let base = children.count
                children.append(contentsOf: UnsafeBufferPointer(start: s, count: stride))
                result.source.append(index)
                if scale.max() > splitScale {
                    // Two halves along the longest axis cover the parent.
                    result.split += 1
                    let axis = scale.x >= scale.y && scale.x >= scale.z ? 0 : (scale.y >= scale.z ? 1 : 2)
                    var local = SIMD3<Float>.zero
                    local[axis] = scale[axis] * 0.75
                    let offset = rotate(local, by: q)
                    for k in 0..<3 {
                        children[base + k] += offset[k]
                        s[k] -= offset[k]
                        let shrink: Float = k == axis ? log(1.7) : log(1.1)
                        children[base + 3 + k] -= shrink
                        s[3 + k] -= shrink
                    }
                } else {
                    // Clone beside the parent; both together are as opaque as before.
                    result.cloned += 1
                    var local = SIMD3<Float>.zero
                    for k in 0..<3 { local[k] = scale[k] * Float.random(in: -1...1, using: &random) }
                    let offset = rotate(local, by: q)
                    for k in 0..<3 { children[base + k] += offset[k] }
                    let alpha = 1 / (1 + exp(-s[10])), half = 1 - (1 - alpha).squareRoot()
                    let value = GaussianCloud.logit(min(max(half, 0.01), 0.99))
                    children[base + 10] = value
                    s[10] = value
                }
            }
        }
        return (result, children)
    }
}

/// Rotates a vector by a unit quaternion (x, y, z, w).
private func rotate(_ v: SIMD3<Float>, by q: SIMD4<Float>) -> SIMD3<Float> {
    let u = SIMD3(q.x, q.y, q.z), t = cross(u, v) * 2
    return v + t * q.w + cross(u, t)
}
