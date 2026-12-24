// R2: compact splat data for the viewer's GPU buffers. Positions stay fp32
// (millimeter detail far from the origin); scales, opacity and colors are
// stored as fp16, the rotation as smallest-three in 32 bits (as in .spz),
// the higher SH bands as fp16. The kernel computes in fp32 (CLAUDE.md:
// fp16 only for storage). Per splat: 32 bytes plus 2 per SH value, i.e.
// 32 B at SH 0 (fp32: 56 B) and 122 B at SH 3 (fp32: 236 B).
//
// `unpack` is the CPU mirror of the Metal decoding (splat_preprocess).

import Foundation

public struct PackedSplats: Sendable {
    public static let wordsPerSplat = 8

    /// Eight 32-bit words per splat: position x, y, z (fp32 bits), rotation
    /// (smallest three), log scale x|y, log scale z|logit opacity, dc r|g,
    /// dc b|0 (pairs of fp16, low half first).
    public var core: [UInt32]
    /// SH rest coefficients as fp16 bit patterns, same order as GaussianCloud.shRest.
    public var rest: [UInt16]
    public var count: Int
    public var shDegree: Int

    public var bytes: Int { core.count * 4 + rest.count * 2 }

    @inline(__always) static func half(_ v: Float) -> UInt16 { halfBits(v) }

    @inline(__always) static func pair(_ a: Float, _ b: Float) -> UInt32 {
        UInt32(halfBits(a)) | UInt32(halfBits(b)) << 16
    }

    public init(_ cloud: GaussianCloud) {
        count = cloud.count
        shDegree = cloud.shDegree
        var core = [UInt32](repeating: 0, count: cloud.count * Self.wordsPerSplat)
        for i in 0..<cloud.count {
            let o = i * Self.wordsPerSplat
            for a in 0..<3 { core[o + a] = cloud.positions[i * 3 + a].bitPattern }
            core[o + 3] = SPZ.packSmallestThree(cloud.rotation(i))
            core[o + 4] = Self.pair(cloud.logScales[i * 3], cloud.logScales[i * 3 + 1])
            core[o + 5] = Self.pair(cloud.logScales[i * 3 + 2], cloud.logitOpacities[i])
            core[o + 6] = Self.pair(cloud.shDC[i * 3], cloud.shDC[i * 3 + 1])
            core[o + 7] = Self.pair(cloud.shDC[i * 3 + 2], 0)
        }
        self.core = core
        rest = cloud.shRest.map(halfBits)
    }

    /// Packs `order` out of splats stored one after the other with `stride`
    /// floats each: position, log scale, rotation, logit opacity, SH dc and
    /// rest (SceneTrainer). Bands above `shDegree` are left out.
    init(interleaved p: UnsafePointer<Float>, stride: Int, order: [UInt32], shDegree: Int) {
        let n = order.count, words = Self.wordsPerSplat, values = GaussianCloud.restCoefficients(forDegree: shDegree) * 3
        count = n
        self.shDegree = shDegree
        // Every core takes its own part; the training waits meanwhile.
        nonisolated(unsafe) let p = p
        let parts = LiveSplatCore.chunks(n)
        core = [UInt32](unsafeUninitializedCapacity: n * words) { core, filled in
            nonisolated(unsafe) let core = core
            DispatchQueue.concurrentPerform(iterations: parts.count) { part in
                for i in parts[part] {
                    let s = p + Int(order[i]) * stride, o = i * words
                    for a in 0..<3 { core[o + a] = s[a].bitPattern }
                    core[o + 3] = SPZ.packSmallestThree(SIMD4(s[6], s[7], s[8], s[9]))
                    core[o + 4] = Self.pair(s[3], s[4])
                    core[o + 5] = Self.pair(s[5], s[10])
                    core[o + 6] = Self.pair(s[11], s[12])
                    core[o + 7] = Self.pair(s[13], 0)
                }
            }
            filled = n * words
        }
        rest = [UInt16](unsafeUninitializedCapacity: n * values) { rest, filled in
            nonisolated(unsafe) let rest = rest
            DispatchQueue.concurrentPerform(iterations: parts.count) { part in
                for i in parts[part] {
                    let s = p + Int(order[i]) * stride + 14
                    for k in 0..<values { rest[i * values + k] = halfBits(s[k]) }
                }
            }
            filled = n * values
        }
    }

    /// Center of splat `i`.
    public func position(_ i: Int) -> SIMD3<Float> {
        let o = i * Self.wordsPerSplat
        return SIMD3(Float(bitPattern: core[o]), Float(bitPattern: core[o + 1]), Float(bitPattern: core[o + 2]))
    }

    /// Decoded parameters of splat `i`, as the GPU sees them.
    public func unpack(_ i: Int) -> (position: SIMD3<Float>, logScale: SIMD3<Float>, rotation: SIMD4<Float>,
                                     logitOpacity: Float, dc: SIMD3<Float>) {
        let o = i * Self.wordsPerSplat
        func low(_ w: UInt32) -> Float { floatFromHalf(UInt16(w & 0xFFFF)) }
        func high(_ w: UInt32) -> Float { floatFromHalf(UInt16(w >> 16)) }
        let c = core
        let rotationBytes = withUnsafeBytes(of: c[o + 3].littleEndian) { Array($0) }
        return (SIMD3(Float(bitPattern: c[o]), Float(bitPattern: c[o + 1]), Float(bitPattern: c[o + 2])),
                SIMD3(low(c[o + 4]), high(c[o + 4]), low(c[o + 5])),
                SPZ.unpackSmallestThree(rotationBytes, 0),
                high(c[o + 5]),
                SIMD3(low(c[o + 6]), high(c[o + 6]), low(c[o + 7])))
    }

    /// The cloud the GPU effectively draws (tests, the CPU reference).
    public func unpacked() -> GaussianCloud {
        var cloud = GaussianCloud(count: count, shDegree: shDegree)
        for i in 0..<count {
            let s = unpack(i)
            for a in 0..<3 {
                cloud.positions[i * 3 + a] = s.position[a]
                cloud.logScales[i * 3 + a] = s.logScale[a]
                cloud.shDC[i * 3 + a] = s.dc[a]
            }
            for a in 0..<4 { cloud.rotations[i * 4 + a] = s.rotation[a] }
            cloud.logitOpacities[i] = s.logitOpacity
        }
        cloud.shRest = rest.map(floatFromHalf)
        return cloud
    }
}

/// Everything the renderer needs from a cloud, computed off the main
/// thread: the chunk order (R3) and the packed data (R2). Uploading it is
/// then only a buffer copy.
public struct PreparedSplats: Sendable {
    public var packed: PackedSplats
    public var chunks: SplatChunks
    /// How they fall into their places.
    public var entrance: SplatEntrance

    public init(_ cloud: GaussianCloud) {
        let (ordered, chunks) = SplatChunks.build(cloud)
        self.packed = PackedSplats(ordered)
        self.chunks = chunks
        entrance = SplatEntrance(count: ordered.count) { ordered.positions[$0 * 3 + 1] }
    }

    /// The same straight from the memory of a running training (E89), without
    /// a copy in between.
    init(interleaved p: UnsafePointer<Float>, stride: Int, count: Int, shDegree: Int) {
        let (order, ranges) = SplatChunks.order(count: count) { i in SIMD3(p[i * stride], p[i * stride + 1], p[i * stride + 2]) }
        chunks = SplatChunks(ranges: ranges, position: { i in
            let s = p + Int(order[i]) * stride
            return SIMD3(s[0], s[1], s[2])
        }, reach: { i in
            let s = p + Int(order[i]) * stride
            return 3 * exp(max(s[3], s[4], s[5]))
        })
        let packed = PackedSplats(interleaved: p, stride: stride, order: order, shDegree: shDegree)
        self.packed = packed
        entrance = SplatEntrance(count: count) { packed.position($0).y }
    }

    /// Bytes for `count` splats on their way to the screen: packed twice (the
    /// ones drawn so far and the new ones) and the renderer's working memory.
    static func bytes(count: Int, shDegree: Int) -> UInt64 {
        UInt64(count) * UInt64(2 * (PackedSplats.wordsPerSplat * 4 + GaussianCloud.restCoefficients(forDegree: shDegree) * 6) + 64)
    }

    /// SH degree a view of a running training can afford; nil: none at all.
    static func affordableDegree(count: Int, shDegree: Int, free: UInt64) -> Int? {
        // The training itself still grows.
        let spare: UInt64 = 400 << 20
        return [shDegree, 0].first { bytes(count: count, shDegree: $0) + spare < free }
    }

    /// Some of the centers, enough to find a place for the camera.
    public func outline(_ most: Int = 100_000) -> GaussianCloud {
        let every = max(1, packed.count / max(1, most)), picks = Array(stride(from: 0, to: packed.count, by: every))
        var cloud = GaussianCloud(count: picks.count, shDegree: 0)
        for (i, from) in picks.enumerated() {
            let p = packed.position(from)
            for a in 0..<3 { cloud.positions[i * 3 + a] = p[a] }
        }
        return cloud
    }
}

// IEEE 754 binary16 conversion with round to nearest even; written out so
// it works on every platform (Float16 is missing on macOS x86).
@inline(__always) func halfBits(_ value: Float) -> UInt16 {
    let bits = value.bitPattern
    let sign = UInt16((bits >> 16) & 0x8000)
    let exponent = Int((bits >> 23) & 0xFF)
    var mantissa = bits & 0x7F_FFFF
    if exponent == 0xFF { return sign | 0x7C00 | (mantissa != 0 ? 0x200 : 0) } // inf, nan
    let e = exponent - 127 + 15
    if e >= 0x1F { return sign | 0x7C00 } // overflow to infinity
    if e <= 0 {
        // Subnormal half (or zero).
        guard e >= -10 else { return sign }
        mantissa |= 0x80_0000
        let shift = UInt32(14 - e)
        var half = mantissa >> shift
        let rest = mantissa & ((1 << shift) - 1), halfway = UInt32(1) << (shift - 1)
        if rest > halfway || (rest == halfway && half & 1 == 1) { half += 1 }
        return sign | UInt16(half)
    }
    var half = UInt32(e) << 10 | mantissa >> 13
    let rest = mantissa & 0x1FFF
    if rest > 0x1000 || (rest == 0x1000 && half & 1 == 1) { half += 1 } // may carry into the exponent, which is correct
    return sign | UInt16(half)
}

@inline(__always) func floatFromHalf(_ h: UInt16) -> Float {
    let sign = UInt32(h & 0x8000) << 16
    let exponent = UInt32((h >> 10) & 0x1F)
    var mantissa = UInt32(h & 0x3FF)
    if exponent == 0x1F { return Float(bitPattern: sign | 0x7F80_0000 | mantissa << 13) }
    if exponent == 0 {
        guard mantissa != 0 else { return Float(bitPattern: sign) }
        var e: UInt32 = 127 - 15 + 1
        while mantissa & 0x400 == 0 { mantissa <<= 1; e -= 1 }
        return Float(bitPattern: sign | e << 23 | (mantissa & 0x3FF) << 13)
    }
    return Float(bitPattern: sign | (exponent + 127 - 15) << 23 | mantissa << 13)
}
