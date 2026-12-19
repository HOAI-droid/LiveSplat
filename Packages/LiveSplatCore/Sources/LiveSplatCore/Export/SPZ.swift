// Reads and writes Niantic's .spz format (github.com/nianticlabs/spz, MIT), checked
// against the reference implementation src/cc/load-spz.cc as of Dec 2026.
//
// Versions 1–3: one gzip stream holding a 16-byte header and the attribute
// sections. Version 4 (current writer default): 32-byte plain header plus
// independently ZSTD-compressed streams, decoded with the own ZSTD decoder
// (E49) and reassembled into the version 3 payload, whose sections they are.
// Version 1 (float16 positions, never released) is rejected.
//
// Axes: spz stores RUB, LiveSplat's own convention, so no conversion happens.

import Foundation

public enum SPZError: Error, CustomStringConvertible, Equatable {
    case notSPZ
    case unsupportedVersion(Int)
    case invalid(String)

    public var description: String {
        switch self {
        case .notSPZ: return "not an .spz file"
        case .unsupportedVersion(let v): return ".spz version \(v) is not supported"
        case .invalid(let what): return "invalid .spz: \(what)"
        }
    }
}

public enum SPZ {
    public static let magic: UInt32 = 0x5053_474E // "NGSP"
    /// DC color scale used by spz instead of the SH constant, see splat-utils.h.
    public static let colorScale: Float = 0.15

    public static func read(_ data: Data) throws -> GaussianCloud {
        let head = [UInt8](data.prefix(4))
        if head.count >= 2, head[0] == 0x1F, head[1] == 0x8B {
            return try decodeLegacy(Inflate.gunzip(data))
        }
        if head == [0x4E, 0x47, 0x53, 0x50] { // "NGSP": version 4 plain header
            return try decodeLegacy(version4Payload([UInt8](data)))
        }
        throw SPZError.notSPZ
    }

    public static func read(contentsOf url: URL) throws -> GaussianCloud {
        try read(Data(contentsOf: url))
    }

    /// SH rest coefficients per color channel stored for a degree.
    static func shDimension(_ degree: Int) -> Int { GaussianCloud.restCoefficients(forDegree: degree) }

    /// Version 4: plain header, table of contents, one ZSTD frame per
    /// attribute stream (positions, alphas, colors, scales, rotations, SH;
    /// empty ones omitted). Returns the equivalent version 3 payload.
    static func version4Payload(_ b: [UInt8]) throws -> [UInt8] {
        guard b.count >= 32 else { throw SPZError.invalid("short version 4 header") }
        func u32(_ i: Int) -> Int { Int(b[i]) | Int(b[i + 1]) << 8 | Int(b[i + 2]) << 16 | Int(b[i + 3]) << 24 }
        func u64(_ i: Int) -> Int { u32(i) | u32(i + 4) << 32 }
        let version = u32(4)
        guard version == 4 else { throw SPZError.unsupportedVersion(version) }
        let n = u32(8)
        let degree = Int(b[12]), fractionalBits = b[13], flags = b[14], streams = Int(b[15])
        let toc = u32(16)
        guard degree <= 4 else { throw SPZError.invalid("SH degree \(degree)") }
        // Same bound as the reference reader: at most 1024 points per file byte.
        guard n <= b.count * 1024 else { throw SPZError.invalid("\(n) points in \(b.count) bytes") }
        let expected = [n * 9, n, n * 3, n * 3, n * 4, n * shDimension(degree) * 3].filter { $0 > 0 }
        guard streams == expected.count, toc >= 32, toc + streams * 16 <= b.count else {
            throw SPZError.invalid("\(streams) streams for SH degree \(degree)")
        }
        // Version 3 header: magic, version, count, degree, fractional bits, flags (extensions bit dropped), reserved.
        var out: [UInt8] = [0x4E, 0x47, 0x53, 0x50, 3, 0, 0, 0]
        for k in 0..<4 { out.append(UInt8(truncatingIfNeeded: n >> (8 * k))) }
        out += [UInt8(degree), fractionalBits, flags & 0x1, 0]
        out.reserveCapacity(16 + expected.reduce(0, +))
        var p = toc + streams * 16
        for (k, size) in expected.enumerated() {
            let compressed = u64(toc + k * 16), uncompressed = u64(toc + k * 16 + 8)
            guard uncompressed == size, compressed > 0, p + compressed <= b.count else {
                throw SPZError.invalid("stream \(k): \(uncompressed) bytes instead of \(size)")
            }
            let decoded: [UInt8]
            do {
                decoded = try Zstd.decompress(Array(b[p..<(p + compressed)]))
            } catch {
                throw SPZError.invalid("stream \(k): \(error)")
            }
            // Skippable extension frames after the last stream add nothing.
            guard decoded.count == size else { throw SPZError.invalid("stream \(k) decodes to \(decoded.count) bytes") }
            out += decoded
            p += compressed
        }
        return out
    }

    /// Decodes the uncompressed payload of versions 2 and 3.
    public static func decodeLegacy(_ b: [UInt8]) throws -> GaussianCloud {
        guard b.count >= 16 else { throw SPZError.invalid("short header") }
        func u32(_ i: Int) -> UInt32 { UInt32(b[i]) | UInt32(b[i + 1]) << 8 | UInt32(b[i + 2]) << 16 | UInt32(b[i + 3]) << 24 }
        guard u32(0) == magic else { throw SPZError.notSPZ }
        let version = Int(u32(4))
        guard version == 2 || version == 3 else { throw SPZError.unsupportedVersion(version) }
        let n = Int(u32(8))
        let degree = Int(b[12])
        let fractionalBits = Int(b[13])
        let flags = b[14]
        guard degree <= 4 else { throw SPZError.invalid("SH degree \(degree)") }
        guard n <= (b.count - 16) / 9 else { throw SPZError.invalid("point count \(n) does not fit the data") }

        let smallestThree = version >= 3
        let shDim = shDimension(degree)
        let rotationBytes = smallestThree ? 4 : 3
        var at = 16
        let positionsAt = at; at += n * 9
        let alphasAt = at; at += n
        let colorsAt = at; at += n * 3
        let scalesAt = at; at += n * 3
        let rotationsAt = at; at += n * rotationBytes
        let shAt = at; at += n * shDim * 3
        guard at <= b.count else { throw SPZError.invalid("data shorter than the header says") }

        var cloud = GaussianCloud(count: n, shDegree: degree)
        cloud.antialiased = flags & 0x1 != 0
        let positionScale = 1 / Float(1 << fractionalBits)
        for i in 0..<n {
            for a in 0..<3 {
                let o = positionsAt + i * 9 + a * 3
                var fixed = Int32(b[o]) | Int32(b[o + 1]) << 8 | Int32(b[o + 2]) << 16
                if fixed & 0x80_0000 != 0 { fixed |= Int32(bitPattern: 0xFF00_0000) }
                cloud.positions[i * 3 + a] = Float(fixed) * positionScale
                cloud.logScales[i * 3 + a] = Float(b[scalesAt + i * 3 + a]) / 16 - 10
                cloud.shDC[i * 3 + a] = (Float(b[colorsAt + i * 3 + a]) / 255 - 0.5) / colorScale
            }
            cloud.logitOpacities[i] = inverseSigmoid(Float(b[alphasAt + i]) / 255)
            let q = smallestThree
                ? unpackSmallestThree(b, rotationsAt + i * 4)
                : unpackFirstThree(b, rotationsAt + i * 3)
            for k in 0..<4 { cloud.rotations[i * 4 + k] = q[k] }
        }
        for k in 0..<(n * shDim * 3) {
            cloud.shRest[k] = (Float(b[shAt + k]) - 128) / 128
        }
        return cloud
    }

    /// Same as the reference: log(x / (1 - x)); 0 and 255 give -inf and +inf.
    static func inverseSigmoid(_ x: Float) -> Float { log(x / (1 - x)) }

    /// Version 2: x, y, z as 8-bit values, w >= 0 reconstructed.
    /// The quantized x, y, z can exceed unit length slightly; unlike the
    /// reference we normalize, because the renderer expects unit quaternions.
    static func unpackFirstThree(_ b: [UInt8], _ o: Int) -> SIMD4<Float> {
        let xyz = SIMD3<Float>(Float(b[o]), Float(b[o + 1]), Float(b[o + 2])) / 127.5 - 1
        let q = SIMD4(xyz, max(0, 1 - (xyz * xyz).sum()).squareRoot())
        return q / (q * q).sum().squareRoot()
    }

    /// Version 3+: index of the largest component in the top 2 bits, the other
    /// three as sign + 9-bit magnitude scaled by 1/sqrt(2), last component in
    /// the lowest bits. Component order x, y, z, w.
    static func unpackSmallestThree(_ b: [UInt8], _ o: Int) -> SIMD4<Float> {
        var comp = UInt32(b[o]) | UInt32(b[o + 1]) << 8 | UInt32(b[o + 2]) << 16 | UInt32(b[o + 3]) << 24
        let mask: UInt32 = (1 << 9) - 1
        let largest = Int(comp >> 30)
        var q = SIMD4<Float>(repeating: 0)
        var sumSquares: Float = 0
        for i in stride(from: 3, through: 0, by: -1) where i != largest {
            let magnitude = comp & mask
            let negative = (comp >> 9) & 1 == 1
            comp >>= 10
            var v = 0.707_106_78 * Float(magnitude) / Float(mask)
            if negative { v = -v }
            q[i] = v
            sumSquares += v * v
        }
        q[largest] = max(0, 1 - sumSquares).squareRoot()
        return q
    }
}

// MARK: Writing

public extension SPZ {
    /// Writes version 3 (gzip, smallest-three rotations), which every current
    /// reader accepts, quantized as in the reference (save-spz.cc): 24-bit
    /// fixed-point positions with 12 fractional bits, 8-bit alpha, color and
    /// log scale, SH band 1 with 5 bits and higher bands with 4 bits.
    static func write(_ cloud: GaussianCloud, fractionalBits: Int = 12) -> Data {
        let n = cloud.count
        let degree = min(cloud.shDegree, 3)
        let dim = shDimension(degree), fileDim = cloud.restCoefficients
        var b = [UInt8]()
        b.reserveCapacity(16 + n * (9 + 1 + 3 + 3 + 4 + dim * 3))
        func u32(_ v: UInt32) { for k in 0..<4 { b.append(UInt8(truncatingIfNeeded: v >> (8 * UInt32(k)))) } }
        u32(magic)
        u32(3)
        u32(UInt32(n))
        b += [UInt8(degree), UInt8(fractionalBits), cloud.antialiased ? 1 : 0, 0]
        func byte(_ x: Float) -> UInt8 { UInt8(min(255, max(0, x.rounded()))) }

        let scale = Float(1 << fractionalBits)
        let limit = Float(1 << 23) - 1
        for i in 0..<n {
            for a in 0..<3 {
                let fixed = Int32(min(limit, max(-limit, (cloud.positions[i * 3 + a] * scale).rounded())))
                let bits = UInt32(bitPattern: fixed)
                b += [UInt8(truncatingIfNeeded: bits), UInt8(truncatingIfNeeded: bits >> 8), UInt8(truncatingIfNeeded: bits >> 16)]
            }
        }
        for i in 0..<n { b.append(byte(cloud.opacity(i) * 255)) }
        for k in 0..<(n * 3) { b.append(byte((cloud.shDC[k] * colorScale + 0.5) * 255)) }
        for k in 0..<(n * 3) { b.append(byte((cloud.logScales[k] + 10) * 16)) }
        for i in 0..<n {
            let q = packSmallestThree(cloud.rotation(i))
            for k in 0..<4 { b.append(UInt8(truncatingIfNeeded: q >> (8 * UInt32(k)))) }
        }
        for i in 0..<n {
            for k in 0..<dim {
                let bucket = k < 3 ? 1 << (8 - 5) : 1 << (8 - 4)
                for c in 0..<3 {
                    let x = cloud.shRest[(i * fileDim + k) * 3 + c]
                    let q = Int((x * 128).rounded()) + 128
                    let bucketed = (q + bucket / 2) / bucket * bucket
                    b.append(UInt8(min(255, max(0, bucketed))))
                }
            }
        }
        return Data(Deflate.gzip(b))
    }

    /// Inverse of `unpackSmallestThree`.
    static func packSmallestThree(_ rotation: SIMD4<Float>) -> UInt32 {
        let length = (rotation * rotation).sum().squareRoot()
        var q = length > 0 ? rotation / length : SIMD4(0, 0, 0, 1)
        var largest = 0
        for i in 1..<4 where abs(q[i]) > abs(q[largest]) { largest = i }
        if q[largest] < 0 { q = -q }
        let mask: Float = Float((1 << 9) - 1)
        var comp: UInt32 = 0
        for i in 0..<4 where i != largest {
            let negative: UInt32 = q[i] < 0 ? 1 : 0
            let magnitude = UInt32(min(mask, (mask * abs(q[i]) / 0.707_106_78).rounded()))
            comp = (comp << 10) | (negative << 9) | magnitude
        }
        return comp | UInt32(largest) << 30
    }
}
