// Baseline JPEG (ITU T.81), 4:4:4, for the large textures of the mesh export
// (E75). Same code on every platform, and parallel: every row of blocks is a
// restart interval of its own.

import Foundation

public enum JPEGEncoder {
    /// `rgb`: interleaved, row-major. `quality` 1...100 as in libjpeg.
    public static func rgb8(width: Int, height: Int, pixels rgb: [UInt8], quality: Int = 90) -> Data {
        precondition(rgb.count == width * height * 3 && width > 0 && height > 0 && width < 65_536 && height < 65_536)
        let scale = quality < 50 ? 5000 / max(1, quality) : 200 - 2 * min(100, quality)
        let tables = [luminance, chrominance].map { $0.map { UInt8(min(255, max(1, ($0 * scale + 50) / 100))) } }
        var out = Data([0xFF, 0xD8, 0xFF, 0xE0, 0, 16, 0x4A, 0x46, 0x49, 0x46, 0, 1, 1, 0, 0, 1, 0, 1, 0, 0])
        func u16(_ v: Int) -> [UInt8] { [UInt8(v >> 8 & 255), UInt8(v & 255)] }
        for (i, t) in tables.enumerated() { out.append(contentsOf: [0xFF, 0xDB, 0, 67, UInt8(i)] + zigzag.map { t[$0] }) }
        out.append(contentsOf: [0xFF, 0xC0, 0, 17, 8] + u16(height) + u16(width) + [3, 1, 0x11, 0, 2, 0x11, 1, 3, 0x11, 1])
        for (id, h) in [(0x00, dcLuma), (0x10, acLuma), (0x01, dcChroma), (0x11, acChroma)] {
            out.append(contentsOf: [0xFF, 0xC4] + u16(19 + h.values.count) + [UInt8(id)] + h.counts + h.values)
        }
        let columns = (width + 7) / 8, rows = (height + 7) / 8
        out.append(contentsOf: [0xFF, 0xDD, 0, 4] + u16(columns))
        out.append(contentsOf: [0xFF, 0xDA, 0, 12, 3, 1, 0, 2, 0x11, 3, 0x11, 0, 63, 0])
        let codes = [dcLuma.codes, acLuma.codes, dcChroma.codes, acChroma.codes]
        let divisors = tables.map { $0.map { Float(1) / Float($0) } }
        let lines = parallelMap(rows) { row -> [UInt8] in
            encode(row: row, columns: columns, width: width, height: height, rgb: rgb, divisors: divisors, codes: codes)
        }
        for (i, line) in lines.enumerated() {
            out.append(contentsOf: line)
            if i + 1 < rows { out.append(contentsOf: [0xFF, 0xD0 + UInt8(i % 8)]) }
        }
        out.append(contentsOf: [0xFF, 0xD9])
        return out
    }

    private struct Bits {
        var bytes: [UInt8] = []
        private var buffer: UInt64 = 0, count = 0

        mutating func put(_ value: Int, _ length: Int) {
            buffer = buffer << UInt64(length) | UInt64(value & ((1 << length) - 1))
            count += length
            while count >= 8 {
                let b = UInt8(truncatingIfNeeded: buffer >> UInt64(count - 8))
                bytes.append(b)
                if b == 0xFF { bytes.append(0) }
                count -= 8
            }
        }
        mutating func finish() { if count > 0 { put(0x7F, 8 - count) } }
    }

    private static func encode(row: Int, columns: Int, width: Int, height: Int, rgb: [UInt8], divisors: [[Float]], codes: [[SIMD2<Int32>]]) -> [UInt8] {
        var bits = Bits(), last = [0, 0, 0]
        var blocks = [[SIMD8<Float>]](repeating: .init(repeating: .zero, count: 8), count: 3)
        var level = [Int](repeating: 0, count: 64)
        for column in 0..<columns {
            for y in 0..<8 {
                let line = min(height - 1, row * 8 + y) * width
                for x in 0..<8 {
                    let o = (line + min(width - 1, column * 8 + x)) * 3
                    let r = Float(rgb[o]), g = Float(rgb[o + 1]), b = Float(rgb[o + 2])
                    blocks[0][y][x] = 0.299 * r + 0.587 * g + 0.114 * b - 128
                    blocks[1][y][x] = -0.168_736 * r - 0.331_264 * g + 0.5 * b
                    blocks[2][y][x] = 0.5 * r - 0.418_688 * g - 0.081_312 * b
                }
            }
            for c in 0..<3 {
                let table = c == 0 ? 0 : 1, f = transform(blocks[c])
                for i in 0..<64 {
                    let z = zigzag[i]
                    level[i] = Int((f[z >> 3][z & 7] * divisors[table][z]).rounded())
                }
                let dc = codes[table * 2], ac = codes[table * 2 + 1]
                func put(_ code: SIMD2<Int32>, _ v: Int, _ size: Int) {
                    bits.put(Int(code.x), Int(code.y))
                    if size > 0 { bits.put(v < 0 ? v - 1 : v, size) }
                }
                let difference = level[0] - last[c], size = Int.bitWidth - abs(difference).leadingZeroBitCount
                last[c] = level[0]
                put(dc[size], difference, size)
                var zeros = 0
                for i in 1..<64 {
                    let v = level[i]
                    if v == 0 { zeros += 1; continue }
                    while zeros > 15 {
                        put(ac[0xF0], 0, 0)
                        zeros -= 16
                    }
                    let size = Int.bitWidth - abs(v).leadingZeroBitCount
                    put(ac[zeros << 4 | size], v, size)
                    zeros = 0
                }
                if zeros > 0 { put(ac[0], 0, 0) }
            }
        }
        bits.finish()
        return bits.bytes
    }

    /// Rows of the cosine transform, orthonormal.
    private static let cosines: [[Float]] = (0..<8).map { u in
        (0..<8).map { x in (u == 0 ? Float(0.125).squareRoot() : 0.5) * cos((2 * Float(x) + 1) * Float(u) * .pi / 16) }
    }

    /// Two-dimensional DCT; result[v][u].
    private static func transform(_ b: [SIMD8<Float>]) -> [SIMD8<Float>] {
        var half = [SIMD8<Float>](repeating: .zero, count: 8), out = half
        for v in 0..<8 { for y in 0..<8 { half[v] += b[y] * cosines[v][y] } }
        for v in 0..<8 { for u in 0..<8 {
            var s: Float = 0
            for x in 0..<8 { s += half[v][x] * cosines[u][x] }
            out[v][u] = s
        }}
        return out
    }

    private struct Huffman: Sendable {
        /// Number of codes of length 1...16, and the symbols in order.
        let counts: [UInt8], values: [UInt8]
        /// Code and length per symbol.
        var codes: [SIMD2<Int32>] {
            var out = [SIMD2<Int32>](repeating: .zero, count: 256), code: Int32 = 0, i = 0
            for (l, n) in counts.enumerated() {
                for _ in 0..<n {
                    out[Int(values[i])] = SIMD2(code, Int32(l + 1))
                    code += 1
                    i += 1
                }
                code <<= 1
            }
            return out
        }
    }

    // Tables K.1 to K.6 of the standard.
    private static let zigzag = [0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28,
                                 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63]
    private static let luminance = [16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
                                    18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99]
    private static let chrominance = [17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99, 99, 99, 47, 66, 99, 99, 99, 99, 99, 99]
        + [Int](repeating: 99, count: 32)
    private static let dcLuma = Huffman(counts: [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0], values: Array(0...11))
    private static let dcChroma = Huffman(counts: [0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0], values: Array(0...11))
    private static let acLuma = Huffman(counts: [0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7D], values: [
        0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07, 0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xA1, 0x08,
        0x23, 0x42, 0xB1, 0xC1, 0x15, 0x52, 0xD1, 0xF0, 0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0A, 0x16, 0x17, 0x18, 0x19, 0x1A, 0x25, 0x26, 0x27, 0x28,
        0x29, 0x2A, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59,
        0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7A, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
        0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7, 0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6,
        0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3, 0xC4, 0xC5, 0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA, 0xE1, 0xE2,
        0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xF1, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8, 0xF9, 0xFA])
    private static let acChroma = Huffman(counts: [0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77], values: [
        0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71, 0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91,
        0xA1, 0xB1, 0xC1, 0x09, 0x23, 0x33, 0x52, 0xF0, 0x15, 0x62, 0x72, 0xD1, 0x0A, 0x16, 0x24, 0x34, 0xE1, 0x25, 0xF1, 0x17, 0x18, 0x19, 0x1A, 0x26,
        0x27, 0x28, 0x29, 0x2A, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58,
        0x59, 0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7A, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,
        0x88, 0x89, 0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7, 0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4,
        0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3, 0xC4, 0xC5, 0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA,
        0xE2, 0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8, 0xF9, 0xFA])
}
