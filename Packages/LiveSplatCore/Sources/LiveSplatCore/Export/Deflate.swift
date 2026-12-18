// Small DEFLATE compressor (RFC 1951) with a gzip wrapper (RFC 1952), used to
// write .spz files. LZ77 over a 32 KiB window with hash chains, one block
// with the fixed Huffman codes. Plain Swift so the same code runs and is
// tested on Linux; Inflate.swift reads it back.

import Foundation

public enum Deflate {
    /// gzip stream as written by `gzip -n` (no name, no time stamp).
    public static func gzip(_ input: [UInt8], maxChain: Int = 24) -> [UInt8] {
        var out: [UInt8] = [0x1F, 0x8B, 8, 0, 0, 0, 0, 0, 0, 0xFF]
        out.reserveCapacity(input.count / 2 + 32)
        compress(input, into: &out, maxChain: maxChain)
        let crc = CRC32.checksum(input)
        let size = UInt32(truncatingIfNeeded: input.count)
        for v in [crc, size] {
            for k in 0..<4 { out.append(UInt8(truncatingIfNeeded: v >> (8 * UInt32(k)))) }
        }
        return out
    }

    /// Raw DEFLATE data: one final block with fixed Huffman codes.
    public static func compress(_ input: [UInt8], into out: inout [UInt8], maxChain: Int = 24) {
        var w = BitWriter(out: out)
        out = []
        w.write(1, 1) // BFINAL
        w.write(1, 2) // BTYPE = fixed Huffman
        let n = input.count
        let windowSize = 1 << 15, windowMask = windowSize - 1
        let hashBits = 15, hashSize = 1 << hashBits
        var head = [Int32](repeating: -1, count: hashSize)
        var prev = [Int32](repeating: -1, count: windowSize)
        input.withUnsafeBufferPointer { s in
            @inline(__always) func hash(_ i: Int) -> Int {
                let v = UInt32(s[i]) | UInt32(s[i + 1]) << 8 | UInt32(s[i + 2]) << 16
                return Int((v &* 2_654_435_761) >> UInt32(32 - hashBits))
            }
            @inline(__always) func insert(_ i: Int) {
                guard i + 2 < n else { return }
                let h = hash(i)
                prev[i & windowMask] = head[h]
                head[h] = Int32(i)
            }
            var i = 0
            while i < n {
                var bestLength = 0, bestDistance = 0
                if i + 2 < n {
                    var candidate = Int(head[hash(i)])
                    var chain = maxChain
                    let limit = min(258, n - i)
                    while candidate >= 0 && i - candidate <= windowSize - 1 && chain > 0 {
                        // Quick reject on the byte that would extend the best match.
                        if s[candidate + bestLength] == s[i + bestLength] || bestLength == 0 {
                            var length = 0
                            while length < limit && s[candidate + length] == s[i + length] { length += 1 }
                            if length > bestLength {
                                bestLength = length
                                bestDistance = i - candidate
                                if length == limit { break }
                            }
                        }
                        let next = Int(prev[candidate & windowMask])
                        if next >= candidate { break } // slot reused by a newer position
                        candidate = next
                        chain -= 1
                    }
                }
                if bestLength >= 3 {
                    w.writeLength(bestLength)
                    w.writeDistance(bestDistance)
                    for k in 0..<bestLength { insert(i + k) }
                    i += bestLength
                } else {
                    w.writeLiteral(Int(s[i]))
                    insert(i)
                    i += 1
                }
            }
        }
        w.writeLiteral(256) // end of block
        out = w.finish()
    }

    // MARK: Fixed Huffman tables

    /// Bit-reversed fixed codes and lengths for literal/length symbols 0...287.
    static let literalCodes: [(code: UInt32, bits: Int)] = (0..<288).map { v in
        let (code, bits): (Int, Int) = switch v {
        case 0..<144: (0x30 + v, 8)
        case 144..<256: (0x190 + v - 144, 9)
        case 256..<280: (v - 256, 7)
        default: (0xC0 + v - 280, 8)
        }
        return (reverse(UInt32(code), bits), bits)
    }

    static let lengthBase: [Int] = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258]
    static let lengthExtra: [Int] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0]
    static let distanceBase: [Int] = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769,
                                      1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577]
    static let distanceExtra: [Int] = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13]

    /// Length 3...258 -> index into lengthBase.
    static let lengthSymbol: [UInt8] = {
        var table = [UInt8](repeating: 0, count: 259)
        for s in 0..<lengthBase.count {
            let end = s + 1 < lengthBase.count ? lengthBase[s + 1] : 259
            for l in lengthBase[s]..<min(end, 259) { table[l] = UInt8(s) }
        }
        table[258] = 28
        return table
    }()

    static func distanceSymbol(_ d: Int) -> Int {
        var lo = 0, hi = distanceBase.count - 1
        while lo < hi {
            let mid = (lo + hi + 1) / 2
            if distanceBase[mid] <= d { lo = mid } else { hi = mid - 1 }
        }
        return lo
    }

    static func reverse(_ code: UInt32, _ bits: Int) -> UInt32 {
        var r: UInt32 = 0, c = code
        for _ in 0..<bits { r = (r << 1) | (c & 1); c >>= 1 }
        return r
    }

    struct BitWriter {
        var out: [UInt8]
        var buffer: UInt64 = 0
        var count = 0

        @inline(__always) mutating func write(_ value: UInt32, _ bits: Int) {
            buffer |= UInt64(value) << UInt64(count)
            count += bits
            while count >= 8 {
                out.append(UInt8(truncatingIfNeeded: buffer))
                buffer >>= 8
                count -= 8
            }
        }

        @inline(__always) mutating func writeLiteral(_ v: Int) {
            let c = Deflate.literalCodes[v]
            write(c.code, c.bits)
        }

        mutating func writeLength(_ length: Int) {
            let s = Int(Deflate.lengthSymbol[length])
            writeLiteral(257 + s)
            let extra = Deflate.lengthExtra[s]
            if extra > 0 { write(UInt32(length - Deflate.lengthBase[s]), extra) }
        }

        mutating func writeDistance(_ distance: Int) {
            let s = Deflate.distanceSymbol(distance)
            write(Deflate.reverse(UInt32(s), 5), 5)
            let extra = Deflate.distanceExtra[s]
            if extra > 0 { write(UInt32(distance - Deflate.distanceBase[s]), extra) }
        }

        mutating func finish() -> [UInt8] {
            if count > 0 { out.append(UInt8(truncatingIfNeeded: buffer)) }
            buffer = 0
            count = 0
            return out
        }
    }
}
