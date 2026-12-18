// DEFLATE (RFC 1951) and gzip (RFC 1952) decoder in plain Swift, for .spz
// files up to version 3. Foundation has no gzip support on Linux, and Apple's
// Compression framework only handles raw deflate, not the gzip container; one
// decoder for all platforms keeps the tests meaningful (decision E27).
//
// Structure follows Mark Adler's reference decoder "puff" (canonical Huffman
// decoding from code-length counts); the bit reader buffers 64 bits.

import Foundation

public enum InflateError: Error, CustomStringConvertible, Equatable {
    case notGzip
    case invalid(String)
    case truncated
    case checksumMismatch

    public var description: String {
        switch self {
        case .notGzip: return "not a gzip stream"
        case .invalid(let what): return "invalid deflate data: \(what)"
        case .truncated: return "compressed data is truncated"
        case .checksumMismatch: return "gzip checksum mismatch"
        }
    }
}

public enum Inflate {
    /// Decompresses all members of a gzip stream and checks CRC32 and size.
    public static func gunzip(_ data: Data) throws -> [UInt8] {
        let bytes = [UInt8](data)
        var output: [UInt8] = []
        output.reserveCapacity(bytes.count * 4)
        var pos = 0
        repeat {
            guard bytes.count - pos >= 18, bytes[pos] == 0x1F, bytes[pos + 1] == 0x8B else { throw InflateError.notGzip }
            guard bytes[pos + 2] == 8 else { throw InflateError.invalid("compression method \(bytes[pos + 2])") }
            let flags = bytes[pos + 3]
            pos += 10
            if flags & 0x04 != 0 { // FEXTRA
                guard pos + 2 <= bytes.count else { throw InflateError.truncated }
                pos += 2 + (Int(bytes[pos]) | Int(bytes[pos + 1]) << 8)
            }
            for flag: UInt8 in [0x08, 0x10] where flags & flag != 0 { // FNAME, FCOMMENT
                while pos < bytes.count, bytes[pos] != 0 { pos += 1 }
                pos += 1
            }
            if flags & 0x02 != 0 { pos += 2 } // FHCRC
            guard pos < bytes.count else { throw InflateError.truncated }

            let start = output.count
            pos = try inflate(bytes, from: pos, into: &output)
            guard pos + 8 <= bytes.count else { throw InflateError.truncated }
            let crc = UInt32(bytes[pos]) | UInt32(bytes[pos + 1]) << 8 | UInt32(bytes[pos + 2]) << 16 | UInt32(bytes[pos + 3]) << 24
            let size = UInt32(bytes[pos + 4]) | UInt32(bytes[pos + 5]) << 8 | UInt32(bytes[pos + 6]) << 16 | UInt32(bytes[pos + 7]) << 24
            pos += 8
            guard CRC32.checksum(output[start...]) == crc, UInt32(truncatingIfNeeded: output.count - start) == size else {
                throw InflateError.checksumMismatch
            }
            while pos < bytes.count, bytes[pos] == 0 { pos += 1 } // trailing padding
        } while pos < bytes.count
        return output
    }

    /// Decodes one raw deflate stream starting at `start`, appending to `output`.
    /// Returns the byte position after the stream.
    @discardableResult
    public static func inflate(_ bytes: [UInt8], from start: Int, into output: inout [UInt8]) throws -> Int {
        var reader = BitReader(bytes: bytes, position: start)
        var last = false
        while !last {
            last = try reader.bits(1) == 1
            switch try reader.bits(2) {
            case 0: try stored(&reader, &output)
            case 1: try codes(&reader, &output, Tables.fixedLengths, Tables.fixedDistances)
            case 2:
                let (lengths, distances) = try dynamicTables(&reader)
                try codes(&reader, &output, lengths, distances)
            default: throw InflateError.invalid("block type 3")
            }
        }
        return reader.bytePositionAfterAlign()
    }

    // MARK: Blocks

    private static func stored(_ r: inout BitReader, _ out: inout [UInt8]) throws {
        r.alignToByte()
        let len = try r.bits(16), nlen = try r.bits(16)
        guard len == ~nlen & 0xFFFF else { throw InflateError.invalid("stored length") }
        try r.copyBytes(Int(len), into: &out)
    }

    private static func codes(_ r: inout BitReader, _ out: inout [UInt8], _ lengths: Huffman, _ distances: Huffman) throws {
        while true {
            let symbol = try lengths.decode(&r)
            if symbol < 256 {
                out.append(UInt8(symbol))
            } else if symbol == 256 {
                return
            } else {
                let s = symbol - 257
                guard s < 29 else { throw InflateError.invalid("length symbol") }
                let length = Tables.lengthBase[s] + Int(try r.bits(Tables.lengthExtra[s]))
                let d = try distances.decode(&r)
                guard d < 30 else { throw InflateError.invalid("distance symbol") }
                let distance = Tables.distanceBase[d] + Int(try r.bits(Tables.distanceExtra[d]))
                guard distance <= out.count else { throw InflateError.invalid("distance too far back") }
                // Element-wise: appending a slice of `out` to itself would copy
                // the whole array (copy on write) and handles no overlap.
                let from = out.count - distance
                for k in 0..<length { out.append(out[from + k]) }
            }
        }
    }

    private static func dynamicTables(_ r: inout BitReader) throws -> (Huffman, Huffman) {
        let nlen = Int(try r.bits(5)) + 257
        let ndist = Int(try r.bits(5)) + 1
        let ncode = Int(try r.bits(4)) + 4
        guard nlen <= 286, ndist <= 30 else { throw InflateError.invalid("code counts") }
        var codeLengths = [Int](repeating: 0, count: 19)
        for i in 0..<ncode { codeLengths[Tables.codeLengthOrder[i]] = Int(try r.bits(3)) }
        let lencode = try Huffman(lengths: codeLengths)

        var lengths = [Int](repeating: 0, count: nlen + ndist)
        var index = 0
        while index < nlen + ndist {
            let symbol = try lencode.decode(&r)
            if symbol < 16 {
                lengths[index] = symbol
                index += 1
                continue
            }
            var value = 0
            let repeatCount: Int
            switch symbol {
            case 16:
                guard index > 0 else { throw InflateError.invalid("repeat without previous length") }
                value = lengths[index - 1]
                repeatCount = 3 + Int(try r.bits(2))
            case 17: repeatCount = 3 + Int(try r.bits(3))
            default: repeatCount = 11 + Int(try r.bits(7))
            }
            guard index + repeatCount <= nlen + ndist else { throw InflateError.invalid("too many lengths") }
            for _ in 0..<repeatCount {
                lengths[index] = value
                index += 1
            }
        }
        guard lengths[256] > 0 else { throw InflateError.invalid("no end-of-block code") }
        return (try Huffman(lengths: Array(lengths[0..<nlen])), try Huffman(lengths: Array(lengths[nlen...]), allowIncomplete: true))
    }

    // MARK: Huffman

    struct Huffman {
        static let fastBits = 9
        var counts = [Int](repeating: 0, count: 16)
        var symbols: [Int]
        /// Codes up to `fastBits` long, indexed by the next bits in stream
        /// order: symbol << 4 | length, 0 = not in the table.
        var fast = [UInt16](repeating: 0, count: 1 << Huffman.fastBits)

        init(lengths: [Int], allowIncomplete: Bool = true) throws {
            for l in lengths { counts[l] += 1 }
            var left = 1
            for len in 1...15 {
                left <<= 1
                left -= counts[len]
                guard left >= 0 else { throw InflateError.invalid("over-subscribed code") }
            }
            var offsets = [Int](repeating: 0, count: 16)
            for len in 1..<15 { offsets[len + 1] = offsets[len] + counts[len] }
            symbols = [Int](repeating: 0, count: lengths.count)
            for (symbol, l) in lengths.enumerated() where l != 0 {
                symbols[offsets[l]] = symbol
                offsets[l] += 1
            }
            // Canonical codes; deflate sends them most significant bit first,
            // so the table index is the bit-reversed code.
            var code = 0
            var nextCode = [Int](repeating: 0, count: 16)
            for len in 1...15 {
                nextCode[len] = code
                code = (code + counts[len]) << 1
            }
            for (symbol, l) in lengths.enumerated() where l != 0 && l <= Self.fastBits {
                let c = nextCode[l]
                nextCode[l] += 1
                var reversed = 0
                for b in 0..<l where c & (1 << b) != 0 { reversed |= 1 << (l - 1 - b) }
                var index = reversed
                while index < (1 << Self.fastBits) {
                    fast[index] = UInt16(symbol << 4 | l)
                    index += 1 << l
                }
            }
        }

        func decode(_ r: inout BitReader) throws -> Int {
            if let peek = r.peek(Self.fastBits) {
                let entry = fast[Int(peek)]
                if entry != 0 {
                    r.consume(Int(entry & 15))
                    return Int(entry >> 4)
                }
            }
            return try decodeSlow(&r)
        }

        func decodeSlow(_ r: inout BitReader) throws -> Int {
            var code = 0, first = 0, index = 0
            for len in 1...15 {
                code |= Int(try r.bits(1))
                let count = counts[len]
                if code - count < first { return symbols[index + (code - first)] }
                index += count
                first += count
                first <<= 1
                code <<= 1
            }
            throw InflateError.invalid("bad Huffman code")
        }
    }

    enum Tables {
        static let lengthBase = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258]
        static let lengthExtra = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0]
        static let distanceBase = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577]
        static let distanceExtra = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13]
        static let codeLengthOrder = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15]

        static let fixedLengths: Huffman = {
            var l = [Int](repeating: 8, count: 288)
            for i in 144..<256 { l[i] = 9 }
            for i in 256..<280 { l[i] = 7 }
            return try! Huffman(lengths: l)
        }()
        static let fixedDistances: Huffman = try! Huffman(lengths: [Int](repeating: 5, count: 30))
    }

    struct BitReader {
        let bytes: [UInt8]
        var position: Int
        var buffer: UInt64 = 0
        var count = 0

        init(bytes: [UInt8], position: Int) {
            self.bytes = bytes
            self.position = position
        }

        /// Next `n` bits (n <= 32), least significant first.
        mutating func bits(_ n: Int) throws -> UInt32 {
            if n == 0 { return 0 }
            while count < n {
                guard position < bytes.count else { throw InflateError.truncated }
                buffer |= UInt64(bytes[position]) << UInt64(count)
                position += 1
                count += 8
            }
            let value = UInt32(truncatingIfNeeded: buffer & ((1 << UInt64(n)) - 1))
            buffer >>= UInt64(n)
            count -= n
            return value
        }

        /// The next `n` bits without consuming them; nil near the end of the input.
        mutating func peek(_ n: Int) -> UInt32? {
            while count <= 56, position < bytes.count {
                buffer |= UInt64(bytes[position]) << UInt64(count)
                position += 1
                count += 8
            }
            guard count >= n else { return nil }
            return UInt32(truncatingIfNeeded: buffer & ((1 << UInt64(n)) - 1))
        }

        mutating func consume(_ n: Int) {
            buffer >>= UInt64(n)
            count -= n
        }

        mutating func alignToByte() {
            let drop = count % 8
            buffer >>= UInt64(drop)
            count -= drop
        }

        mutating func copyBytes(_ n: Int, into out: inout [UInt8]) throws {
            // Whole bytes still in the bit buffer come first.
            var remaining = n
            while remaining > 0 && count >= 8 {
                out.append(UInt8(truncatingIfNeeded: buffer & 0xFF))
                buffer >>= 8
                count -= 8
                remaining -= 1
            }
            guard position + remaining <= bytes.count else { throw InflateError.truncated }
            out.append(contentsOf: bytes[position..<(position + remaining)])
            position += remaining
        }

        /// Byte position right after the stream (unused buffered bytes are returned).
        func bytePositionAfterAlign() -> Int {
            position - count / 8
        }
    }
}
