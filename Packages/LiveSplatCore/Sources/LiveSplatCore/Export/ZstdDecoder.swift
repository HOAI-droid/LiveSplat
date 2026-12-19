// Zstandard decoder (RFC 8878) for .spz version 4 (E27, E49). Decodes
// whole frames in memory: raw, RLE and compressed blocks, Huffman literals
// (1 or 4 streams, treeless reuse), FSE sequences in all four modes and the
// repeat offsets. Not supported, because spz writers never produce them:
// dictionaries. Skippable frames are stepped over; the content checksum is
// not verified (the spz payload is checked by its own sizes).
//
// Written from the RFC without a dependency; tests compare it with frames
// from the reference library (Python zstandard, Scripts/fixtures).

import Foundation

public enum ZstdError: Error, CustomStringConvertible, Equatable {
    case invalid(String)
    case dictionaryNotSupported

    public var description: String {
        switch self {
        case .invalid(let why): return "ZSTD data invalid: \(why)"
        case .dictionaryNotSupported: return "ZSTD frames with a dictionary are not supported"
        }
    }
}

public enum Zstd {
    static let frameMagic: UInt32 = 0xFD2F_B528

    /// Decodes all frames in `data` and concatenates their content.
    public static func decompress(_ data: [UInt8]) throws -> [UInt8] {
        var out: [UInt8] = []
        var p = 0
        while p < data.count {
            guard p + 4 <= data.count else { throw ZstdError.invalid("truncated frame magic") }
            let magic = le32(data, p)
            if magic & 0xFFFF_FFF0 == 0x184D_2A50 { // skippable frame
                guard p + 8 <= data.count else { throw ZstdError.invalid("truncated skippable frame") }
                p += 8 + Int(le32(data, p + 4))
                guard p <= data.count else { throw ZstdError.invalid("skippable frame past the end") }
                continue
            }
            guard magic == frameMagic else { throw ZstdError.invalid("bad frame magic") }
            var frame = FrameDecoder()
            p = try frame.decode(data, from: p + 4, into: &out)
        }
        return out
    }

    public static func decompress(_ data: Data) throws -> [UInt8] { try decompress([UInt8](data)) }

    @inline(__always) static func le32(_ b: [UInt8], _ i: Int) -> UInt32 {
        UInt32(b[i]) | UInt32(b[i + 1]) << 8 | UInt32(b[i + 2]) << 16 | UInt32(b[i + 3]) << 24
    }

    @inline(__always) static func highBit(_ v: UInt32) -> Int { 31 - v.leadingZeroBitCount }
}

// MARK: - Bit readers

/// Reads a backward bitstream: starts below the final marker bit and moves
/// toward the first byte; bits before the start read as zeros.
struct BackwardBits {
    let bytes: UnsafeBufferPointer<UInt8>
    /// Bits not yet read; may become negative (overflow).
    var position: Int

    init(_ bytes: UnsafeBufferPointer<UInt8>) throws {
        guard let last = bytes.last, last != 0 else { throw ZstdError.invalid("bitstream without end marker") }
        self.bytes = bytes
        position = (bytes.count - 1) * 8 + Zstd.highBit(UInt32(last))
    }

    @inline(__always) func peek(at start: Int, _ n: Int) -> UInt64 {
        if n == 0 { return 0 }
        if start < 0 {
            let available = n + start
            return available <= 0 ? 0 : peek(at: 0, available) << UInt64(-start)
        }
        let byte = start >> 3, shift = start & 7
        var v: UInt64 = 0
        if byte + 8 <= bytes.count {
            v = UnsafeRawPointer(bytes.baseAddress! + byte).loadUnaligned(as: UInt64.self).littleEndian
        } else {
            for k in 0..<min(8, bytes.count - byte) { v |= UInt64(bytes[byte + k]) << UInt64(8 * k) }
        }
        return (v >> UInt64(shift)) & ((1 << UInt64(n)) - 1)
    }

    @inline(__always) mutating func read(_ n: Int) -> UInt64 {
        position -= n
        return peek(at: position, n)
    }

    var overflowed: Bool { position < 0 }
}

/// Forward bitstream, least significant bit first (FSE table descriptions).
struct ForwardBits {
    let bytes: [UInt8]
    let start: Int
    var bit: Int

    init(_ bytes: [UInt8], at start: Int) {
        self.bytes = bytes
        self.start = start
        bit = start * 8
    }

    func peek(_ n: Int) -> UInt32 {
        var v: UInt32 = 0
        for k in 0..<n {
            let b = bit + k
            let byte = b >> 3
            if byte < bytes.count, bytes[byte] >> UInt8(b & 7) & 1 == 1 { v |= 1 << UInt32(k) }
        }
        return v
    }

    mutating func skip(_ n: Int) { bit += n }
    mutating func read(_ n: Int) -> UInt32 { defer { bit += n }; return peek(n) }
    /// Byte after the last bit read (descriptions end byte aligned).
    var nextByte: Int { (bit + 7) >> 3 }
}

// MARK: - FSE

struct FSETable {
    struct Entry {
        var symbol: UInt8
        var bits: UInt8
        var baseline: UInt16
    }

    var accuracyLog: Int
    var entries: [Entry]

    /// Table with one symbol (RLE mode).
    static func rle(_ symbol: UInt8) -> FSETable {
        FSETable(accuracyLog: 0, entries: [Entry(symbol: symbol, bits: 0, baseline: 0)])
    }

    /// Reads a table description; returns the table and the byte after it.
    static func read(_ b: [UInt8], at start: Int, maxSymbol: Int, maxLog: Int) throws -> (FSETable, Int) {
        var bits = ForwardBits(b, at: start)
        guard start < b.count else { throw ZstdError.invalid("missing FSE table") }
        let log = Int(bits.read(4)) + 5
        guard log <= maxLog else { throw ZstdError.invalid("FSE accuracy \(log) above \(maxLog)") }
        var remaining = (1 << log) + 1
        var threshold = 1 << log
        var nbBits = log + 1
        var counts: [Int] = []
        while remaining > 1 && counts.count <= maxSymbol {
            let maxValue = 2 * threshold - 1 - remaining
            let low = Int(bits.peek(nbBits - 1))
            var count: Int
            if low < maxValue {
                count = low
                bits.skip(nbBits - 1)
            } else {
                count = Int(bits.peek(nbBits))
                if count >= threshold { count -= maxValue }
                bits.skip(nbBits)
            }
            count -= 1 // -1: probability "less than one"
            remaining -= abs(count)
            counts.append(count)
            if count == 0 {
                while true {
                    let repeats = Int(bits.read(2))
                    counts.append(contentsOf: repeatElement(0, count: repeats))
                    if repeats != 3 { break }
                }
            }
            while remaining < threshold && threshold > 1 {
                nbBits -= 1
                threshold >>= 1
            }
        }
        guard remaining == 1, counts.count <= maxSymbol + 1 else { throw ZstdError.invalid("FSE counts do not add up") }
        guard bits.nextByte <= b.count else { throw ZstdError.invalid("FSE table past the end") }
        return (try build(counts: counts, log: log), bits.nextByte)
    }

    static func build(counts: [Int], log: Int) throws -> FSETable {
        let size = 1 << log
        var entries = [Entry](repeating: Entry(symbol: 0, bits: 0, baseline: 0), count: size)
        var high = size - 1
        var next = [Int](repeating: 0, count: counts.count)
        for (s, c) in counts.enumerated() where c == -1 {
            entries[high].symbol = UInt8(s)
            high -= 1
            next[s] = 1
        }
        let step = (size >> 1) + (size >> 3) + 3
        var position = 0
        for (s, c) in counts.enumerated() where c > 0 {
            next[s] = c
            for _ in 0..<c {
                entries[position].symbol = UInt8(s)
                repeat { position = (position + step) & (size - 1) } while position > high
            }
        }
        guard position == 0 else { throw ZstdError.invalid("FSE spread did not close") }
        for u in 0..<size {
            let s = Int(entries[u].symbol)
            let state = next[s]
            next[s] += 1
            let bits = log - Zstd.highBit(UInt32(state))
            entries[u].bits = UInt8(bits)
            entries[u].baseline = UInt16((state << bits) - size)
        }
        return FSETable(accuracyLog: log, entries: entries)
    }
}

// MARK: - Huffman

struct HuffmanTable {
    var maxBits: Int
    /// Indexed by the next `maxBits` bits: symbol and code length.
    var symbols: [UInt8]
    var lengths: [UInt8]

    /// Reads a tree description; returns the table and the byte after it.
    static func read(_ b: [UInt8], at start: Int) throws -> (HuffmanTable, Int) {
        guard start < b.count else { throw ZstdError.invalid("missing Huffman header") }
        let header = Int(b[start])
        var weights: [UInt8] = []
        var end: Int
        if header >= 128 {
            let n = header - 127
            end = start + 1 + (n + 1) / 2
            guard end <= b.count else { throw ZstdError.invalid("Huffman weights past the end") }
            for i in 0..<n {
                let byte = b[start + 1 + i / 2]
                weights.append(i % 2 == 0 ? byte >> 4 : byte & 15)
            }
        } else {
            end = start + 1 + header
            guard end <= b.count, header > 0 else { throw ZstdError.invalid("Huffman FSE weights past the end") }
            let (table, tableEnd) = try FSETable.read(b, at: start + 1, maxSymbol: 255, maxLog: 6)
            guard tableEnd < end else { throw ZstdError.invalid("Huffman weights without bitstream") }
            weights = try b.withUnsafeBufferPointer { all -> [UInt8] in
                var bits = try BackwardBits(UnsafeBufferPointer(rebasing: all[tableEnd..<end]))
                var s1 = Int(bits.read(table.accuracyLog)), s2 = Int(bits.read(table.accuracyLog))
                var out: [UInt8] = []
                func decode(_ state: inout Int) -> UInt8 {
                    let e = table.entries[state]
                    state = Int(e.baseline) + Int(bits.read(Int(e.bits)))
                    return e.symbol
                }
                while out.count < 255 {
                    out.append(decode(&s1))
                    if bits.overflowed { out.append(table.entries[s2].symbol); break }
                    out.append(decode(&s2))
                    if bits.overflowed { out.append(table.entries[s1].symbol); break }
                }
                return out
            }
        }
        return (try build(weights: weights), end)
    }

    static func build(weights given: [UInt8]) throws -> HuffmanTable {
        var weights = given
        var total = 0
        for w in weights where w > 0 {
            guard w <= 12 else { throw ZstdError.invalid("Huffman weight \(w)") }
            total += 1 << (Int(w) - 1)
        }
        guard total > 0 else { throw ZstdError.invalid("Huffman weights all zero") }
        let maxBits = Zstd.highBit(UInt32(total)) + 1
        let rest = (1 << maxBits) - total
        guard rest > 0, rest & (rest - 1) == 0, maxBits <= 11 else { throw ZstdError.invalid("Huffman weights do not close") }
        weights.append(UInt8(Zstd.highBit(UInt32(rest)) + 1))
        var rankStart = [Int](repeating: 0, count: maxBits + 2)
        var rankCount = [Int](repeating: 0, count: maxBits + 2)
        for w in weights where w > 0 { rankCount[Int(w)] += 1 }
        var next = 0
        for w in 1...maxBits {
            rankStart[w] = next
            next += rankCount[w] << (w - 1)
        }
        let size = 1 << maxBits
        var symbols = [UInt8](repeating: 0, count: size)
        var lengths = [UInt8](repeating: 0, count: size)
        for (s, w8) in weights.enumerated() where w8 > 0 {
            let w = Int(w8)
            let span = 1 << (w - 1)
            for k in rankStart[w]..<(rankStart[w] + span) {
                symbols[k] = UInt8(s)
                lengths[k] = UInt8(maxBits + 1 - w)
            }
            rankStart[w] += span
        }
        return HuffmanTable(maxBits: maxBits, symbols: symbols, lengths: lengths)
    }

    /// Decodes one stream of `count` symbols into `out`.
    func decode(_ stream: UnsafeBufferPointer<UInt8>, count: Int, into out: inout [UInt8]) throws {
        var bits = try BackwardBits(stream)
        out.reserveCapacity(out.count + count)
        for _ in 0..<count {
            let index = Int(bits.peek(at: bits.position - maxBits, maxBits))
            out.append(symbols[index])
            bits.position -= Int(lengths[index])
        }
        guard bits.position == 0 else { throw ZstdError.invalid("Huffman stream not fully used") }
    }
}

// MARK: - Frame

struct FrameDecoder {
    var huffman: HuffmanTable?
    var literalTable: FSETable?
    var offsetTable: FSETable?
    var matchTable: FSETable?
    var repeats: (Int, Int, Int) = (1, 4, 8)
    var frameStart = 0

    /// Decodes one frame starting after its magic; returns the byte after it.
    mutating func decode(_ b: [UInt8], from start: Int, into out: inout [UInt8]) throws -> Int {
        var p = start
        guard p < b.count else { throw ZstdError.invalid("truncated frame header") }
        let descriptor = b[p]
        p += 1
        let fcsFlag = Int(descriptor >> 6)
        let singleSegment = descriptor & 0x20 != 0
        let checksum = descriptor & 0x04 != 0
        let dictionaryBytes = [0, 1, 2, 4][Int(descriptor & 3)]
        guard descriptor & 0x08 == 0 else { throw ZstdError.invalid("reserved bit set") }
        if !singleSegment { p += 1 } // window descriptor: the whole output stays in memory
        var dictionary = 0
        for k in 0..<dictionaryBytes { dictionary |= Int(b[p + k]) << (8 * k) }
        p += dictionaryBytes
        if dictionary != 0 { throw ZstdError.dictionaryNotSupported }
        let fcsBytes = fcsFlag == 0 ? (singleSegment ? 1 : 0) : [0, 2, 4, 8][fcsFlag]
        guard p + fcsBytes <= b.count else { throw ZstdError.invalid("truncated frame header") }
        var contentSize: Int?
        if fcsBytes > 0 {
            var v = 0
            for k in 0..<fcsBytes { v |= Int(b[p + k]) << (8 * k) }
            contentSize = fcsBytes == 2 ? v + 256 : v
        }
        p += fcsBytes
        frameStart = out.count
        if let contentSize, contentSize < 1 << 32 { out.reserveCapacity(out.count + contentSize) }

        while true {
            guard p + 3 <= b.count else { throw ZstdError.invalid("truncated block header") }
            let header = Int(b[p]) | Int(b[p + 1]) << 8 | Int(b[p + 2]) << 16
            p += 3
            let last = header & 1 == 1
            let type = (header >> 1) & 3
            let size = header >> 3
            switch type {
            case 0:
                guard p + size <= b.count else { throw ZstdError.invalid("raw block past the end") }
                out.append(contentsOf: b[p..<(p + size)])
                p += size
            case 1:
                guard p < b.count else { throw ZstdError.invalid("RLE block past the end") }
                out.append(contentsOf: repeatElement(b[p], count: size))
                p += 1
            case 2:
                guard p + size <= b.count else { throw ZstdError.invalid("compressed block past the end") }
                try decodeBlock(b, p, p + size, into: &out)
                p += size
            default:
                throw ZstdError.invalid("reserved block type")
            }
            if last { break }
        }
        if checksum { p += 4 }
        if let contentSize, out.count - frameStart != contentSize {
            throw ZstdError.invalid("frame content size \(out.count - frameStart) instead of \(contentSize)")
        }
        guard p <= b.count else { throw ZstdError.invalid("checksum past the end") }
        return p
    }

    // MARK: Block

    mutating func decodeBlock(_ b: [UInt8], _ start: Int, _ end: Int, into out: inout [UInt8]) throws {
        var p = start
        let literals = try decodeLiterals(b, &p, end)
        guard p < end else { throw ZstdError.invalid("missing sequences header") }
        var count = Int(b[p])
        p += 1
        if count == 0 {
            out.append(contentsOf: literals)
            return
        }
        if count == 255 {
            guard p + 2 <= end else { throw ZstdError.invalid("truncated sequence count") }
            count = Int(b[p]) + Int(b[p + 1]) << 8 + 0x7F00
            p += 2
        } else if count >= 128 {
            guard p < end else { throw ZstdError.invalid("truncated sequence count") }
            count = (count - 128) << 8 + Int(b[p])
            p += 1
        }
        guard p < end else { throw ZstdError.invalid("missing compression modes") }
        let modes = b[p]
        p += 1
        guard modes & 3 == 0 else { throw ZstdError.invalid("reserved sequence mode bits") }
        literalTable = try table(Int(modes >> 6), b, &p, end, current: literalTable, predefined: Self.literalDefault, maxSymbol: 35, maxLog: 9)
        offsetTable = try table(Int(modes >> 4) & 3, b, &p, end, current: offsetTable, predefined: Self.offsetDefault, maxSymbol: 31, maxLog: 8)
        matchTable = try table(Int(modes >> 2) & 3, b, &p, end, current: matchTable, predefined: Self.matchDefault, maxSymbol: 52, maxLog: 9)
        try executeSequences(count: count, b, p, end, literals: literals, into: &out)
    }

    func table(_ mode: Int, _ b: [UInt8], _ p: inout Int, _ end: Int, current: FSETable?, predefined: FSETable,
               maxSymbol: Int, maxLog: Int) throws -> FSETable {
        switch mode {
        case 0: return predefined
        case 1:
            guard p < end else { throw ZstdError.invalid("missing RLE symbol") }
            defer { p += 1 }
            guard Int(b[p]) <= maxSymbol else { throw ZstdError.invalid("RLE symbol out of range") }
            return .rle(b[p])
        case 2:
            let (t, next) = try FSETable.read(Array(b[p..<end]), at: 0, maxSymbol: maxSymbol, maxLog: maxLog)
            p += next
            return t
        default:
            guard let current else { throw ZstdError.invalid("repeat mode without a previous table") }
            return current
        }
    }

    // MARK: Literals

    mutating func decodeLiterals(_ b: [UInt8], _ p: inout Int, _ end: Int) throws -> [UInt8] {
        guard p < end else { throw ZstdError.invalid("missing literals header") }
        let b0 = Int(b[p])
        let type = b0 & 3
        let format = (b0 >> 2) & 3
        func byte(_ k: Int) throws -> Int {
            guard p + k < end else { throw ZstdError.invalid("truncated literals header") }
            return Int(b[p + k])
        }
        if type < 2 {
            let size: Int
            switch format {
            case 0, 2: size = b0 >> 3; p += 1
            case 1: size = (b0 >> 4) + (try byte(1)) << 4; p += 2
            default: size = (b0 >> 4) + (try byte(1)) << 4 + (try byte(2)) << 12; p += 3
            }
            if type == 0 {
                guard p + size <= end else { throw ZstdError.invalid("raw literals past the end") }
                defer { p += size }
                return Array(b[p..<(p + size)])
            }
            guard p < end else { throw ZstdError.invalid("RLE literal past the end") }
            defer { p += 1 }
            return [UInt8](repeating: b[p], count: size)
        }
        let headerBytes = [3, 3, 4, 5][format]
        let fieldBits = [10, 10, 14, 18][format]
        var v = 0
        for k in 0..<headerBytes { v |= (try byte(k)) << (8 * k) }
        let mask = (1 << fieldBits) - 1
        let regenerated = (v >> 4) & mask
        let compressed = (v >> (4 + fieldBits)) & mask
        let streams = format == 0 ? 1 : 4
        p += headerBytes
        let streamEnd = p + compressed
        guard streamEnd <= end else { throw ZstdError.invalid("compressed literals past the end") }
        if type == 2 {
            let (t, next) = try HuffmanTable.read(b, at: p)
            huffman = t
            p = next
        }
        guard let huffman else { throw ZstdError.invalid("treeless literals without a previous tree") }
        var out: [UInt8] = []
        out.reserveCapacity(regenerated)
        try b.withUnsafeBufferPointer { all in
            if streams == 1 {
                try huffman.decode(UnsafeBufferPointer(rebasing: all[p..<streamEnd]), count: regenerated, into: &out)
            } else {
                guard p + 6 <= streamEnd else { throw ZstdError.invalid("missing jump table") }
                let s1 = Int(b[p]) | Int(b[p + 1]) << 8
                let s2 = Int(b[p + 2]) | Int(b[p + 3]) << 8
                let s3 = Int(b[p + 4]) | Int(b[p + 5]) << 8
                var q = p + 6
                let s4 = streamEnd - q - s1 - s2 - s3
                guard s4 > 0 else { throw ZstdError.invalid("literal streams do not fit") }
                let each = (regenerated + 3) / 4
                guard regenerated >= 3 * each else { throw ZstdError.invalid("too few literals for four streams") }
                for (k, size) in [s1, s2, s3, s4].enumerated() {
                    let n = k < 3 ? each : regenerated - 3 * each
                    try huffman.decode(UnsafeBufferPointer(rebasing: all[q..<(q + size)]), count: n, into: &out)
                    q += size
                }
            }
        }
        p = streamEnd
        return out
    }

    // MARK: Sequences

    static let literalBase: [Int] = Array(0...15) + [16, 18, 20, 22, 24, 28, 32, 40, 48, 64, 128, 256, 512, 1024, 2048, 4096,
                                                    8192, 16384, 32768, 65536]
    static let literalBits: [Int] = Array(repeating: 0, count: 16) + [1, 1, 1, 1, 2, 2, 3, 3, 4, 6, 7, 8, 9, 10, 11, 12,
                                                                    13, 14, 15, 16]
    static let matchBase: [Int] = Array(3...34) + [35, 37, 39, 41, 43, 47, 51, 59, 67, 83, 99, 131, 259, 515, 1027, 2051,
                                                  4099, 8195, 16387, 32771, 65539]
    static let matchBits: [Int] = Array(repeating: 0, count: 32) + [1, 1, 1, 1, 2, 2, 3, 3, 4, 4, 5, 7, 8, 9, 10, 11,
                                                                  12, 13, 14, 15, 16]

    static let literalDefault = try! FSETable.build(counts: [4, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2,
                                                             2, 3, 2, 1, 1, 1, 1, 1, -1, -1, -1, -1], log: 6)
    static let matchDefault = try! FSETable.build(counts: [1, 4, 3, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
                                                           1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
                                                           -1, -1, -1, -1, -1, -1, -1], log: 6)
    static let offsetDefault = try! FSETable.build(counts: [1, 1, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
                                                            -1, -1, -1, -1, -1], log: 5)

    mutating func executeSequences(count: Int, _ b: [UInt8], _ start: Int, _ end: Int, literals: [UInt8], into out: inout [UInt8]) throws {
        guard start < end, let lt = literalTable, let ot = offsetTable, let mt = matchTable else {
            throw ZstdError.invalid("missing sequence bitstream")
        }
        var literalPosition = 0
        var reps = repeats
        try b.withUnsafeBufferPointer { all in
            var bits = try BackwardBits(UnsafeBufferPointer(rebasing: all[start..<end]))
            var ls = Int(bits.read(lt.accuracyLog))
            var os = Int(bits.read(ot.accuracyLog))
            var ms = Int(bits.read(mt.accuracyLog))
            for n in 0..<count {
                let ofCode = Int(ot.entries[os].symbol)
                let mlCode = Int(mt.entries[ms].symbol)
                let llCode = Int(lt.entries[ls].symbol)
                guard ofCode <= 31, mlCode < Self.matchBase.count, llCode < Self.literalBase.count else {
                    throw ZstdError.invalid("sequence code out of range")
                }
                let offsetValue = (1 << ofCode) + Int(bits.read(ofCode))
                let matchLength = Self.matchBase[mlCode] + Int(bits.read(Self.matchBits[mlCode]))
                let literalLength = Self.literalBase[llCode] + Int(bits.read(Self.literalBits[llCode]))

                let offset: Int
                if offsetValue > 3 {
                    offset = offsetValue - 3
                    reps = (offset, reps.0, reps.1)
                } else {
                    var index = offsetValue - 1
                    if literalLength == 0 { index += 1 }
                    switch index {
                    case 0: offset = reps.0
                    case 1:
                        offset = reps.1
                        reps = (offset, reps.0, reps.2)
                    case 2:
                        offset = reps.2
                        reps = (offset, reps.0, reps.1)
                    default:
                        offset = reps.0 - 1
                        guard offset > 0 else { throw ZstdError.invalid("repeat offset 0") }
                        reps = (offset, reps.0, reps.1)
                    }
                }

                guard literalPosition + literalLength <= literals.count else { throw ZstdError.invalid("literals overrun") }
                out.append(contentsOf: literals[literalPosition..<(literalPosition + literalLength)])
                literalPosition += literalLength
                guard offset <= out.count - frameStart, offset > 0 else { throw ZstdError.invalid("offset \(offset) before the frame") }
                // Grow first, then copy inside the buffer: appending a slice of
                // `out` to itself would copy the whole array on every match.
                let from = out.count - offset, base = out.count
                out.append(contentsOf: repeatElement(0, count: matchLength))
                out.withUnsafeMutableBufferPointer { o in
                    for k in 0..<matchLength { o[base + k] = o[from + k] } // byte order matters for overlaps
                }

                if n < count - 1 {
                    let l = lt.entries[ls], m = mt.entries[ms], o = ot.entries[os]
                    ls = Int(l.baseline) + Int(bits.read(Int(l.bits)))
                    ms = Int(m.baseline) + Int(bits.read(Int(m.bits)))
                    os = Int(o.baseline) + Int(bits.read(Int(o.bits)))
                }
            }
            guard bits.position == 0 else { throw ZstdError.invalid("sequence bitstream not fully used (\(bits.position) bits left)") }
        }
        repeats = reps
        out.append(contentsOf: literals[literalPosition...])
    }
}
