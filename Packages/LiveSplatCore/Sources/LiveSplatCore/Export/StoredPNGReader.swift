import Foundation

/// Reads the 16-bit depth PNGs written by LiveSplat (stored deflate blocks only).
public enum StoredPNGReader {
    public struct Gray16: Sendable {
        public var width: Int
        public var height: Int
        public var values: [UInt16]
    }

    public enum ReadError: Error, CustomStringConvertible {
        case unsupported(String)
        public var description: String {
            switch self { case .unsupported(let why): return "PNG not readable: \(why)" }
        }
    }

    public struct Gray8: Sendable {
        public var width: Int
        public var height: Int
        public var values: [UInt8]
    }

    public static func gray16(_ data: Data) throws -> Gray16 {
        let (width, height, raw) = try rawRows(data, bitDepth: 16)
        var values = [UInt16](repeating: 0, count: width * height)
        let rowBytes = width * 2 + 1
        for y in 0..<height {
            guard raw[y * rowBytes] == 0 else { throw ReadError.unsupported("PNG filter") }
            for x in 0..<width {
                let o = y * rowBytes + 1 + x * 2
                values[y * width + x] = UInt16(raw[o]) << 8 | UInt16(raw[o + 1])
            }
        }
        return Gray16(width: width, height: height, values: values)
    }

    /// 8-bit grayscale, e.g. the ARKit confidence maps.
    public static func gray8(_ data: Data) throws -> Gray8 {
        let (width, height, raw) = try rawRows(data, bitDepth: 8)
        var values = [UInt8](repeating: 0, count: width * height)
        let rowBytes = width + 1
        for y in 0..<height {
            guard raw[y * rowBytes] == 0 else { throw ReadError.unsupported("PNG filter") }
            for x in 0..<width { values[y * width + x] = raw[y * rowBytes + 1 + x] }
        }
        return Gray8(width: width, height: height, values: values)
    }

    /// Size and the filtered scanlines of a grayscale PNG with stored blocks.
    private static func rawRows(_ data: Data, bitDepth: UInt8) throws -> (Int, Int, [UInt8]) {
        let b = [UInt8](data)
        guard b.count > 8, b[0] == 0x89 else { throw ReadError.unsupported("no PNG signature") }
        func u32(_ i: Int) -> Int { Int(b[i]) << 24 | Int(b[i + 1]) << 16 | Int(b[i + 2]) << 8 | Int(b[i + 3]) }
        var i = 8, width = 0, height = 0
        var idat: [UInt8] = []
        while i + 8 <= b.count {
            let length = u32(i)
            let type = String(decoding: b[(i + 4)..<(i + 8)], as: UTF8.self)
            let body = Array(b[(i + 8)..<(i + 8 + length)])
            if type == "IHDR" {
                width = u32(i + 8); height = u32(i + 12)
                guard body[8] == bitDepth, body[9] == 0 else { throw ReadError.unsupported("expected \(bitDepth)-bit grayscale") }
            }
            if type == "IDAT" { idat += body }
            i += 12 + length
        }
        // zlib header, then stored blocks: BFINAL/BTYPE byte, LEN, NLEN, data.
        var raw: [UInt8] = []
        var p = 2
        while true {
            guard p + 5 <= idat.count else { throw ReadError.unsupported("truncated") }
            let header = idat[p]
            guard header & 0b110 == 0 else { throw ReadError.unsupported("compressed blocks (not written by LiveSplat)") }
            let len = Int(idat[p + 1]) | Int(idat[p + 2]) << 8
            raw += idat[(p + 5)..<(p + 5 + len)]
            p += 5 + len
            if header & 1 == 1 { break }
        }
        return (width, height, raw)
    }
}
