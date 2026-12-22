// Minimal PNG writer for grayscale depth and confidence maps.
//
// Uses stored (uncompressed) deflate blocks: LiDAR maps are only 256 x 192,
// the files stay small (~100 kB), the code has no dependencies and runs on
// every platform, and decoding is bit exact in every PNG reader.

import Foundation

public enum PNGEncoder {
    /// `compressed` for large, mostly uniform images (masks).
    public static func gray8(width: Int, height: Int, pixels: [UInt8], compressed: Bool = false) -> Data {
        precondition(pixels.count == width * height)
        var raw = Data(capacity: (width + 1) * height)
        for y in 0..<height {
            raw.append(0) // filter: none
            raw.append(contentsOf: pixels[(y * width)..<((y + 1) * width)])
        }
        return encode(width: width, height: height, bitDepth: 8, raw: raw, compressed: compressed)
    }

    /// 16-bit samples are stored big endian, as the PNG standard requires.
    public static func gray16(width: Int, height: Int, pixels: [UInt16]) -> Data {
        precondition(pixels.count == width * height)
        var raw = Data(capacity: (width * 2 + 1) * height)
        for y in 0..<height {
            raw.append(0)
            for value in pixels[(y * width)..<((y + 1) * width)] {
                raw.append(UInt8(value >> 8))
                raw.append(UInt8(value & 0xFF))
            }
        }
        return encode(width: width, height: height, bitDepth: 16, raw: raw)
    }

    /// 8-bit RGB, interleaved, row-major. Used for diagnostic images.
    public static func rgb8(width: Int, height: Int, pixels: [UInt8]) -> Data {
        precondition(pixels.count == width * height * 3)
        var raw = Data(capacity: (width * 3 + 1) * height)
        for y in 0..<height {
            raw.append(0)
            raw.append(contentsOf: pixels[(y * width * 3)..<((y + 1) * width * 3)])
        }
        return encode(width: width, height: height, bitDepth: 8, colorType: 2, raw: raw)
    }

    static func encode(width: Int, height: Int, bitDepth: UInt8, colorType: UInt8 = 0, raw: Data, compressed: Bool = false) -> Data {
        var png = Data([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A])
        var header = Data()
        header.appendBigEndian(UInt32(width))
        header.appendBigEndian(UInt32(height))
        header.append(contentsOf: [bitDepth, colorType, 0, 0, 0]) // color type, deflate, adaptive filter, no interlace
        appendChunk("IHDR", header, to: &png)
        appendChunk("IDAT", compressed ? zlibDeflated(raw) : zlibStored(raw), to: &png)
        appendChunk("IEND", Data(), to: &png)
        return png
    }

    static func appendChunk(_ type: String, _ body: Data, to png: inout Data) {
        let typeBytes = Data(type.utf8)
        png.appendBigEndian(UInt32(body.count))
        png.append(typeBytes)
        png.append(body)
        png.appendBigEndian(CRC32.checksum(typeBytes + body))
    }

    static func zlibDeflated(_ data: Data) -> Data {
        let bytes = [UInt8](data)
        var packed: [UInt8] = []
        Deflate.compress(bytes, into: &packed)
        var out = Data([0x78, 0x01])
        out.append(contentsOf: packed)
        out.appendBigEndian(adler32(bytes))
        return out
    }

    /// zlib stream with stored deflate blocks.
    static func zlibStored(_ data: Data) -> Data {
        var out = Data([0x78, 0x01])
        let bytes = [UInt8](data)
        var offset = 0
        repeat {
            let length = min(65_535, bytes.count - offset)
            let final: UInt8 = offset + length >= bytes.count ? 1 : 0
            out.append(final)
            out.append(UInt8(length & 0xFF))
            out.append(UInt8(length >> 8))
            out.append(UInt8(~length & 0xFF))
            out.append(UInt8((~length >> 8) & 0xFF))
            out.append(contentsOf: bytes[offset..<(offset + length)])
            offset += length
        } while offset < bytes.count
        out.appendBigEndian(adler32(bytes))
        return out
    }

    static func adler32(_ bytes: [UInt8]) -> UInt32 {
        var a: UInt32 = 1, b: UInt32 = 0
        for chunkStart in stride(from: 0, to: bytes.count, by: 5552) {
            for byte in bytes[chunkStart..<min(chunkStart + 5552, bytes.count)] {
                a += UInt32(byte)
                b += a
            }
            a %= 65_521
            b %= 65_521
        }
        return (b << 16) | a
    }
}

enum CRC32 {
    static let table: [UInt32] = (0..<256).map { n -> UInt32 in
        var c = UInt32(n)
        for _ in 0..<8 { c = (c & 1) != 0 ? 0xEDB8_8320 ^ (c >> 1) : c >> 1 }
        return c
    }

    static func checksum<S: Sequence>(_ bytes: S) -> UInt32 where S.Element == UInt8 {
        var crc: UInt32 = 0xFFFF_FFFF
        for byte in bytes { crc = table[Int((crc ^ UInt32(byte)) & 0xFF)] ^ (crc >> 8) }
        return crc ^ 0xFFFF_FFFF
    }

    static func checksum(_ data: Data) -> UInt32 {
        var crc: UInt32 = 0xFFFF_FFFF
        for byte in data { crc = table[Int((crc ^ UInt32(byte)) & 0xFF)] ^ (crc >> 8) }
        return crc ^ 0xFFFF_FFFF
    }
}

extension Data {
    mutating func appendBigEndian(_ value: UInt32) {
        append(contentsOf: [UInt8(value >> 24), UInt8((value >> 16) & 0xFF), UInt8((value >> 8) & 0xFF), UInt8(value & 0xFF)])
    }

    mutating func appendLittleEndian(_ value: Float) {
        let bits = value.bitPattern
        append(contentsOf: [UInt8(bits & 0xFF), UInt8((bits >> 8) & 0xFF), UInt8((bits >> 16) & 0xFF), UInt8(bits >> 24)])
    }
}
