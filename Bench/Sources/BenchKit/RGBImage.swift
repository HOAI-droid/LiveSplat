// Float RGB image used for all metrics.
//
// Values are the encoded (sRGB) intensities in [0, 1], as in the reference
// implementations of 3DGS, gsplat and Nerfstudio. Alpha is composited onto
// black on load.

import Foundation
#if canImport(ImageIO)
import CoreGraphics
import ImageIO
#endif

public struct RGBImage: Equatable, Sendable {
    public let width: Int
    public let height: Int
    /// Interleaved RGB, row-major, `width * height * 3` values in [0, 1].
    public var pixels: [Float]

    public init(width: Int, height: Int, pixels: [Float]) {
        precondition(width > 0 && height > 0)
        precondition(pixels.count == width * height * 3, "pixel count does not match size")
        self.width = width
        self.height = height
        self.pixels = pixels
    }

    public init(width: Int, height: Int, fill: (Int, Int, Int) -> Float) {
        var pixels = [Float](repeating: 0, count: width * height * 3)
        for y in 0..<height {
            for x in 0..<width {
                for c in 0..<3 {
                    pixels[(y * width + x) * 3 + c] = fill(x, y, c)
                }
            }
        }
        self.init(width: width, height: height, pixels: pixels)
    }

    /// One channel as a planar array.
    public func channel(_ c: Int) -> [Float] {
        precondition((0..<3).contains(c))
        var plane = [Float](repeating: 0, count: width * height)
        for i in 0..<(width * height) {
            plane[i] = pixels[i * 3 + c]
        }
        return plane
    }
}

public enum ImageLoadError: Error, CustomStringConvertible {
    case unreadable(URL)
    case unsupportedFormat(URL)
    case malformed(URL, String)

    public var description: String {
        switch self {
        case .unreadable(let url): return "cannot read image \(url.path)"
        case .unsupportedFormat(let url): return "unsupported image format \(url.path) (PNG/JPEG need macOS or iOS; PPM works everywhere)"
        case .malformed(let url, let reason): return "malformed image \(url.path): \(reason)"
        }
    }
}

public extension RGBImage {
    /// File extensions `load(contentsOf:)` understands on this platform.
    static var supportedExtensions: [String] {
        #if canImport(ImageIO)
        return ["png", "jpg", "jpeg", "heic", "tif", "tiff", "ppm"]
        #else
        return ["ppm"]
        #endif
    }

    static func load(contentsOf url: URL) throws -> RGBImage {
        if url.pathExtension.lowercased() == "ppm" {
            guard let data = try? Data(contentsOf: url) else { throw ImageLoadError.unreadable(url) }
            return try decodePPM(data, url: url)
        }
        #if canImport(ImageIO)
        return try loadWithImageIO(url)
        #else
        throw ImageLoadError.unsupportedFormat(url)
        #endif
    }

    #if canImport(ImageIO)
    private static func loadWithImageIO(_ url: URL) throws -> RGBImage {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
              let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
            throw ImageLoadError.unreadable(url)
        }
        let width = image.width
        let height = image.height
        var rgba = [UInt8](repeating: 0, count: width * height * 4)
        guard let space = CGColorSpace(name: CGColorSpace.sRGB) else { throw ImageLoadError.unreadable(url) }
        let drawn = rgba.withUnsafeMutableBytes { buffer -> Bool in
            guard let context = CGContext(
                data: buffer.baseAddress, width: width, height: height,
                bitsPerComponent: 8, bytesPerRow: width * 4, space: space,
                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
            ) else { return false }
            // Premultiplied RGBA == composited onto black.
            context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
            return true
        }
        guard drawn else { throw ImageLoadError.unreadable(url) }
        var pixels = [Float](repeating: 0, count: width * height * 3)
        for i in 0..<(width * height) {
            pixels[i * 3 + 0] = Float(rgba[i * 4 + 0]) / 255
            pixels[i * 3 + 1] = Float(rgba[i * 4 + 1]) / 255
            pixels[i * 3 + 2] = Float(rgba[i * 4 + 2]) / 255
        }
        return RGBImage(width: width, height: height, pixels: pixels)
    }
    #endif

    // MARK: PPM (binary P6, 8 bit), used by tests and the self test.

    static func decodePPM(_ data: Data, url: URL) throws -> RGBImage {
        let bytes = [UInt8](data)
        var index = 0
        func token() throws -> String {
            while index < bytes.count {
                if bytes[index] == UInt8(ascii: "#") {
                    while index < bytes.count, bytes[index] != UInt8(ascii: "\n") { index += 1 }
                } else if bytes[index] == 0x20 || (0x09...0x0D).contains(bytes[index]) {
                    index += 1
                } else {
                    break
                }
            }
            let start = index
            while index < bytes.count, !(bytes[index] == 0x20 || (0x09...0x0D).contains(bytes[index])) { index += 1 }
            guard start < index else { throw ImageLoadError.malformed(url, "unexpected end of header") }
            return String(decoding: bytes[start..<index], as: UTF8.self)
        }
        guard try token() == "P6" else { throw ImageLoadError.malformed(url, "only binary PPM (P6) is supported") }
        guard let width = Int(try token()), let height = Int(try token()), let maxValue = Int(try token()),
              width > 0, height > 0, maxValue == 255 else {
            throw ImageLoadError.malformed(url, "bad header")
        }
        index += 1 // single whitespace after maxval
        let count = width * height * 3
        guard bytes.count - index >= count else { throw ImageLoadError.malformed(url, "truncated pixel data") }
        let pixels = bytes[index..<(index + count)].map { Float($0) / 255 }
        return RGBImage(width: width, height: height, pixels: pixels)
    }

    func encodePPM() -> Data {
        var data = Data("P6\n\(width) \(height)\n255\n".utf8)
        data.append(contentsOf: pixels.map { UInt8((min(max($0, 0), 1) * 255).rounded()) })
        return data
    }
}
