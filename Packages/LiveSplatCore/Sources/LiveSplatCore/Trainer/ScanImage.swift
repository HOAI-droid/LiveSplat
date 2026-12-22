// Decoding and size planning of the training photos.

import Foundation
#if canImport(ImageIO)
import CoreGraphics
import ImageIO
#endif

public enum ScanImage {
    public enum ReadError: Error, CustomStringConvertible {
        case unreadable(String), unsupported
        public var description: String {
            switch self {
            case .unreadable(let path): return "Bild nicht lesbar: \(path)"
            case .unsupported: return "Bilder können auf dieser Plattform nicht gelesen werden."
            }
        }
    }

    /// Default working width per scan mode (E60).
    public static func workingWidth(for mode: ScanMode) -> Int {
        switch mode {
        case .component: return 1920
        case .room, .facade: return 960
        }
    }

    /// Largest width not above `target` whose images fit the budget, as
    /// `fullWidth / factor` with an integer factor (the decoder's steps).
    public static func plannedWidth(fullWidth: Int, fullHeight: Int, target: Int, keyframes: Int,
                                    budgetBytes: UInt64, bytesPerPixel: Int) -> Int {
        var factor = max(1, fullWidth / max(1, target))
        while factor < fullWidth {
            let w = fullWidth / factor, h = fullHeight / factor
            if UInt64(w * h * bytesPerPixel) * UInt64(max(1, keyframes)) <= budgetBytes { break }
            factor += 1
        }
        return max(1, fullWidth / factor)
    }

    public static func defaultBudget(available: UInt64 = SplatBudget.availableMemory()) -> UInt64 {
        min(1_536 * 1_048_576, available / 5 * 2)
    }

    /// JPEG or PNG via ImageIO, decoded directly at the working width.
    public static func decode(_ url: URL, width: Int) throws -> ColorImage {
        if url.pathExtension.lowercased() == "ppm" { return try decodePPM(url, width: width) }
        #if canImport(ImageIO)
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
              let props = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
              let fullWidth = props[kCGImagePropertyPixelWidth] as? Int,
              let fullHeight = props[kCGImagePropertyPixelHeight] as? Int else {
            throw ReadError.unreadable(url.lastPathComponent)
        }
        let factor = max(1, fullWidth / width)
        let w = fullWidth / factor, h = fullHeight / factor
        let options: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceThumbnailMaxPixelSize: max(w, h),
            kCGImageSourceCreateThumbnailWithTransform: false,
        ]
        guard let image = CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary),
              let space = CGColorSpace(name: CGColorSpace.sRGB) else {
            throw ReadError.unreadable(url.lastPathComponent)
        }
        var bytes = [UInt8](repeating: 0, count: w * h * 4)
        let drawn = bytes.withUnsafeMutableBytes { buffer -> Bool in
            guard let context = CGContext(data: buffer.baseAddress, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
                                          space: space, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { return false }
            context.interpolationQuality = .high
            context.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
            return true
        }
        guard drawn else { throw ReadError.unreadable(url.lastPathComponent) }
        var rgb = [Float](repeating: 0, count: w * h * 3)
        for i in 0..<(w * h) {
            rgb[i * 3] = Float(bytes[i * 4]) / 255
            rgb[i * 3 + 1] = Float(bytes[i * 4 + 1]) / 255
            rgb[i * 3 + 2] = Float(bytes[i * 4 + 2]) / 255
        }
        return ColorImage(width: w, height: h, rgb: rgb)
        #else
        throw ReadError.unsupported
        #endif
    }

    /// Binary PPM (P6, 8 bit), box-filtered to `width`: test data on Linux,
    /// where no JPEG decoder exists.
    static func decodePPM(_ url: URL, width: Int) throws -> ColorImage {
        let data = [UInt8](try Data(contentsOf: url))
        var fields: [Int] = [], at = 2
        guard data.count > 11, data[0] == 0x50, data[1] == 0x36 else { throw ReadError.unreadable(url.lastPathComponent) }
        while fields.count < 3, at < data.count {
            while at < data.count, data[at] <= 0x20 { at += 1 }
            var value = 0
            while at < data.count, data[at] >= 0x30, data[at] <= 0x39 { value = value * 10 + Int(data[at] - 0x30); at += 1 }
            fields.append(value)
        }
        at += 1
        guard fields.count == 3, fields[0] > 0, fields[1] > 0, fields[2] == 255, data.count >= at + fields[0] * fields[1] * 3 else {
            throw ReadError.unreadable(url.lastPathComponent)
        }
        let (fw, fh) = (fields[0], fields[1]), factor = max(1, fw / max(1, width)), w = fw / factor, h = fh / factor
        var rgb = [Float](repeating: 0, count: w * h * 3)
        let scale = 1 / (255 * Float(factor * factor))
        for y in 0..<(h * factor) {
            for x in 0..<(w * factor) {
                let o = (y / factor * w + x / factor) * 3, i = at + (y * fw + x) * 3
                for c in 0..<3 { rgb[o + c] += Float(data[i + c]) * scale }
            }
        }
        return ColorImage(width: w, height: h, rgb: rgb)
    }
}
