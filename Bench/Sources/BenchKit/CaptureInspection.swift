// Checks of a dataset written by the capture app (M1 acceptance):
// completeness, keyframe spacing, blur, exposure lock, start points, and a
// depth-over-color overlay to judge the registration of LiDAR and image.

import Foundation
import LiveSplatCore

public struct CaptureInspection: Codable, Sendable {
    public var dataset: String
    public var frames: Int
    public var imageSize: [Int]
    public var framesWithDepth: Int
    public var framesWithConfidence: Int
    public var missingFiles: [String]
    public var durationSeconds: Double?
    public var keyframesPerSecond: Double?
    public var medianStepMeters: Double?
    public var maxStepMeters: Double?
    public var medianStepDegrees: Double?
    public var medianBlurPixels: Double?
    public var maxBlurPixels: Double?
    public var pathLengthMeters: Double
    public var startPoints: Int?
    public var exposureLocked: Bool
    public var mode: String?
    public var quality: String?
    public var device: String?

    public static func inspect(_ root: URL) throws -> CaptureInspection {
        let url = root.appendingPathComponent("transforms.json")
        guard let json = try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any],
              let rawFrames = json["frames"] as? [[String: Any]] else {
            throw BenchDataset.LoadError.malformed(url, "expected 'frames'")
        }
        let fm = FileManager.default
        var missing: [String] = []
        var poses: [Pose] = []
        var timestamps: [Double] = []
        var blurs: [Double] = []
        var depthCount = 0, confidenceCount = 0
        for frame in rawFrames {
            for key in ["file_path", "depth_file_path", "confidence_file_path"] {
                guard let path = frame[key] as? String else { continue }
                if key == "depth_file_path" { depthCount += 1 }
                if key == "confidence_file_path" { confidenceCount += 1 }
                if !fm.fileExists(atPath: root.appendingPathComponent(path).path) { missing.append(path) }
            }
            if let m = frame["transform_matrix"] as? [[Double]], let pose = pose(fromRows: m) { poses.append(pose) }
            if let t = frame["timestamp"] as? Double { timestamps.append(t) }
            if let b = frame["livesplat_blur_px"] as? Double { blurs.append(b) }
        }
        let steps = zip(poses, poses.dropFirst()).map { (Double($0.distance(to: $1)), Double($0.rotationAngle(to: $1)) * 180 / .pi) }
        let duration = timestamps.count > 1 ? timestamps.max()! - timestamps.min()! : nil
        let meta = json["livesplat"] as? [String: Any]
        var startPoints: Int?
        if let ply = json["ply_file_path"] as? String {
            startPoints = plyVertexCount(root.appendingPathComponent(ply))
            if startPoints == nil { missing.append(ply) }
        }
        return CaptureInspection(
            dataset: root.lastPathComponent,
            frames: rawFrames.count,
            imageSize: [json["w"] as? Int ?? 0, json["h"] as? Int ?? 0],
            framesWithDepth: depthCount,
            framesWithConfidence: confidenceCount,
            missingFiles: missing,
            durationSeconds: duration,
            keyframesPerSecond: duration.flatMap { $0 > 0 ? Double(rawFrames.count - 1) / $0 : nil },
            medianStepMeters: median(steps.map(\.0)),
            maxStepMeters: steps.map(\.0).max(),
            medianStepDegrees: median(steps.map(\.1)),
            medianBlurPixels: median(blurs),
            maxBlurPixels: blurs.max(),
            pathLengthMeters: steps.map(\.0).reduce(0, +),
            startPoints: startPoints,
            exposureLocked: meta?["exposureDurationSeconds"] != nil,
            mode: meta?["mode"] as? String,
            quality: meta?["quality"] as? String,
            device: meta?["device"] as? String
        )
    }

    public var problems: [String] {
        var list: [String] = []
        if frames < 2 { list.append("weniger als 2 Keyframes") }
        if !missingFiles.isEmpty { list.append("\(missingFiles.count) Dateien fehlen") }
        if framesWithDepth < frames { list.append("\(frames - framesWithDepth) Keyframes ohne Tiefe") }
        if !exposureLocked { list.append("Belichtung wurde nicht fixiert") }
        if (startPoints ?? 0) == 0 { list.append("keine Startpunkte") }
        return list
    }

    public func text() -> String {
        func f(_ v: Double?, _ digits: Int = 2) -> String { v.map { String(format: "%.\(digits)f", $0) } ?? "–" }
        var lines = [
            "Datensatz        \(dataset) (\(mode ?? "?"), \(quality ?? "?"), \(device ?? "?"))",
            "Keyframes        \(frames), Bild \(imageSize[0]) × \(imageSize[1]), mit Tiefe \(framesWithDepth), mit Konfidenz \(framesWithConfidence)",
            "Dauer            \(f(durationSeconds, 1)) s, \(f(keyframesPerSecond, 1)) Keyframes/s, Weg \(f(pathLengthMeters)) m",
            "Abstand          Median \(f(medianStepMeters, 3)) m / \(f(medianStepDegrees, 1))°, max \(f(maxStepMeters, 3)) m",
            "Unschärfe        Median \(f(medianBlurPixels)) px, max \(f(maxBlurPixels)) px",
            "Startpunkte      \(startPoints.map(String.init) ?? "–")",
            "Belichtung fix   \(exposureLocked ? "ja" : "nein")",
        ]
        lines.append(problems.isEmpty ? "Ergebnis         in Ordnung" : "Probleme         " + problems.joined(separator: "; "))
        return lines.joined(separator: "\n")
    }

    static func pose(fromRows m: [[Double]]) -> Pose? {
        guard m.count >= 3, m.allSatisfy({ $0.count == 4 }) else { return nil }
        func col(_ c: Int) -> SIMD4<Float> {
            SIMD4(Float(m[0][c]), Float(m[1][c]), Float(m[2][c]), m.count > 3 ? Float(m[3][c]) : (c == 3 ? 1 : 0))
        }
        return Pose(c0: col(0), c1: col(1), c2: col(2), c3: col(3))
    }

    static func median(_ values: [Double]) -> Double? {
        guard !values.isEmpty else { return nil }
        return values.sorted()[values.count / 2]
    }

    static func plyVertexCount(_ url: URL) -> Int? {
        guard let handle = try? FileHandle(forReadingFrom: url),
              let head = try? handle.read(upToCount: 1024) else { return nil }
        let text = String(decoding: head, as: UTF8.self)
        guard let line = text.split(separator: "\n").first(where: { $0.hasPrefix("element vertex ") }) else { return nil }
        return Int(line.dropFirst("element vertex ".count))
    }
}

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

/// Color image with the LiDAR depth blended on top (nearest neighbor), so
/// misregistration shows up as color fringes at object edges.
public enum DepthOverlay {
    public static func render(image: RGBImage, depthMillimeters depth: StoredPNGReader.Gray16, maxMeters: Float = 5, opacity: Float = 0.5) -> [UInt8] {
        var out = [UInt8](repeating: 0, count: image.width * image.height * 3)
        for y in 0..<image.height {
            let dy = min(y * depth.height / image.height, depth.height - 1)
            for x in 0..<image.width {
                let dx = min(x * depth.width / image.width, depth.width - 1)
                let mm = depth.values[dy * depth.width + dx]
                let i = (y * image.width + x) * 3
                let base = SIMD3(image.pixels[i], image.pixels[i + 1], image.pixels[i + 2])
                let mixed: SIMD3<Float>
                if mm == 0 {
                    mixed = base * 0.5 // no measurement: darkened
                } else {
                    let color = colormap(min(Float(mm) / 1000 / maxMeters, 1))
                    mixed = base * (1 - opacity) + color * opacity
                }
                out[i] = UInt8(min(max(mixed.x, 0), 1) * 255)
                out[i + 1] = UInt8(min(max(mixed.y, 0), 1) * 255)
                out[i + 2] = UInt8(min(max(mixed.z, 0), 1) * 255)
            }
        }
        return out
    }

    /// Repeating hue bands every 0.5 m (at 5 m range) make depth edges easy to see.
    static func colormap(_ t: Float) -> SIMD3<Float> {
        let hue = (t * 10).truncatingRemainder(dividingBy: 1) * 6
        let x = 1 - abs(hue.truncatingRemainder(dividingBy: 2) - 1)
        switch Int(hue) {
        case 0: return [1, x, 0]
        case 1: return [x, 1, 0]
        case 2: return [0, 1, x]
        case 3: return [0, x, 1]
        case 4: return [x, 0, 1]
        default: return [1, 0, x]
        }
    }
}
