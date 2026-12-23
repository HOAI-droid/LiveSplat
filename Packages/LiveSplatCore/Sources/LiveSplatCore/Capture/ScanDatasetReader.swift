// Reads the scans of the capture app (Nerfstudio transforms.json) and writes corrected poses back.

import Foundation

/// One keyframe as listed in transforms.json.
public struct ScanFrameInfo: Sendable {
    public var imagePath: String
    public var cameraToWorld: Pose
    /// Intrinsics of the stored image (full resolution).
    public var intrinsics: CameraIntrinsics
    /// LiDAR depth (16-bit PNG, millimeters) and confidence, if stored.
    public var depthPath: String? = nil
    public var confidencePath: String? = nil
    /// People to leave out (E67); nil if there are none in this image.
    public var maskPath: String? = nil
    /// Motion blur estimated while capturing (pixels of the stored image), nil if unknown.
    public var blurPixels: Float? = nil
    /// Which recording of the scan the image comes from (0 = first, E84).
    public var session = 0
}

public enum ScanDatasetReader {
    public enum ReadError: Error, CustomStringConvertible {
        case malformed(String)
        public var description: String {
            switch self { case .malformed(let why): return "scan not readable: \(why)" }
        }
    }

    /// Frames of a Nerfstudio dataset written by the capture app, sorted by path.
    /// `arkit`: ARKit's poses (arkit_transform_matrix, if a correction was written) instead of the current ones.
    public static func frames(root: URL, arkit: Bool = false) throws -> [ScanFrameInfo] {
        let json = try JSONSerialization.jsonObject(with: Data(contentsOf: root.appendingPathComponent("transforms.json")))
        guard let object = json as? [String: Any], let raw = object["frames"] as? [[String: Any]] else {
            throw ReadError.malformed("transforms.json without frames")
        }
        func number(_ entry: [String: Any], _ key: String) -> Float? {
            for source in [entry, object] {
                if let d = source[key] as? Double { return Float(d) }
                if let i = source[key] as? Int { return Float(i) }
            }
            return nil
        }
        return try raw.map { entry -> ScanFrameInfo in
            guard let path = entry["file_path"] as? String,
                  let rows = (arkit ? entry["arkit_transform_matrix"] as? [[Double]] : nil) ?? entry["transform_matrix"] as? [[Double]],
                  rows.count == 4, rows.allSatisfy({ $0.count == 4 }),
                  let fx = number(entry, "fl_x"), let fy = number(entry, "fl_y"),
                  let cx = number(entry, "cx"), let cy = number(entry, "cy"),
                  let w = number(entry, "w"), let h = number(entry, "h") else {
                throw ReadError.malformed("frame without image, pose or intrinsics")
            }
            let m = rows.map { $0.map(Float.init) }
            let pose = Pose(c0: SIMD4(m[0][0], m[1][0], m[2][0], m[3][0]), c1: SIMD4(m[0][1], m[1][1], m[2][1], m[3][1]),
                            c2: SIMD4(m[0][2], m[1][2], m[2][2], m[3][2]), c3: SIMD4(m[0][3], m[1][3], m[2][3], m[3][3]))
            return ScanFrameInfo(imagePath: path, cameraToWorld: pose,
                                 intrinsics: CameraIntrinsics(fx: fx, fy: fy, cx: cx, cy: cy, width: Int(w), height: Int(h)),
                                 depthPath: entry["depth_file_path"] as? String,
                                 confidencePath: entry["confidence_file_path"] as? String,
                                 maskPath: (entry["mask_path"] as? String).flatMap { $0 == blankMask ? nil : $0 },
                                 blurPixels: number(entry, "livesplat_blur_px"),
                                 session: entry[NerfstudioDatasetWriter.sessionKey] as? Int ?? 0)
        }
        .sorted { $0.imagePath < $1.imagePath }
    }

    /// Writes corrected camera-to-world poses into transforms.json (matched
    /// by file_path); the first correction keeps ARKit's pose as
    /// arkit_transform_matrix.
    public static func writePoses(root: URL, frames: [ScanFrameInfo]) throws {
        let url = root.appendingPathComponent("transforms.json")
        guard var object = try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any],
              var raw = object["frames"] as? [[String: Any]] else { throw ReadError.malformed("transforms.json without frames") }
        let byPath = Dictionary(frames.map { ($0.imagePath, $0.cameraToWorld) }, uniquingKeysWith: { a, _ in a })
        for i in raw.indices {
            guard let path = raw[i]["file_path"] as? String, let pose = byPath[path] else { continue }
            if raw[i]["arkit_transform_matrix"] == nil { raw[i]["arkit_transform_matrix"] = raw[i]["transform_matrix"] }
            raw[i]["transform_matrix"] = pose.rows.map { $0.map(Double.init) }
        }
        object["frames"] = raw
        let data = try JSONSerialization.data(withJSONObject: object, options: [.prettyPrinted, .sortedKeys])
        try data.write(to: url, options: .atomic)
    }

    // MARK: People (E67)

    /// Mask shared by all images without people. Nerfstudio wants a mask
    /// for every image or for none.
    static let blankMask = "masks/none.png"
    static let peopleKey = "livesplat_images_with_people"

    /// Number of images with people, nil if nobody has looked for them yet.
    public static func imagesWithPeople(root: URL) -> Int? {
        guard let data = try? Data(contentsOf: root.appendingPathComponent("transforms.json")),
              let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return nil }
        return object[peopleKey] as? Int
    }

    /// Lists the masks (image path -> mask path, files already written) in
    /// transforms.json; nil takes all masks out again and deletes them.
    public static func writeMasks(root: URL, _ masks: [String: String]?) throws {
        let url = root.appendingPathComponent("transforms.json")
        guard var object = try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any],
              var raw = object["frames"] as? [[String: Any]] else { throw ReadError.malformed("transforms.json without frames") }
        if let masks, !masks.isEmpty {
            guard let w = (raw.first?["w"] ?? object["w"]) as? Int, let h = (raw.first?["h"] ?? object["h"]) as? Int else {
                throw ReadError.malformed("image size missing")
            }
            try PersonMask(width: w, height: h, hidden: .init(repeating: false, count: w * h)).png.write(to: root.appendingPathComponent(blankMask))
        }
        for i in raw.indices {
            let path = raw[i]["file_path"] as? String ?? ""
            raw[i]["mask_path"] = masks.flatMap { $0.isEmpty ? nil : $0[path] ?? blankMask }
        }
        object["frames"] = raw
        object[peopleKey] = masks?.count
        try JSONSerialization.data(withJSONObject: object, options: [.prettyPrinted, .sortedKeys]).write(to: url, options: .atomic)
        if masks?.isEmpty ?? true { try? FileManager.default.removeItem(at: root.appendingPathComponent("masks")) }
    }

    /// How the capture app recorded the scan, nil for scans from elsewhere.
    public static func metadata(root: URL) -> CaptureMetadata? {
        guard let data = try? Data(contentsOf: root.appendingPathComponent("transforms.json")),
              let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let meta = object["livesplat"], let raw = try? JSONSerialization.data(withJSONObject: meta) else { return nil }
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        return try? decoder.decode(CaptureMetadata.self, from: raw)
    }

    /// Scan mode recorded by the capture app, if any.
    public static func mode(root: URL) -> ScanMode? {
        guard let data = try? Data(contentsOf: root.appendingPathComponent("transforms.json")),
              let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let meta = object["livesplat"] as? [String: Any], let raw = meta["mode"] as? String else { return nil }
        return ScanMode(rawValue: raw)
    }
}
