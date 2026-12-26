// Writes a capture as a Nerfstudio dataset, the input format of splatfacto,
// gsplat's tooling and Brush (desktop references, M0/M1).
//
// Layout:
//   transforms.json
//   images/frame_00000.jpg        color, sensor orientation (landscape)
//   depth/frame_00000.png         16-bit millimeters, 0 = no measurement
//   confidence/frame_00000.png    8-bit ARKit confidence 0/1/2
//   sparse_pc.ply                 start points from high-confidence LiDAR depth
//   instant_splats.ply            instant splats of the scan (M3), Inria .ply, optional
//
// Conventions: transform_matrix is camera-to-world in OpenGL convention
// (+X right, +Y up, looking down -Z), which is exactly ARKit's camera
// transform, so no axis change happens here. World: meters, Y up, gravity
// aligned, origin where the ARKit session started. Intrinsics are stored per
// frame because autofocus can change them slightly.
//
// For metric results on the PC, disable Nerfstudio's normalization:
//   --pipeline.datamanager.dataparser.auto-scale-poses False
//   --pipeline.datamanager.dataparser.center-method none
//   --pipeline.datamanager.dataparser.orientation-method none

import Foundation

public struct CaptureMetadata: Codable, Hashable, Sendable {
    public var appVersion: String
    public var device: String
    public var mode: ScanMode
    public var quality: CaptureQuality
    public var startedAt: Date
    /// Fixed exposure after the auto phase, if it could be locked.
    public var exposureDurationSeconds: Double?
    public var iso: Float?
    public var whiteBalanceGains: [Float]?
    public var policy: KeyframePolicyRecord

    public init(appVersion: String, device: String, mode: ScanMode, quality: CaptureQuality, startedAt: Date, exposureDurationSeconds: Double? = nil, iso: Float? = nil, whiteBalanceGains: [Float]? = nil, policy: KeyframePolicy) {
        self.appVersion = appVersion
        self.device = device
        self.mode = mode
        self.quality = quality
        self.startedAt = startedAt
        self.exposureDurationSeconds = exposureDurationSeconds
        self.iso = iso
        self.whiteBalanceGains = whiteBalanceGains
        self.policy = KeyframePolicyRecord(policy)
    }
}

public struct KeyframePolicyRecord: Codable, Hashable, Sendable {
    public var minTranslationMeters: Float
    public var minRotationDegrees: Float
    public var windowSize: Int
    public var maxBlurPixels: Float

    public init(_ policy: KeyframePolicy) {
        minTranslationMeters = policy.minTranslation
        minRotationDegrees = policy.minRotationDegrees
        windowSize = policy.windowSize
        maxBlurPixels = policy.maxBlurPixels
    }
}

/// One keyframe, ready to be written.
public struct KeyframeRecord: Sendable {
    public var index: Int
    public var timestamp: Double
    public var cameraToWorld: Pose
    public var intrinsics: CameraIntrinsics
    /// Encoded color image (JPEG or PNG).
    public var image: Data
    public var imageExtension: String
    public var depth: DepthMap?
    public var confidence: ConfidenceMap?
    public var blurPixels: Float
    public var sharpness: Float?

    public init(index: Int, timestamp: Double, cameraToWorld: Pose, intrinsics: CameraIntrinsics, image: Data, imageExtension: String = "jpg", depth: DepthMap? = nil, confidence: ConfidenceMap? = nil, blurPixels: Float = 0, sharpness: Float? = nil) {
        self.index = index
        self.timestamp = timestamp
        self.cameraToWorld = cameraToWorld
        self.intrinsics = intrinsics
        self.image = image
        self.imageExtension = imageExtension
        self.depth = depth
        self.confidence = confidence
        self.blurPixels = blurPixels
        self.sharpness = sharpness
    }
}

public final class NerfstudioDatasetWriter {
    public static let depthUnitScaleFactor = 0.001
    public static let startPointsFile = "sparse_pc.ply"
    public static let instantSplatsFile = "instant_splats.ply"

    public let directory: URL
    /// Can be completed until `finish` (exposure values are known only after the lock).
    public var metadata: CaptureMetadata
    public private(set) var frameCount = 0
    private var frames: [[String: Any]] = []
    private var first: CameraIntrinsics?
    /// transforms.json of the scan being continued (E84).
    private var earlier: [String: Any]?
    /// Index of the first new keyframe, and which recording of the scan this is.
    public private(set) var firstIndex = 0
    public private(set) var session = 0

    /// Adds to a finished scan. Its files stay as they are until `finish`
    /// lists the new keyframes behind the old ones.
    public convenience init(continuing directory: URL, metadata: CaptureMetadata) throws {
        try self.init(directory: directory, metadata: metadata)
        let json = try JSONSerialization.jsonObject(with: Data(contentsOf: directory.appendingPathComponent("transforms.json")))
        guard let root = json as? [String: Any], let old = root["frames"] as? [[String: Any]] else {
            throw ScanDatasetReader.ReadError.malformed("transforms.json without frames")
        }
        earlier = root
        firstIndex = (old.compactMap { ($0["file_path"] as? String).flatMap(Self.index) }.max() ?? -1) + 1
        session = (old.compactMap { $0[Self.sessionKey] as? Int }.max() ?? 0) + 1
    }

    static let sessionKey = "livesplat_session"

    /// Number at the end of an image name: "images/frame_00012.jpg" is 12.
    private static func index(_ path: String) -> Int? {
        let name = ((path as NSString).lastPathComponent as NSString).deletingPathExtension
        return Int(String(name.reversed().prefix { $0.isNumber }.reversed()))
    }

    public init(directory: URL, metadata: CaptureMetadata) throws {
        self.directory = directory
        self.metadata = metadata
        let fm = FileManager.default
        for sub in ["images", "depth", "confidence"] {
            try fm.createDirectory(at: directory.appendingPathComponent(sub), withIntermediateDirectories: true)
        }
    }

    public static func frameName(_ index: Int) -> String {
        String(format: "frame_%05d", index)
    }

    /// Writes the files of one keyframe. Thread confinement is up to the caller.
    @discardableResult
    public func add(_ frame: KeyframeRecord) throws -> ScanFrameInfo {
        precondition(frame.cameraToWorld.isFinite, "non-finite pose")
        let name = Self.frameName(firstIndex + frame.index)
        let imagePath = "images/\(name).\(frame.imageExtension)"
        try frame.image.write(to: directory.appendingPathComponent(imagePath))

        let k = frame.intrinsics
        var entry: [String: Any] = [
            "file_path": imagePath,
            "transform_matrix": frame.cameraToWorld.rows.map { $0.map(Double.init) },
            "fl_x": Double(k.fx), "fl_y": Double(k.fy),
            "cx": Double(k.cx), "cy": Double(k.cy),
            "w": k.width, "h": k.height,
            "timestamp": frame.timestamp,
            "livesplat_blur_px": Double(frame.blurPixels),
        ]
        var info = ScanFrameInfo(imagePath: imagePath, cameraToWorld: frame.cameraToWorld, intrinsics: k)
        info.blurPixels = frame.blurPixels
        info.session = session
        if session > 0 { entry[Self.sessionKey] = session }
        if let sharpness = frame.sharpness {
            entry["livesplat_sharpness"] = Double(sharpness)
        }
        if let depth = frame.depth {
            let path = "depth/\(name).png"
            try PNGEncoder.gray16(width: depth.width, height: depth.height, pixels: depth.millimeters())
                .write(to: directory.appendingPathComponent(path))
            entry["depth_file_path"] = path
            info.depthPath = path
        }
        if let confidence = frame.confidence {
            let path = "confidence/\(name).png"
            try PNGEncoder.gray8(width: confidence.width, height: confidence.height, pixels: confidence.values)
                .write(to: directory.appendingPathComponent(path))
            entry["confidence_file_path"] = path
            info.confidencePath = path
        }
        if first == nil { first = k }
        frames.append(entry)
        frameCount += 1
        return info
    }

    /// Writes start points and transforms.json. Call once at the end.
    @discardableResult
    public func finish(startPoints: [ColoredPoint], instantSplats: GaussianCloud? = nil) throws -> URL {
        guard let first else { throw WriterError.noFrames }
        if let earlier { return try finish(earlier, startPoints: startPoints) }
        var root: [String: Any] = [
            "camera_model": "PINHOLE",
            "fl_x": Double(first.fx), "fl_y": Double(first.fy),
            "cx": Double(first.cx), "cy": Double(first.cy),
            "w": first.width, "h": first.height,
            "depth_unit_scale_factor": Self.depthUnitScaleFactor,
            "frames": frames.sorted { ($0["file_path"] as! String) < ($1["file_path"] as! String) },
        ]
        if !startPoints.isEmpty {
            try PLYWriter.pointCloud(startPoints).write(to: directory.appendingPathComponent(Self.startPointsFile))
            root["ply_file_path"] = Self.startPointsFile
        }
        if let instantSplats, instantSplats.count > 0 {
            try GaussianPLY.write(instantSplats).write(to: directory.appendingPathComponent(Self.instantSplatsFile))
        }
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        root["livesplat"] = try JSONSerialization.jsonObject(with: encoder.encode(metadata))

        let url = directory.appendingPathComponent("transforms.json")
        try JSONSerialization.data(withJSONObject: root, options: [.prettyPrinted, .sortedKeys]).write(to: url)
        return url
    }

    /// Lists the new keyframes in the transforms.json of the earlier scan.
    private func finish(_ earlier: [String: Any], startPoints: [ColoredPoint]) throws -> URL {
        var root = earlier
        let old = earlier["frames"] as? [[String: Any]] ?? []
        // Nerfstudio wants a mask for every image or for none.
        let masked = old.contains { $0["mask_path"] != nil }
        root["frames"] = old + frames.sorted { ($0["file_path"] as! String) < ($1["file_path"] as! String) }.map {
            var entry = $0
            if masked { entry["mask_path"] = ScanDatasetReader.blankMask }
            return entry
        }
        // Nobody has looked for people in the new images yet.
        root[ScanDatasetReader.peopleKey] = nil
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        var meta = root["livesplat"] as? [String: Any] ?? [:]
        meta["continued"] = (meta["continued"] as? [Any] ?? []) + [try JSONSerialization.jsonObject(with: encoder.encode(metadata))]
        root["livesplat"] = meta
        if !startPoints.isEmpty {
            let file = directory.appendingPathComponent(Self.startPointsFile)
            let before = (try? Data(contentsOf: file)).flatMap(PLYWriter.readPointCloud) ?? []
            try PLYWriter.pointCloud(before + startPoints).write(to: file, options: .atomic)
            root["ply_file_path"] = Self.startPointsFile
        }
        let url = directory.appendingPathComponent("transforms.json")
        try JSONSerialization.data(withJSONObject: root, options: [.prettyPrinted, .sortedKeys]).write(to: url, options: .atomic)
        return url
    }

    public enum WriterError: Error, CustomStringConvertible {
        case noFrames
        public var description: String { "the scan contains no keyframes" }
    }
}
