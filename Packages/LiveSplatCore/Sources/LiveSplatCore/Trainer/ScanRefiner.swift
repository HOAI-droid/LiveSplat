// Refinement after the scan (M4 in the app): loads the keyframes of a saved
// scan at the working resolution, starts from its instant splats and trains
// within a time budget, then writes trained_splats.ply next to the dataset.
//
// The GPU trainer is used where available, but only after a self-check: one
// patch rendered on the GPU must match the CPU reference. Otherwise the CPU
// trainer runs (slower, same math). Reading transforms.json and the training
// loop are platform independent; decoding JPEG needs ImageIO (Apple).

import Foundation
#if canImport(ImageIO)
import CoreGraphics
import ImageIO
#endif

/// One keyframe as listed in transforms.json.
public struct ScanFrameInfo: Sendable {
    public var imagePath: String
    public var cameraToWorld: Pose
    /// Intrinsics of the stored image (full resolution).
    public var intrinsics: CameraIntrinsics
    /// LiDAR depth (16-bit PNG, millimeters) and confidence, if stored.
    public var depthPath: String? = nil
    public var confidencePath: String? = nil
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
                                 confidencePath: entry["confidence_file_path"] as? String)
        }
        .sorted { $0.imagePath < $1.imagePath }
    }

    /// Scan mode recorded by the capture app, if any.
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

    public static func mode(root: URL) -> ScanMode? {
        guard let data = try? Data(contentsOf: root.appendingPathComponent("transforms.json")),
              let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let meta = object["livesplat"] as? [String: Any], let raw = meta["mode"] as? String else { return nil }
        return ScanMode(rawValue: raw)
    }
}

public final class ScanRefiner: @unchecked Sendable {
    public enum Backend: String, Codable, Sendable {
        case cpu, metal
    }

    public enum Phase: String, Codable, Sendable {
        /// Correcting the keyframe poses with loop closures (E61).
        case aligning
        /// Setting instant splats again at the working width.
        case rebuilding
        case training
    }

    public struct Parameters: Sendable {
        /// Training time budget (the concept's target: at most 60 to 90 s).
        public var seconds: Double = 60
        public var maxSteps = 5000
        /// Target working width; nil = by the scan's mode (rooms 960 px,
        /// components 1920 px, E60). The width actually used also depends on
        /// the stored image size and on `imageBudgetBytes`.
        public var workingWidth: Int?
        /// Width for the CPU trainer (fallback without a working GPU; CPU
        /// steps at larger widths would be too slow).
        public var cpuWorkingWidth = 480
        /// Memory for the camera images; nil = min(1.5 GB, 40 % of the memory available).
        public var imageBudgetBytes: UInt64?
        /// Rebuild the instant splats at the working width from the stored
        /// keyframes and depth before training, when it is wider than the
        /// live pipeline (more and finer splats); needs depth in the dataset.
        public var rebuildSplats = true
        /// Correct ARKit's drift with loop closures on the stored depth
        /// before rebuilding and training (E61); the corrected poses are
        /// written to transforms.json (ARKit's kept as arkit_transform_matrix).
        public var refinePoses = true
        public var poseRefiner = PoseRefiner.Parameters()
        /// Camera shift above which the splats are set again from the
        /// corrected poses, even at the live working width.
        public var rebuildAboveShift: Float = 0.01
        /// Depth upsampling for the rebuild (the app passes the GPU backend).
        public var depth: DepthBackend?
        /// Prefer the GPU (after the self-check).
        public var useGPU = true
        /// Scale the training patches with the working width (64 px at
        /// 480), so a step covers the same part of the scene (E60).
        public var scalePatches = true
        public var training = SplatTrainer.Parameters()
        /// If set, the splats training starts from are written here (for
        /// before/after comparisons in the bench).
        public var startCloudURL: URL?
        public init() {}
    }

    /// Training parameters for images of `width` (patch size scaled, E60).
    func training(width: Int) -> SplatTrainer.Parameters {
        var t = parameters.training
        if parameters.scalePatches, t.patchesPerStep > 0 {
            t.patchSize = max(t.patchSize, t.patchSize * width / LiveInstantSplats.workingWidth)
        }
        return t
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

    public static func defaultImageBudget(available: UInt64 = SplatBudget.availableMemory()) -> UInt64 {
        min(1_536 * 1_048_576, available / 5 * 2)
    }

    public struct Progress: Sendable {
        public var step: Int
        public var seconds: Double
        /// 0...1 of the time budget (or of maxSteps, whichever is nearer).
        public var fraction: Double
        public var loss: Float
        public var backend: Backend
        public var phase: Phase = .training
    }

    public struct Summary: Codable, Sendable {
        public var steps: Int
        public var seconds: Double
        public var backend: Backend
        public var keyframes: Int
        public var splatsBefore: Int
        public var splatsAfter: Int
        public var finalLoss: Float
        /// Why the GPU was not used, if it was not.
        public var gpuNote: String?
        public var cancelled: Bool
        /// Width of the training images and whether the splats were set again at it.
        public var workingWidth: Int?
        public var rebuilt: Bool?
        public var rebuildSeconds: Double?
        /// Pose correction: accepted loops and largest camera shift (m).
        public var poseLoops: Int?
        public var poseShift: Float?
    }

    public enum RefineError: Error, CustomStringConvertible {
        case noInstantSplats, noFrames, imageUnreadable(String), unsupported
        public var description: String {
            switch self {
            case .noInstantSplats: return "Der Scan hat keine Instant-Splats."
            case .noFrames: return "Der Scan hat keine Keyframes."
            case .imageUnreadable(let path): return "Bild nicht lesbar: \(path)"
            case .unsupported: return "Bilder können auf dieser Plattform nicht gelesen werden."
            }
        }
    }

    public static let resultFile = "trained_splats.ply"
    public static let summaryFile = "refinement.json"

    /// Decodes an image file to the given width (height follows the aspect ratio).
    public typealias ImageLoader = @Sendable (URL, Int) throws -> ColorImage

    public let scan: URL
    public var parameters: Parameters
    private let loadImage: ImageLoader

    public init(scan: URL, parameters: Parameters = .init(), loadImage: ImageLoader? = nil) {
        self.scan = scan
        self.parameters = parameters
        self.loadImage = loadImage ?? Self.decode
    }

    /// Trained splats of a scan, if refined before.
    public static func result(in scan: URL) -> URL? {
        let url = scan.appendingPathComponent(resultFile)
        return FileManager.default.fileExists(atPath: url.path) ? url : nil
    }

    /// Target width for this scan: the parameter, else by its mode.
    public var targetWidth: Int {
        parameters.workingWidth ?? Self.workingWidth(for: ScanDatasetReader.mode(root: scan) ?? .room)
    }

    /// Keyframes as training views at `width` (default: the target width).
    public func views(width: Int? = nil) throws -> [TrainingView] {
        let frames = try ScanDatasetReader.frames(root: scan)
        guard !frames.isEmpty else { throw RefineError.noFrames }
        return try frames.map { try view(frame: $0, width: width ?? targetWidth) }
    }

    private func view(frame: ScanFrameInfo, width: Int) throws -> TrainingView {
        let image = try loadImage(scan.appendingPathComponent(frame.imagePath), width)
        let k = frame.intrinsics.scaled(toWidth: image.width, height: image.height)
        return TrainingView(image: image, camera: RenderCamera(pose: frame.cameraToWorld, intrinsics: k, near: 0.05))
    }

    /// Trains and writes the result. `progress` is called after each chunk of
    /// steps on the calling thread; returning false stops early (the result
    /// so far is still written).
    @discardableResult
    public func run(progress: (Progress) -> Bool = { _ in true }) throws -> Summary {
        let startURL = scan.appendingPathComponent(NerfstudioDatasetWriter.instantSplatsFile)
        guard FileManager.default.fileExists(atPath: startURL.path) else { throw RefineError.noInstantSplats }
        let instant = try GaussianPLY.read(contentsOf: startURL)
        var frames = try ScanDatasetReader.frames(root: scan)
        guard !frames.isEmpty else { throw RefineError.noFrames }
        let p = parameters
        let clock = ContinuousClock()

        // Loop closure on the stored depth (E61).
        var poseLoops: Int?, poseShift: Float?
        if p.refinePoses, frames.allSatisfy({ $0.depthPath != nil }) {
            guard progress(Progress(step: 0, seconds: 0, fraction: 0, loss: 0, backend: .cpu, phase: .aligning)) else {
                return try finish(cloud: instant, trainer: nil, steps: 0, seconds: 0, loss: 0, keyframes: frames.count,
                                  splatsBefore: instant.count, width: LiveInstantSplats.workingWidth, rebuilt: false,
                                  rebuildSeconds: nil, cancelled: true)
            }
            let result = try correctPoses()
            poseLoops = result.loops.count
            poseShift = result.maxShift
            frames = try ScanDatasetReader.frames(root: scan)
        }
        let posesMoved = (poseShift ?? 0) > p.rebuildAboveShift

        // Working width: target by mode, reduced until the images fit (E60).
        let budget = p.imageBudgetBytes ?? Self.defaultImageBudget()
        let full = frames[0].intrinsics
        let gpuWidth = Self.plannedWidth(fullWidth: full.width, fullHeight: full.height, target: targetWidth,
                                         keyframes: frames.count, budgetBytes: budget, bytesPerPixel: 6)

        // Finer instant splats at the working width, if the dataset has depth.
        var start = instant
        var rebuilt = false, rebuildSeconds = 0.0
        if p.rebuildSplats, gpuWidth > LiveInstantSplats.workingWidth || posesMoved, frames.allSatisfy({ $0.depthPath != nil }) {
            let began = clock.now
            var stopped = false
            let cloud = try rebuild(frames: frames, width: gpuWidth) { done in
                let fraction = Double(done) / Double(frames.count)
                let ok = progress(Progress(step: 0, seconds: Self.seconds(began.duration(to: clock.now)), fraction: fraction,
                                           loss: 0, backend: .cpu, phase: .rebuilding))
                if !ok { stopped = true }
                return ok
            }
            rebuildSeconds = Self.seconds(began.duration(to: clock.now))
            if stopped {
                // Cancelled while setting splats: keep the instant splats, train nothing.
                return try finish(cloud: instant, trainer: nil, steps: 0, seconds: 0, loss: 0, keyframes: frames.count,
                                  splatsBefore: instant.count, width: gpuWidth, rebuilt: false, rebuildSeconds: rebuildSeconds, cancelled: true,
                                  poseLoops: poseLoops, poseShift: poseShift)
            }
            if cloud.count > 0 {
                start = cloud
                rebuilt = true
            }
        }

        if let url = p.startCloudURL {
            try GaussianPLY.write(start).write(to: url)
        }
        var trainer = try makeTrainer(start: start, frames: frames, gpuWidth: gpuWidth)
        let began = clock.now
        var seconds = 0.0, loss: Float = 0, cancelled = false
        var chunk = 5
        while trainer.step < p.maxSteps && seconds < p.seconds {
            let t0 = clock.now
            loss = try trainer.train(steps: min(chunk, p.maxSteps - trainer.step))
            let dt = Self.seconds(t0.duration(to: clock.now))
            seconds = Self.seconds(began.duration(to: clock.now))
            // About two progress reports per second.
            chunk = max(1, min(50, Int(Double(chunk) * 0.5 / max(dt, 1e-3))))
            let fraction = min(1, max(seconds / p.seconds, Double(trainer.step) / Double(p.maxSteps)))
            if !progress(Progress(step: trainer.step, seconds: seconds, fraction: fraction, loss: loss, backend: trainer.backend)) {
                cancelled = true
                break
            }
        }
        return try finish(cloud: try trainer.cloud(), trainer: trainer, steps: trainer.step, seconds: seconds, loss: loss,
                          keyframes: frames.count, splatsBefore: start.count, width: trainer.width, rebuilt: rebuilt,
                          rebuildSeconds: rebuilt ? rebuildSeconds : nil, cancelled: cancelled,
                          poseLoops: poseLoops, poseShift: poseShift)
    }

    private func finish(cloud: GaussianCloud, trainer: Trainer?, steps: Int, seconds: Double, loss: Float, keyframes: Int,
                        splatsBefore: Int, width: Int, rebuilt: Bool, rebuildSeconds: Double?, cancelled: Bool,
                        poseLoops: Int? = nil, poseShift: Float? = nil) throws -> Summary {
        try GaussianPLY.write(cloud).write(to: scan.appendingPathComponent(Self.resultFile), options: .atomic)
        let summary = Summary(steps: steps, seconds: seconds, backend: trainer?.backend ?? .cpu, keyframes: keyframes,
                              splatsBefore: splatsBefore, splatsAfter: cloud.count, finalLoss: loss,
                              gpuNote: trainer?.gpuNote, cancelled: cancelled,
                              workingWidth: width, rebuilt: rebuilt, rebuildSeconds: rebuildSeconds,
                              poseLoops: poseLoops, poseShift: poseShift)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(summary).write(to: scan.appendingPathComponent(Self.summaryFile), options: .atomic)
        return summary
    }

    /// Instant splats from the stored keyframes at `width`: LiDAR depth with
    /// the edge filter (E59), upsampled to the image, one keyframe at a time.
    /// `progress(done)` returning false stops after that keyframe.
    func rebuild(frames: [ScanFrameInfo], width: Int, progress: (Int) -> Bool) throws -> GaussianCloud {
        let mode = ScanDatasetReader.mode(root: scan) ?? .room
        let backend = parameters.depth ?? .cpu(parameters: LiveInstantSplats.depthParameters(maxDepth: mode.maxDepthMeters))
        var instant = InstantSplatter.Parameters()
        instant.maxSplats = min(instant.maxSplats, SplatBudget.current().maxSplats)
        var splatter = InstantSplatter(parameters: instant)
        let filter = DepthEdgeFilter()
        for (i, frame) in frames.enumerated() {
            guard frame.depthPath != nil else { continue }
            // Image decoding and GPU depth leave autoreleased objects: one pool per keyframe.
            let stop = try drainingPool { () throws -> Bool in
                let image = try loadImage(scan.appendingPathComponent(frame.imagePath), width)
                let k = frame.intrinsics.scaled(toWidth: image.width, height: image.height)
                let (depth, confidence) = try loadDepth(frame, maxDepth: mode.maxDepthMeters)
                let raw = filter.apply(depth, confidence: confidence).0
                let dense = backend.upsample(raw, confidence, image.luma)
                splatter.add(InstantKeyframe(color: image, depth: dense, intrinsics: k, cameraToWorld: frame.cameraToWorld))
                return !progress(i + 1)
            }
            if stop { break }
        }
        return splatter.cloud
    }

    /// Corrects the keyframe poses with loop closures (E61), always starting
    /// from ARKit's poses, and writes them to transforms.json (also usable by
    /// desktop trainers reading the Nerfstudio format).
    @discardableResult
    public func correctPoses() throws -> PoseRefiner.Result {
        var frames = try ScanDatasetReader.frames(root: scan, arkit: true)
        guard !frames.isEmpty, frames.allSatisfy({ $0.depthPath != nil }) else { throw RefineError.noFrames }
        let inputs = try frames.map { f -> PoseRefiner.Input in
            let (depth, confidence) = try loadDepth(f, maxDepth: .infinity)
            return PoseRefiner.Input(depth: depth, confidence: confidence, intrinsics: f.intrinsics, cameraToWorld: f.cameraToWorld)
        }
        let result = PoseRefiner(parameters: parameters.poseRefiner).refine(inputs)
        for i in frames.indices { frames[i].cameraToWorld = result.poses[i] }
        try ScanDatasetReader.writePoses(root: scan, frames: frames)
        return result
    }

    /// Stored LiDAR depth (meters, 0 beyond `maxDepth`) and confidence of a keyframe.
    func loadDepth(_ frame: ScanFrameInfo, maxDepth: Float) throws -> (DepthMap, ConfidenceMap?) {
        guard let depthPath = frame.depthPath else { throw RefineError.noFrames }
        let stored = try StoredPNGReader.gray16(Data(contentsOf: scan.appendingPathComponent(depthPath)))
        let scale = Float(NerfstudioDatasetWriter.depthUnitScaleFactor)
        var meters = stored.values.map { Float($0) * scale }
        for j in meters.indices where meters[j] > maxDepth { meters[j] = 0 }
        var confidence: ConfidenceMap?
        if let path = frame.confidencePath {
            let c = try StoredPNGReader.gray8(Data(contentsOf: scan.appendingPathComponent(path)))
            confidence = ConfidenceMap(width: c.width, height: c.height, values: c.values)
        }
        return (DepthMap(width: stored.width, height: stored.height, meters: meters), confidence)
    }

    static func seconds(_ d: Duration) -> Double {
        Double(d.components.seconds) + Double(d.components.attoseconds) / 1e18
    }

    // MARK: Backends

    /// CPU or GPU trainer behind one interface.
    struct Trainer {
        var backend: Backend
        var gpuNote: String?
        var width: Int
        var cpu: SplatTrainer?
        #if canImport(Metal)
        var gpu: MetalSplatTrainer?
        #endif

        var step: Int {
            #if canImport(Metal)
            if let gpu { return gpu.step }
            #endif
            return cpu?.step ?? 0
        }

        /// Returns the loss of the last step (CPU) or 0 (GPU, not read back).
        mutating func train(steps: Int) throws -> Float {
            #if canImport(Metal)
            if let gpu {
                try gpu.train(steps: steps)
                return 0
            }
            #endif
            return cpu!.train(steps: steps).loss
        }

        func cloud() throws -> GaussianCloud {
            #if canImport(Metal)
            if let gpu { return gpu.cloud }
            #endif
            return cpu!.cloud
        }
    }

    /// GPU trainer at `gpuWidth` (images loaded one at a time into fp16),
    /// after the self-check; otherwise the CPU trainer at `cpuWorkingWidth`.
    func makeTrainer(start: GaussianCloud, frames: [ScanFrameInfo], gpuWidth: Int) throws -> Trainer {
        var note: String? = parameters.useGPU ? nil : "GPU abgeschaltet"
        #if canImport(Metal)
        if parameters.useGPU {
            do {
                // Cameras at the size the decoder produces for this width.
                let probe = try view(frame: frames[0], width: gpuWidth)
                let size = probe.camera.intrinsics
                let cameras = frames.map { f in
                    RenderCamera(pose: f.cameraToWorld, intrinsics: f.intrinsics.scaled(toWidth: size.width, height: size.height), near: 0.05)
                }
                let gpu = try MetalSplatTrainer(cloud: start, cameras: cameras, parameters: training(width: size.width)) { i in
                    i == 0 ? probe.image : try self.view(frame: frames[i], width: gpuWidth).image
                }
                let deviation = try Self.selfCheck(gpu, start: start, cameras: cameras)
                if deviation < 1e-2 {
                    return Trainer(backend: .metal, gpuNote: nil, width: size.width, cpu: nil, gpu: gpu)
                }
                note = "GPU weicht von der CPU ab (\(deviation))"
            } catch {
                note = "GPU nicht verfügbar: \(error)"
            }
        }
        #else
        if parameters.useGPU { note = "kein Metal" }
        #endif
        let views = try frames.map { try view(frame: $0, width: min(gpuWidth, parameters.cpuWorkingWidth)) }
        return Trainer(backend: .cpu, gpuNote: note, width: views[0].image.width,
                       cpu: SplatTrainer(cloud: start, views: views, parameters: training(width: views[0].image.width)))
    }

    #if canImport(Metal)
    /// Largest difference between a GPU and a CPU render of one patch.
    static func selfCheck(_ gpu: MetalSplatTrainer, start: GaussianCloud, cameras: [RenderCamera]) throws -> Float {
        let view = cameras.count / 2
        let k = cameras[view].intrinsics
        let patch = DifferentiableRasterizer.Patch(x0: max(0, k.width / 2 - 48), y0: max(0, k.height / 2 - 48),
                                                   x1: min(k.width, k.width / 2 + 48), y1: min(k.height, k.height / 2 + 48))
        let rendered = try gpu.render(view: view, patch: patch)
        var normalized = start
        SplatTrainer.normalizeRotations(&normalized)
        let projected = DifferentiableRasterizer.project(normalized, camera: cameras[view])
        let cpu = DifferentiableRasterizer.forward(projected, camera: cameras[view], patch: patch)
        return zip(rendered, cpu.image).map { abs($0 - $1) }.max() ?? 0
    }
    #endif

    // MARK: Images

    /// JPEG or PNG via ImageIO, decoded directly at the working width.
    static func decode(_ url: URL, width: Int) throws -> ColorImage {
        #if canImport(ImageIO)
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
              let props = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
              let fullWidth = props[kCGImagePropertyPixelWidth] as? Int,
              let fullHeight = props[kCGImagePropertyPixelHeight] as? Int else {
            throw RefineError.imageUnreadable(url.lastPathComponent)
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
            throw RefineError.imageUnreadable(url.lastPathComponent)
        }
        var bytes = [UInt8](repeating: 0, count: w * h * 4)
        let drawn = bytes.withUnsafeMutableBytes { buffer -> Bool in
            guard let context = CGContext(data: buffer.baseAddress, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
                                          space: space, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { return false }
            context.interpolationQuality = .high
            context.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
            return true
        }
        guard drawn else { throw RefineError.imageUnreadable(url.lastPathComponent) }
        var rgb = [Float](repeating: 0, count: w * h * 3)
        for i in 0..<(w * h) {
            rgb[i * 3] = Float(bytes[i * 4]) / 255
            rgb[i * 3 + 1] = Float(bytes[i * 4 + 1]) / 255
            rgb[i * 3 + 2] = Float(bytes[i * 4 + 2]) / 255
        }
        return ColorImage(width: w, height: h, rgb: rgb)
        #else
        throw RefineError.unsupported
        #endif
    }
}
