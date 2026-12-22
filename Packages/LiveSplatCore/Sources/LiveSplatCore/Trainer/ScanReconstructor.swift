// From a saved scan to the finished splats (E65), after the recording:
//
//   1. align the keyframes on image features (SceneAligner)
//   2. place start splats on the measured surfaces (InstantSplatter)
//   3. train on full images on the GPU (SceneTrainer) within a time budget
//   4. write trained_splats.ply and refinement.json next to the dataset
//
// There is no CPU trainer behind it: it would take hours on a phone. If the
// GPU renders something else than the CPU reference, the run stops with an
// error instead of delivering a broken model.

import Foundation

public final class ScanReconstructor: @unchecked Sendable {
    public enum Phase: String, Codable, Sendable { case aligning, placing, training }

    public struct Parameters: Sendable {
        /// Training time budget.
        public var seconds: Double = 300
        public var maxSteps = 30_000
        /// Width of the training images; nil = by the scan's mode.
        public var workingWidth: Int?
        /// Memory for the photos on the GPU.
        public var imageBudgetBytes: UInt64?
        public var align = true
        public var aligner = SceneAligner.Parameters()
        /// Width at which the start splats are set; training adds detail.
        public var placementWidth = 480
        public var maxSplats: Int?
        /// Depth upsampling for the start splats (the app passes the GPU backend).
        public var depth: DepthBackend?
        #if canImport(Metal)
        public var training = SceneTrainer.Parameters()
        #endif
        /// Seconds of training between two preview pictures (0 = none).
        public var previewEvery = 0.0
        /// Called before every GPU step; may block (app in the background).
        public var beforeStep: (@Sendable () -> Void)?
        /// Widen splats finer than a training pixel at the end (DetailLimit); 0 = leave them.
        public var detailLimit: Float = 1
        /// Keep every n-th keyframe out of the training (measurements only, 0 = off).
        public var holdoutEvery = 0
        public init() {}
    }

    public struct Progress: Sendable {
        public var phase: Phase
        /// 0...1 within the phase.
        public var fraction: Double
        public var step = 0
        public var seconds = 0.0
        public var splats = 0
        /// Image error of the last steps as PSNR (dB), if training.
        public var psnr: Double?
        /// The scene as it looks now, from one of the keyframes, and the
        /// clockwise quarter turns that put it upright.
        public var preview: ColorImage?
        public var previewTurns = 0

        public init(phase: Phase, fraction: Double, step: Int = 0, seconds: Double = 0, splats: Int = 0, psnr: Double? = nil,
                    preview: ColorImage? = nil, previewTurns: Int = 0) {
            self.phase = phase
            self.fraction = fraction
            self.step = step
            self.seconds = seconds
            self.splats = splats
            self.psnr = psnr
            self.preview = preview
            self.previewTurns = previewTurns
        }
    }

    public struct Summary: Codable, Hashable, Sendable {
        public var steps: Int
        public var seconds: Double
        public var keyframes: Int
        public var width: Int
        public var splatsBefore: Int
        public var splatsAfter: Int
        public var psnr: Double?
        public var cancelled: Bool
        /// Pose alignment: median pixel error before and after, largest shift (m).
        public var pixelsBefore: Float?
        public var pixelsAfter: Float?
        public var maxShift: Float?
        public var alignSeconds: Double?
        public var placeSeconds: Double
        /// Why the training ended early although nobody stopped it.
        public var note: String?
    }

    public enum ReconstructError: Error, CustomStringConvertible {
        case noFrames, noDepth, noSplats, imageUnreadable(String), noGPU, gpuMismatch(Float), cancelled
        public var description: String {
            switch self {
            case .noFrames: return "Der Scan hat keine Bilder."
            case .noDepth: return "Der Scan hat keine LiDAR-Tiefe."
            case .noSplats: return "Aus dem Scan ließen sich keine Flächen gewinnen."
            case .imageUnreadable(let path): return "Bild nicht lesbar: \(path)"
            case .noGPU: return "Die Berechnung braucht eine Metal-GPU."
            case .gpuMismatch(let d): return "Die GPU rechnet nicht wie erwartet (Abweichung \(d))."
            case .cancelled: return "Abgebrochen."
            }
        }
    }

    public static let resultFile = "trained_splats.ply"
    public static let summaryFile = "refinement.json"

    /// Decodes an image file to about the given width (height follows).
    public typealias ImageLoader = @Sendable (URL, Int) throws -> ColorImage

    public let scan: URL
    public var parameters: Parameters
    private let loadImage: ImageLoader

    public init(scan: URL, parameters: Parameters = .init(), loadImage: ImageLoader? = nil) {
        self.scan = scan
        self.parameters = parameters
        self.loadImage = loadImage ?? ScanImage.decode
    }

    /// Finished splats of a scan, if computed before.
    public static func result(in scan: URL) -> URL? {
        let url = scan.appendingPathComponent(resultFile)
        return FileManager.default.fileExists(atPath: url.path) ? url : nil
    }

    // MARK: Loading

    public func image(_ frame: ScanFrameInfo, width: Int) throws -> ColorImage {
        try loadImage(scan.appendingPathComponent(frame.imagePath), width)
    }

    /// Stored LiDAR depth (meters, 0 beyond `maxDepth`) and confidence.
    func depth(_ frame: ScanFrameInfo, maxDepth: Float) throws -> (DepthMap, ConfidenceMap?) {
        guard let path = frame.depthPath else { throw ReconstructError.noDepth }
        let stored = try StoredPNGReader.gray16(Data(contentsOf: scan.appendingPathComponent(path)))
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

    private var mode: ScanMode { ScanDatasetReader.mode(root: scan) ?? .room }

    // MARK: 1. Align

    /// Aligns all keyframes starting from ARKit's poses and writes them to
    /// transforms.json (ARKit's stay there as arkit_transform_matrix).
    /// nil if the images share too few features; the poses stay as they are.
    @discardableResult
    public func align(progress: (Double) -> Bool = { _ in true }) throws -> SceneAligner.Result? {
        var frames = try ScanDatasetReader.frames(root: scan, arkit: true)
        guard !frames.isEmpty else { throw ReconstructError.noFrames }
        guard frames.allSatisfy({ $0.depthPath != nil }) else { throw ReconstructError.noDepth }
        let all = frames
        let result = try SceneAligner(parameters: parameters.aligner).align(count: all.count, frame: { i in
            let f = all[i], image = try self.image(f, width: 960)
            let (depth, confidence) = try self.depth(f, maxDepth: .infinity)
            return AlignmentFrame(luma: image.luma, depth: depth, confidence: confidence,
                                  intrinsics: f.intrinsics.scaled(toWidth: image.width, height: image.height), cameraToWorld: f.cameraToWorld)
        }, progress: { stage in
            switch stage {
            case .features: return progress(0)
            case .matching(let f): return progress(0.35 + 0.5 * f)
            case .adjusting: return progress(0.6)
            }
        })
        guard let result else { return nil }
        for i in frames.indices { frames[i].cameraToWorld = result.poses[i] }
        try ScanDatasetReader.writePoses(root: scan, frames: frames)
        return result
    }

    // MARK: 2. Place

    /// Start splats from color and LiDAR depth, one keyframe at a time.
    public func place(_ frames: [ScanFrameInfo], progress: (Double) -> Bool = { _ in true }) throws -> GaussianCloud {
        let maxDepth = mode.maxDepthMeters
        let backend = parameters.depth ?? .cpu(parameters: DepthUpsampler.Parameters(maxDepth: maxDepth))
        var p = InstantSplatter.Parameters()
        p.maxSplats = splatLimit
        var splatter = InstantSplatter(parameters: p)
        let filter = DepthEdgeFilter()
        for (i, frame) in frames.enumerated() {
            let go = try drainingPool { () throws -> Bool in
                let image = try self.image(frame, width: parameters.placementWidth)
                let (depth, confidence) = try self.depth(frame, maxDepth: maxDepth)
                let dense = backend.upsample(filter.apply(depth, confidence: confidence).0, confidence, image.luma)
                splatter.add(InstantKeyframe(color: image, depth: dense, intrinsics: frame.intrinsics.scaled(toWidth: image.width, height: image.height),
                                             cameraToWorld: frame.cameraToWorld))
                return progress(Double(i + 1) / Double(frames.count))
            }
            if !go { throw ReconstructError.cancelled }
        }
        return splatter.cloud
    }

    /// Splats the memory allows, at most what the mode profits from.
    var splatLimit: Int {
        if let m = parameters.maxSplats { return m }
        // SH degree 2: 38 floats for value and two moments, record, gradients, sorting.
        return min(1_200_000, SplatBudget.current(bytesPerSplat: 38 * 12 + 200).maxSplats)
    }

    // MARK: 3. Train

    /// Runs all stages. `progress` is called between chunks of work on the
    /// calling thread; returning false ends the training early (the result so
    /// far is written) or, before it started, throws `cancelled`. It may block
    /// (app in the background, where the GPU is off limits); that time does
    /// not count.
    @discardableResult
    public func run(progress: (Progress) -> Bool = { _ in true }) throws -> Summary {
        #if canImport(Metal)
        let clock = ContinuousClock()
        guard progress(Progress(phase: .aligning, fraction: 0)) else { throw ReconstructError.cancelled }
        var alignment: SceneAligner.Result?
        if parameters.align {
            var stopped = false
            alignment = try align { f in
                let go = progress(Progress(phase: .aligning, fraction: f))
                if !go { stopped = true }
                return go
            }
            if stopped { throw ReconstructError.cancelled }
        }
        let all = try ScanDatasetReader.frames(root: scan)
        guard !all.isEmpty else { throw ReconstructError.noFrames }
        let every = parameters.holdoutEvery
        let frames = every > 1 ? all.enumerated().filter { $0.offset % every != every / 2 }.map(\.element) : all
        let began = clock.now
        let start = try place(frames) { progress(Progress(phase: .placing, fraction: $0)) }
        guard start.count > 0 else { throw ReconstructError.noSplats }
        let placeSeconds = elapsed(began.duration(to: clock.now))
        let trainer = try makeTrainer(start: start, frames: frames)
        var seconds = 0.0, cancelled = false, error = 0.0, samples = 0.0, lastReport = -1.0, lastPreview = 0.0, failures = 0, note: String?
        let previewCamera = trainer.camera(frames.count / 2)
        while trainer.step < parameters.maxSteps, seconds < parameters.seconds {
            let fraction = max(seconds / parameters.seconds, Double(trainer.step) / Double(parameters.maxSteps))
            parameters.beforeStep?()
            let stepBegan = clock.now
            var preview: ColorImage?
            do {
                try trainer.trainStep(fraction: fraction)
                if parameters.previewEvery > 0, seconds - lastPreview >= parameters.previewEvery || trainer.step == 1 {
                    lastPreview = seconds
                    preview = try trainer.render(previewCamera)
                }
            } catch {
                // iOS refuses GPU work in the background: wait and go on.
                failures += 1
                if failures <= 3 { continue }
                // An error late in the run must not cost the whole result.
                guard trainer.step > 200 else { throw error }
                note = String(describing: error)
                break
            }
            failures = 0
            Self.coolDown()
            seconds += elapsed(stepBegan.duration(to: clock.now))
            error = error * 0.98 + Double(trainer.lastStats.mse)
            samples = samples * 0.98 + 1
            if preview != nil || seconds - lastReport > 0.3 {
                lastReport = seconds
                if !progress(Progress(phase: .training, fraction: fraction, step: trainer.step, seconds: seconds, splats: trainer.count,
                                      psnr: Self.psnr(error / samples), preview: preview,
                                      previewTurns: previewCamera.pose.uprightQuarterTurns)) { cancelled = true; break }
            }
        }
        var cloud = trainer.cloud
        if parameters.detailLimit > 0 { DetailLimit.bake(&cloud, cameras: (0..<frames.count).map(trainer.camera), share: parameters.detailLimit) }
        try GaussianPLY.write(cloud).write(to: scan.appendingPathComponent(Self.resultFile), options: .atomic)
        let summary = Summary(steps: trainer.step, seconds: seconds, keyframes: frames.count, width: trainer.camera(0).intrinsics.width,
                              splatsBefore: start.count, splatsAfter: cloud.count, psnr: samples > 0 ? Self.psnr(error / samples) : nil, cancelled: cancelled,
                              pixelsBefore: alignment?.pixelsBefore, pixelsAfter: alignment?.pixelsAfter, maxShift: alignment?.maxShift,
                              alignSeconds: alignment?.seconds, placeSeconds: placeSeconds, note: note)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(summary).write(to: scan.appendingPathComponent(Self.summaryFile), options: .atomic)
        return summary
        #else
        throw ReconstructError.noGPU
        #endif
    }

    /// Gives a hot phone a break instead of letting the system throttle everything.
    private static func coolDown() {
        #if canImport(Darwin)
        switch ProcessInfo.processInfo.thermalState {
        case .critical: Thread.sleep(forTimeInterval: 0.25)
        case .serious: Thread.sleep(forTimeInterval: 0.02)
        default: break
        }
        #endif
    }

    static func psnr(_ mse: Double) -> Double { -10 * log10(max(mse, 1e-10)) }

    #if canImport(Metal)
    /// Trainer on `frames` at the working width, after a check against the CPU.
    public func makeTrainer(start: GaussianCloud, frames: [ScanFrameInfo]) throws -> SceneTrainer {
        guard let first = frames.first else { throw ReconstructError.noFrames }
        let budget = parameters.imageBudgetBytes ?? ScanImage.defaultBudget()
        let width = ScanImage.plannedWidth(fullWidth: first.intrinsics.width, fullHeight: first.intrinsics.height,
                                           target: parameters.workingWidth ?? ScanImage.workingWidth(for: mode), keyframes: frames.count,
                                           budgetBytes: budget, bytesPerPixel: 5)
        let probe = try image(first, width: width)
        let filter = DepthEdgeFilter(), maxDepth = mode.maxDepthMeters
        let views = try frames.map { f -> SceneTrainer.View in
            let camera = RenderCamera(pose: f.cameraToWorld, intrinsics: f.intrinsics.scaled(toWidth: probe.width, height: probe.height), near: 0.05)
            guard f.depthPath != nil else { return SceneTrainer.View(camera: camera, depth: nil) }
            let (raw, confidence) = try depth(f, maxDepth: maxDepth)
            var d = filter.apply(raw, confidence: confidence).0
            if let c = confidence { for i in d.meters.indices where c.values[i] < ConfidenceMap.high { d.meters[i] = 0 } }
            return SceneTrainer.View(camera: camera, depth: d)
        }
        var p = parameters.training
        p.densifier.maxSplats = splatLimit
        let trainer = try SceneTrainer(cloud: start, views: views, parameters: p) { i in
            i == 0 ? probe : try self.image(frames[i], width: width)
        }
        let deviation = try Self.selfCheck(trainer, start: start, camera: views[views.count / 2].camera)
        guard deviation < 0.02 else { throw ReconstructError.gpuMismatch(deviation) }
        return trainer
    }

    /// Mean difference between the GPU and the CPU reference on a small render.
    static func selfCheck(_ trainer: SceneTrainer, start: GaussianCloud, camera: RenderCamera) throws -> Float {
        var small = camera
        small.intrinsics = camera.intrinsics.scaled(toWidth: 160, height: max(1, 160 * camera.intrinsics.height / camera.intrinsics.width))
        let gpu = try trainer.render(small)
        var normalized = start
        normalized.normalizeRotations()
        let cpu = CPURasterizer.render(normalized, camera: small).pixels
        guard cpu.count == gpu.rgb.count else { return 1 }
        var sum: Float = 0
        for (a, b) in zip(cpu, gpu.rgb) { sum += abs(min(max(a, 0), 1) - min(max(b, 0), 1)) }
        return sum / Float(cpu.count)
    }
    #endif
}
