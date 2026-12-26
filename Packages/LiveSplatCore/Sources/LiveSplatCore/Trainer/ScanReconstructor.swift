// From a saved scan to the finished splats (E65), after the recording:
//
//   0. find people in the photos and leave them out everywhere below (E67)
//   1. align the keyframes on image features (SceneAligner)
//   2. place start splats on the measured surfaces (InstantSplatter)
//   3. train on full images on the GPU (SceneTrainer) within a time budget
//   4. write trained_splats.ply and refinement.json next to the dataset
//
// `continueTraining` picks up at step 3 with the splats of an earlier run (E66).
//
// There is no CPU trainer behind it: it would take hours on a phone. If the
// GPU renders something else than the CPU reference, the run stops with an
// error instead of delivering a broken model.

import Foundation

public final class ScanReconstructor: @unchecked Sendable {
    public enum Phase: String, Codable, Sendable { case masking, aligning, placing, training }

    /// Training in rounds until another one brings too little (E81).
    public struct Automatic: Sendable {
        /// Length of the first run and of every further round. Like a fixed
        /// time each ends its schedule, so every state in between is a finished model.
        public var first: Budget
        public var round: Budget
        /// Gain on the photos (dB) below which no further round starts.
        public var minimumGain: Double
        public var maxRounds: Int
        /// Place in the schedule where a round is compared with the one before
        /// at the same place: gained less than `checkGain` (dB) by then, it ends there
        /// (E88). nil = never.
        public var checkAt: Double? = 0.65
        /// Far below `minimumGain`: at that place the photos scatter by half a dB and more.
        public var checkGain = 0.0

        public init(first: Budget = Budget(seconds: 300), round: Budget = Budget(seconds: 240), minimumGain: Double = 0.6, maxRounds: Int = 6) {
            self.first = first
            self.round = round
            self.minimumGain = minimumGain
            self.maxRounds = maxRounds
        }
    }

    public struct Budget: Sendable, Equatable {
        public var seconds: Double
        public var steps: Int
        public init(seconds: Double, steps: Int = 30_000) {
            self.seconds = seconds
            self.steps = steps
        }
    }

    /// Milliseconds of the backward pass, pixel by pixel and in SIMD groups.
    public struct BackwardTiming: Codable, Hashable, Sendable {
        public var single: Double
        public var grouped: Double
        /// Largest difference between both results, relative.
        public var difference: Double
        /// Less than a thousandth apart is what the order of the additions explains.
        public var agrees: Bool { difference < 1e-3 }
        public var usesGroups: Bool { agrees && grouped < single }
    }

    /// One round of automatic training.
    public struct Round: Codable, Hashable, Sendable {
        /// Training time and steps of this round.
        public var seconds: Double
        public var steps: Int
        /// PSNR on a sample of the photos afterwards.
        public var photos: Double
        /// The same at `Automatic.checkAt`, while the splats still move.
        public var check: Double?
        /// Ended there, the splats of the round before stay.
        public var early: Bool?
    }

    public struct Parameters: Sendable {
        /// Training time budget.
        public var seconds: Double = 300
        /// Instead of a fixed time: rounds until the model hardly improves.
        public var automatic: Automatic?
        public var maxSteps = 30_000
        /// Width of the training images; nil = by the scan's mode.
        public var workingWidth: Int?
        /// Memory for the photos on the GPU.
        public var imageBudgetBytes: UInt64?
        /// Leave people out of the model (E67). Turned off, masks of an earlier run are removed.
        public var hidePeople = true
        public var personDetector = PersonDetector.system
        /// What was done while the scan was recorded (E96).
        public var preparation: ScanPreparation?
        public var align = true
        public var aligner = SceneAligner.Parameters()
        /// Largest width at which the start splats are set; training adds detail. nil = by scan mode.
        public var placementWidth: Int?
        /// Smallest start splat tile (m); nil = by scan mode.
        public var placementDetail: Float?
        /// Object scans: train on the part of the photos that shows the object (E77).
        public var cropToObject = true
        /// Where the object is; nil = found in the start splats.
        public var objectBox: ClipBox?
        public var maxSplats: Int?
        /// Share of the planned memory for photos that `continueTraining` takes.
        public var photoMemoryShare = 1.0
        /// Depth upsampling for the start splats (the app passes the GPU backend).
        public var depth: DepthBackend?
        #if canImport(Metal)
        public var training = SceneTrainer.Parameters()
        #endif
        /// Seconds of training between two preview pictures (0 = none).
        public var previewEvery = 0.0
        /// Seconds of training after which `Progress.model` brings the splats
        /// for the viewer (E89); nil = never.
        public var modelAfter: Double?
        /// Frayed before every photo has been used this often: the first one
        /// waits for that, but not longer than twice `modelAfter`.
        public var modelPasses = 2.0
        /// Shortest time between two of them.
        public var modelEvery = 5.0
        /// Called before every GPU step; may block (app in the background).
        public var beforeStep: (@Sendable () -> Void)?
        /// Widen splats finer than a training pixel at the end (DetailLimit); 0 = leave them.
        public var detailLimit: Float = 1
        /// Where in the training schedule (0...1) `continueTraining` starts: late
        /// enough to keep what is there, early enough to add new detail.
        public var continueFrom = 0.5
        /// Gain (dB on the photos) below which `continueTraining` keeps the old model.
        public var minimumGain = 0.02
        /// Move the model a run replaces into versions/ (E79) instead of overwriting it.
        public var keepVersions = true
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
        /// The splats to look at from now on, the best so far (E89): in the first
        /// round every few seconds, later once a round has improved the model.
        public var model: PreparedSplats?
        /// Automatic training: the round running (from 1) and the finished ones.
        public var round: Int?
        public var rounds: [Round] = []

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
        /// Photos that were prepared while scanning (E96).
        public var prepared: Int?
        /// Photos this run had memory for, if not all (E97).
        public var photosUsed: Int?
        public var placeSeconds: Double
        /// Why the training ended early although nobody stopped it.
        public var note: String?
        /// Training of all runs together, if this one continued an earlier one.
        public var totalSteps: Int?
        public var totalSeconds: Double?
        /// PSNR on a sample of the photos before and after continuing.
        public var photosBefore: Double?
        public var photosAfter: Double?

        /// Images in which people were left out; nil if nobody looked for them.
        public var imagesWithPeople: Int?
        /// Why people could not be looked for although they should have been.
        public var peopleNote: String?
        /// Share of the photos' area used in training if they were cut to the object.
        public var photoShare: Double?
        /// True if continuing brought nothing and the old model stayed.
        public var keptOld: Bool?
        /// Number of this model among the versions of the scan (E79).
        public var version: Int?
        /// Automatic training: what each round brought.
        public var rounds: [Round]?
        /// True for a model that continues the one before it.
        public var continued: Bool?
        /// Speed of the two backward kernels on this device (E86).
        public var backward: BackwardTiming?
        /// The training behind it went through to the end, see `BackgroundTraining`.
        public var complete: Bool?
    }

    public enum ReconstructError: Error, CustomStringConvertible {
        case noFrames, noDepth, noSplats, imageUnreadable(String), noGPU, gpuMismatch(Float), stateMismatch, noMemory, cancelled
        public var description: String {
            switch self {
            case .noFrames: return "Der Scan hat keine Bilder."
            case .noDepth: return "Der Scan hat keine LiDAR-Tiefe."
            case .noSplats: return "Aus dem Scan ließen sich keine Flächen gewinnen."
            case .imageUnreadable(let path): return "Bild nicht lesbar: \(path)"
            case .noGPU: return "Die Berechnung braucht eine Metal-GPU."
            case .gpuMismatch(let d): return "Die GPU rechnet nicht wie erwartet (Abweichung \(d))."
            case .stateMismatch: return "Der gespeicherte Trainingsstand passt nicht zum Modell. Bitte neu berechnen."
            case .noMemory: return "Für weiteres Training ist gerade zu wenig Speicher frei. Bitte die App ganz schließen, neu öffnen und den Scan in der Liste gedrückt halten, dann „Nachschärfen“."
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
    /// Set by tests.
    var availableMemory: @Sendable () -> UInt64 = { SplatBudget.availableMemory() }
    var freeMemory: @Sendable () -> Int = { TrainingMemory.free() }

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

    /// True if a finished model can be trained further.
    public static func canContinue(_ scan: URL) -> Bool {
        result(in: scan) != nil && FileManager.default.fileExists(atPath: scan.appendingPathComponent(TrainingState.file).path)
    }

    /// How the current model was computed.
    public static func summary(of scan: URL) -> Summary? {
        (try? Data(contentsOf: scan.appendingPathComponent(summaryFile))).flatMap { try? JSONDecoder().decode(Summary.self, from: $0) }
    }

    static func write(_ summary: Summary, to scan: URL) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(summary).write(to: scan.appendingPathComponent(summaryFile), options: .atomic)
    }

    /// True if photos were added after the model was computed (E84).
    public static func hasNewPhotos(_ scan: URL) -> Bool {
        guard let used = summary(of: scan)?.keyframes, let frames = try? ScanDatasetReader.frames(root: scan) else { return false }
        return frames.count > used
    }

    // MARK: Loading

    public func image(_ frame: ScanFrameInfo, width: Int) throws -> ColorImage {
        try loadImage(scan.appendingPathComponent(frame.imagePath), width)
    }

    /// People in a keyframe, in the size of the stored image; nil without any.
    func mask(_ frame: ScanFrameInfo) throws -> PersonMask? {
        guard let path = frame.maskPath else { return nil }
        return try PersonMask(png: Data(contentsOf: scan.appendingPathComponent(path)))
    }

    /// Stored LiDAR depth (meters, 0 beyond `maxDepth` and on people) and confidence.
    public func depth(_ frame: ScanFrameInfo, maxDepth: Float) throws -> (DepthMap, ConfidenceMap?) {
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
        let depth = DepthMap(width: stored.width, height: stored.height, meters: meters)
        return (try mask(frame)?.removed(from: depth) ?? depth, confidence)
    }

    private var mode: ScanMode { ScanDatasetReader.mode(root: scan) ?? .room }

    // MARK: 0. People

    /// Finds people in all keyframes and writes masks next to the photos.
    /// Returns the number of images with people. Runs once per scan.
    @discardableResult
    public func maskPeople(detector: PersonDetector, progress: (Double) -> Bool = { _ in true }) throws -> Int {
        var frames = try ScanDatasetReader.frames(root: scan)
        guard !frames.isEmpty else { throw ReconstructError.noFrames }
        let fm = FileManager.default, folder = scan.appendingPathComponent("masks", isDirectory: true)
        try fm.createDirectory(at: folder, withIntermediateDirectories: true)
        var masks: [String: String] = [:]
        for i in frames.indices {
            guard progress(Double(i) / Double(frames.count)) else { throw ReconstructError.cancelled }
            try drainingPool {
                frames[i].maskPath = nil // the detector judges the untouched depth
                let f = frames[i], mask: Data?
                if let known = parameters.preparation?.mask(f) {
                    mask = known
                } else {
                    let lidar = f.depthPath == nil ? nil : try depth(f, maxDepth: .infinity).0
                    mask = try people(in: f, photo: image(f, width: 960), depth: lidar, detector: detector)?.png
                }
                guard let mask else { return }
                let name = ((f.imagePath as NSString).lastPathComponent as NSString).deletingPathExtension
                let path = "masks/\(name).png"
                try mask.write(to: scan.appendingPathComponent(path))
                masks[f.imagePath] = path
            }
        }
        try ScanDatasetReader.writeMasks(root: scan, masks)
        return masks.count
    }

    /// The people in one photo, in the size of the stored photo as Nerfstudio needs it; nil if there are none.
    func people(in f: ScanFrameInfo, photo: ColorImage, depth: DepthMap?, detector: PersonDetector) throws -> PersonMask? {
        let found = try detector.mask(photo, turns: f.cameraToWorld.uprightQuarterTurns, depth: depth)
        return found.isEmpty ? nil : found.scaled(width: f.intrinsics.width, height: f.intrinsics.height)
    }

    /// Step 0 of a run: masks according to the parameters. A detector that
    /// fails costs the masks, not the model.
    private func preparePeople(progress: (Progress) -> Bool) throws -> (count: Int?, note: String?) {
        let known = ScanDatasetReader.imagesWithPeople(root: scan)
        guard parameters.hidePeople else {
            // After more photos were added nobody knows the number, but the old masks are still listed.
            if try known != nil || ScanDatasetReader.frames(root: scan).contains(where: { $0.maskPath != nil }) { try ScanDatasetReader.writeMasks(root: scan, nil) }
            return (nil, nil)
        }
        guard known == nil, let detector = parameters.personDetector else { return (known, nil) }
        do {
            return (try maskPeople(detector: detector) { f in
                parameters.beforeStep?()
                return progress(Progress(phase: .masking, fraction: f))
            }, nil)
        } catch ReconstructError.cancelled {
            throw ReconstructError.cancelled
        } catch {
            return (nil, String(describing: error))
        }
    }

    // MARK: 1. Align

    /// Aligns all keyframes starting from ARKit's poses and writes them to
    /// transforms.json (ARKit's stay there as arkit_transform_matrix).
    /// nil if the images share too few features; the poses stay as they are.
    @discardableResult
    public func align(progress: (Double) -> Bool = { _ in true }) throws -> SceneAligner.Result? {
        var frames = try ScanDatasetReader.frames(root: scan, arkit: true)
        guard !frames.isEmpty else { throw ReconstructError.noFrames }
        guard frames.allSatisfy({ $0.depthPath != nil }) else { throw ReconstructError.noDepth }
        // A continued scan starts from the poses its first recordings already
        // have; the new ones were placed among them while recording (E84).
        let continued = frames.contains { $0.session > 0 }
        let reference = frames.map(\.cameraToWorld), current = continued ? try ScanDatasetReader.frames(root: scan) : frames
        let all = current
        let breaks = Set(frames.indices.dropFirst().filter { frames[$0].session != frames[$0 - 1].session })
        var ready: [Int: PreparedFeatures] = [:]
        if let p = parameters.preparation { for i in all.indices { ready[i] = p.features(all[i]) } }
        var result = try SceneAligner(parameters: parameters.aligner).align(count: all.count, reference: reference, breaks: breaks, prepared: ready, frame: { i in
            try self.alignmentFrame(all[i], width: 960)
        }, progress: { stage in
            switch stage {
            case .features: return progress(0)
            case .matching(let f): return progress(0.35 + 0.5 * f)
            case .adjusting: return progress(0.6)
            }
        })
        if continued, let r = result { result?.poses = Self.held(r.poses, to: all) }
        guard let result else { return nil }
        for i in frames.indices { frames[i].cameraToWorld = result.poses[i] }
        try ScanDatasetReader.writePoses(root: scan, frames: frames)
        return result
    }

    /// Moves all poses together so that the first recording stays where it
    /// was: lengths, cuts and views of the earlier model keep their meaning.
    static func held(_ poses: [Pose], to before: [ScanFrameInfo]) -> [Pose] {
        // Points in front of the cameras fix the turn as well as the place.
        let local: [SIMD3<Float>] = [[0, 0, 0], [0, 0, -1], [0.5, 0, -1], [0, 0.5, -1]]
        let old = before.indices.filter { before[$0].session == 0 }
        guard old.count >= 3, let back = SceneAligner.rigid(old.flatMap { i in local.map(poses[i].transform) },
                                                            old.flatMap { i in local.map(before[i].cameraToWorld.transform) }) else { return poses }
        return poses.map { back * $0 }
    }

    private func alignmentFrame(_ f: ScanFrameInfo, width: Int) throws -> AlignmentFrame {
        let image = try self.image(f, width: width)
        let (depth, confidence) = try self.depth(f, maxDepth: .infinity)
        return AlignmentFrame(luma: image.luma, depth: depth, confidence: confidence,
                              intrinsics: f.intrinsics.scaled(toWidth: image.width, height: image.height), cameraToWorld: f.cameraToWorld)
    }

    /// Recognizes the place of this scan in new camera images (E84).
    public func placeFinder(_ p: PlaceFinder.Parameters = .init()) throws -> PlaceFinder {
        let frames = try ScanDatasetReader.frames(root: scan).filter { $0.depthPath != nil }
        guard !frames.isEmpty else { throw ReconstructError.noDepth }
        return try PlaceFinder(count: frames.count, parameters: p) { try self.placeFrame(frames[$0]) }
    }

    /// A stored keyframe in the size the place finder works with.
    public func placeFrame(_ f: ScanFrameInfo) throws -> AlignmentFrame { try alignmentFrame(f, width: PlaceFinder.width) }

    // MARK: 2. Place

    /// Start splats from color and LiDAR depth, one keyframe at a time: as
    /// fine as the splat limit allows for the whole scan (E71).
    public func place(_ frames: [ScanFrameInfo], progress: (Double) -> Bool = { _ in true }) throws -> GaussianCloud {
        var width = parameters.placementWidth ?? Self.placementWidth(for: mode), shown = 0.0
        while true {
            let (cloud, reached) = try place(frames, width: width, last: width <= Self.coarsestPlacement) {
                shown = max(shown, $0)
                return progress(shown)
            }
            if let cloud { return cloud }
            width = Self.coarserPlacement(width, reached: reached)
        }
    }

    /// Objects are close, so their photos show more than 960 px hold (E77).
    static func placementWidth(for mode: ScanMode) -> Int { mode == .component ? 1920 : 960 }

    /// Smallest detail (m) for start splats and for splitting in training; nil
    /// = as they come, for rooms finer ones cost much and bring little (E71).
    var detail: Float? { parameters.placementDetail ?? (mode == .component ? 0.001 : nil) }

    static let coarsestPlacement = 360
    /// More would only cost memory: 45 MB each at 1920 px.
    static let photosAtOnce = 4
    /// Share of the splat limit for the start; the rest is for new detail in training.
    static let placementShare = 0.85

    /// Next width after the limit was reached at this share of the scan. The
    /// number of splats grows at most with the area of the image.
    static func coarserPlacement(_ width: Int, reached: Double) -> Int {
        max(coarsestPlacement, min(width * 4 / 5, Int(Double(width) * max(0, reached).squareRoot())))
    }

    /// nil and the share of the scan reached when the splats do not fit
    /// (never with `last`: then later keyframes only fill what is left).
    private func place(_ frames: [ScanFrameInfo], width: Int, last: Bool, progress: (Double) -> Bool) throws -> (GaussianCloud?, Double) {
        let maxDepth = mode.maxDepthMeters
        let backend = parameters.depth ?? .cpu(parameters: DepthUpsampler.Parameters(maxDepth: maxDepth))
        var p = InstantSplatter.Parameters()
        p.maxSplats = splatLimit
        if let d = detail { p.minFootprint = d }
        var splatter = InstantSplatter(parameters: p)
        // The points of the capture come from ARKit's poses and may show people.
        var points = StartPointCloud()
        let filter = DepthEdgeFilter()
        let room = last ? .max : Int(Double(splatLimit) * Self.placementShare)
        // Photos are read and prepared a few at a time on all cores (E96), then placed one after the other.
        struct Ready: Sendable {
            var image: ColorImage
            var depth: DepthMap
            var confidence: ConfidenceMap?
            var dense: DenseDepth
        }
        var ready: [Swift.Result<Ready, any Error>] = []
        for (i, frame) in frames.enumerated() {
            if i % Self.photosAtOnce == 0 {
                ready = []
                ready = parallelMap(min(Self.photosAtOnce, frames.count - i)) { n in
                    Swift.Result {
                        let frame = frames[i + n], image = try self.image(frame, width: width)
                        let (depth, confidence) = try self.depth(frame, maxDepth: maxDepth)
                        var dense = backend.upsample(filter.apply(depth, confidence: confidence).0, confidence, image.luma)
                        // Upsampling fills small gaps, also those the people left.
                        if let mask = try self.mask(frame) { dense.meters = mask.removed(from: DepthMap(width: dense.width, height: dense.height, meters: dense.meters)).meters }
                        return Ready(image: image, depth: depth, confidence: confidence, dense: dense)
                    }
                }
            }
            let go = try drainingPool { () throws -> Bool in
                let r = try ready[i % Self.photosAtOnce].get()
                let image = r.image, depth = r.depth, confidence = r.confidence, dense = r.dense
                points.add(depth: depth, confidence: confidence, intrinsics: frame.intrinsics.scaled(toWidth: image.width, height: image.height),
                           cameraToWorld: frame.cameraToWorld) { u, v in
                    let c = image[min(image.width - 1, Int(u)), min(image.height - 1, Int(v))]
                    return SIMD3<UInt8>((c * 255).clamped(lowerBound: .zero, upperBound: SIMD3(repeating: 255)).rounded(.toNearestOrAwayFromZero))
                }
                splatter.add(InstantKeyframe(color: image, depth: dense, intrinsics: frame.intrinsics.scaled(toWidth: image.width, height: image.height),
                                             cameraToWorld: frame.cameraToWorld))
                return progress(Double(i + 1) / Double(frames.count))
            }
            if !go { throw ReconstructError.cancelled }
            if splatter.cloud.count >= room { return (nil, Double(i) / Double(frames.count)) }
        }
        if !points.points.isEmpty {
            try PLYWriter.pointCloud(points.points).write(to: scan.appendingPathComponent(NerfstudioDatasetWriter.startPointsFile), options: .atomic)
        }
        return (splatter.cloud, 1)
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
        parameters.preparation?.stop()
        let people = try preparePeople(progress: progress)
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
        let splatsBefore = start.count
        let trainer = try makeTrainer(start: consume start, frames: frames)
        let auto = parameters.automatic
        var check: Double?
        let end = try train(trainer, from: 0, budget: auto?.first, round: auto == nil ? nil : (1, []), checkAt: auto?.checkAt, check: {
            check = try score(trainer)
            return true
        }, progress: progress)
        var summary = Summary(steps: trainer.step, seconds: end.seconds, keyframes: frames.count, width: trainer.photoWidth,
                              splatsBefore: splatsBefore, splatsAfter: trainer.count, psnr: end.psnr, cancelled: end.cancelled,
                              pixelsBefore: alignment?.pixelsBefore, pixelsAfter: alignment?.pixelsAfter, maxShift: alignment?.maxShift,
                              alignSeconds: alignment?.seconds, placeSeconds: placeSeconds, note: end.note)
        summary.imagesWithPeople = people.count
        summary.peopleNote = people.note
        summary.prepared = parameters.preparation.map { max($0.counts.people, alignment?.prepared ?? 0) }
        summary.photoShare = Self.photoShare(trainer, frames)
        summary.backward = trainer.backwardTiming
        summary.version = try save(trainer, frames: frames, summary: summary, reached: end.reached, steps: trainer.step, seconds: end.seconds)
        guard let auto, !end.cancelled, end.note == nil else { return summary }
        // The finished model is safe by now; further rounds replace it only if they help.
        do {
            let first = try score(trainer)
            summary.rounds = [Round(seconds: end.seconds, steps: trainer.step, photos: first, check: check)]
            show(trainer, seconds: end.seconds, round: 1, progress)
            return try improve(trainer, summary: summary, best: first, auto, saved: true, progress: progress) { s, reached in
                try save(trainer, frames: frames, summary: s, reached: reached, steps: s.steps, seconds: s.seconds)
            }
        } catch {
            summary.note = String(describing: error)
            return summary
        }
        #else
        throw ReconstructError.noGPU
        #endif
    }

    // MARK: Continue

    /// Trains the finished splats of an earlier run for `parameters.seconds`
    /// more. The files are replaced only if the photos are matched better
    /// than before (`Summary.keptOld`); a cancelled or failed run leaves the
    /// old model as it was unless it already improved.
    @discardableResult
    public func continueTraining(progress: (Progress) -> Bool = { _ in true }) throws -> Summary {
        #if canImport(Metal)
        let clock = ContinuousClock(), began = clock.now
        guard progress(Progress(phase: .placing, fraction: 0)) else { throw ReconstructError.cancelled }
        var state = try TrainingState.read(from: scan)
        let stored = Dictionary(try ScanDatasetReader.frames(root: scan).map { ($0.imagePath, $0) }, uniquingKeysWith: { a, _ in a })
        var frames: [ScanFrameInfo] = [], gains: [SIMD3<Float>] = []
        for c in state.cameras {
            guard var frame = stored[c.image], let (pose, gain) = c.values else { throw ReconstructError.stateMismatch }
            frame.cameraToWorld = pose
            frames.append(frame)
            gains.append(gain)
        }
        let (trainer, chosen) = try trainerThatFits(state, frames: frames, gains: gains, progress: progress)
        state.logScales = Data()
        let splats = trainer.count
        let before = try score(trainer)
        show(trainer, seconds: 0, round: nil, progress)
        let placeSeconds = elapsed(began.duration(to: clock.now))
        var summary = Summary(steps: 0, seconds: 0, keyframes: frames.count, width: trainer.photoWidth,
                              splatsBefore: splats, splatsAfter: splats, psnr: nil, cancelled: false, placeSeconds: placeSeconds)
        summary.imagesWithPeople = ScanDatasetReader.imagesWithPeople(root: scan)
        summary.photoShare = Self.photoShare(trainer, chosen.map { frames[$0] })
        summary.photosBefore = before
        summary.continued = true
        summary.photosUsed = chosen.count < frames.count ? chosen.count : nil
        if !parameters.keepVersions { summary.version = Self.summary(of: scan)?.version }
        let rounds = parameters.automatic ?? Automatic(round: Budget(seconds: parameters.seconds, steps: parameters.maxSteps),
                                                       minimumGain: .infinity, maxRounds: 1)
        if parameters.automatic != nil { summary.rounds = [] }
        summary = try improve(trainer, summary: summary, best: before, rounds, from: min(state.reached, parameters.continueFrom), saved: false, progress: progress) { s, reached in
            var s = s
            s.totalSteps = state.steps + s.steps
            s.totalSeconds = state.seconds + s.seconds
            return try save(trainer, frames: chosen.map { frames[$0] }, all: (state.cameras, chosen, frames), summary: s, reached: reached, steps: s.totalSteps!, seconds: s.totalSeconds!)
        }
        summary.totalSteps = state.steps + summary.steps
        summary.totalSeconds = state.seconds + summary.seconds
        return summary
        #else
        throw ReconstructError.noGPU
        #endif
    }

    #if canImport(Metal)
    /// PSNR on a sample of the photos.
    private func score(_ trainer: SceneTrainer) throws -> Double {
        let count = trainer.gains.count
        let sample = Array(stride(from: 0, to: count, by: max(1, (count + 11) / 12)))
        var sum = 0.0
        for v in sample {
            // As in training: iOS may refuse the GPU while the app leaves the screen.
            var failures = 0
            while true {
                parameters.beforeStep?()
                do { sum += try trainer.photoPSNR(v); break } catch {
                    failures += 1
                    if failures > 3 { throw error }
                }
            }
        }
        return sum / Double(sample.count)
    }

    /// Trains rounds over the later part of the schedule and keeps each one
    /// that matches the photos better than all before. Ends when a round
    /// gains too little, after `maxRounds` or when stopped.
    private func improve(_ trainer: SceneTrainer, summary: Summary, best start: Double, _ auto: Automatic, from first: Double? = nil, saved: Bool,
                         progress: (Progress) -> Bool, save: (Summary, Double) throws -> Int?) throws -> Summary {
        var summary = summary, best = start, saved = saved, rounds = summary.rounds, number = rounds?.count ?? 0
        while number < auto.maxRounds {
            number += 1
            let before = trainer.step, last = rounds?.last?.check
            var check: Double?, early = false
            trainer.restartSchedule()
            let end = try train(trainer, from: first ?? parameters.continueFrom, budget: auto.round, round: rounds.map { (number, $0) },
                                offset: summary.seconds, checkAt: rounds == nil ? nil : auto.checkAt, check: {
                let value = try score(trainer)
                check = value
                // Both were measured with the same step sizes, so the
                // difference is what this round has brought so far.
                early = last.map { value - $0 < auto.checkGain } ?? false
                return !early
            }, progress: progress)
            let now = try early ? check ?? score(trainer) : score(trainer), gain = now - best
            rounds?.append(Round(seconds: end.seconds, steps: trainer.step - before, photos: now, check: check, early: early ? true : nil))
            summary.rounds = rounds
            summary.cancelled = end.cancelled
            summary.note = end.note
            summary.steps = trainer.step
            summary.seconds += end.seconds
            summary.psnr = end.psnr
            summary.backward = trainer.backwardTiming
            // Halfway through its schedule: not a finished model, the one before stays.
            if early { break }
            if summary.photosBefore != nil { summary.photosAfter = max(now, best) }
            if gain >= parameters.minimumGain {
                summary.splatsAfter = trainer.count
                if let v = try save(summary, end.reached) { summary.version = v }
                best = now
                saved = true
                show(trainer, seconds: summary.seconds, round: rounds == nil ? nil : number, rounds: rounds ?? [], progress)
            } else if !saved {
                summary.keptOld = true
            }
            if end.cancelled || end.note != nil || gain < auto.minimumGain { break }
        }
        return summary
    }

    /// The current splats for the viewer; nil if there is no memory for them.
    private func model(_ trainer: SceneTrainer) -> PreparedSplats? {
        let used = MemoryFootprint.sample()?.currentBytes ?? 0
        let free = min(SplatBudget.availableMemory(), SplatBudget.peakCeilingBytes - min(SplatBudget.peakCeilingBytes, used))
        return PreparedSplats.affordableDegree(count: trainer.count, shDegree: trainer.degree, free: free).map { trainer.prepared(shDegree: $0) }
    }

    /// Sends a finished model to the viewer. Whether to stop is asked again at the next step.
    private func show(_ trainer: SceneTrainer, seconds: Double, round: Int?, rounds: [Round] = [], _ progress: (Progress) -> Bool) {
        guard parameters.modelAfter != nil, let model = model(trainer) else { return }
        var now = Progress(phase: .training, fraction: seconds > 0 ? 1 : 0, step: trainer.step, seconds: seconds, splats: trainer.count)
        now.model = model
        now.round = round
        now.rounds = rounds
        _ = progress(now)
    }

    /// Trains until the time or step budget is used up. The schedule runs
    /// from `first` to 1.
    private func train(_ trainer: SceneTrainer, from first: Double, budget: Budget? = nil, round: (Int, [Round])? = nil, offset: Double = 0,
                       checkAt: Double? = nil, check: () throws -> Bool = { true }, progress: (Progress) -> Bool) throws
        -> (seconds: Double, reached: Double, psnr: Double?, cancelled: Bool, note: String?) {
        let clock = ContinuousClock()
        var seconds = 0.0, reached = first, error = 0.0, samples = 0.0, lastReport = -1.0, lastPreview = 0.0, failures = 0
        // Later rounds start with large steps and are worse than the model before for a while.
        var nextModel = first == 0 ? parameters.modelAfter ?? .infinity : .infinity, modelSent = false
        let frames = trainer.gains.count
        var cancelled = false, note: String?, checked = false
        // A whole photo, if some are cut out.
        let middle = trainer.gains.count / 2, whole = trainer.gains.indices.filter { trainer.camera($0).intrinsics.width == trainer.photoWidth }
        let previewCamera = trainer.camera(whole.min { abs($0 - middle) < abs($1 - middle) } ?? middle)
        let budget = budget ?? Budget(seconds: parameters.seconds, steps: parameters.maxSteps), begin = trainer.step
        while trainer.step - begin < budget.steps, seconds < budget.seconds {
            let share = max(seconds / budget.seconds, Double(trainer.step - begin) / Double(budget.steps))
            parameters.beforeStep?()
            let stepBegan = clock.now
            var preview: ColorImage?
            do {
                try trainer.trainStep(fraction: first + (1 - first) * share)
                if parameters.previewEvery > 0, seconds - lastPreview >= parameters.previewEvery || trainer.step == begin + 1 {
                    lastPreview = seconds
                    preview = try trainer.render(previewCamera)
                }
            } catch {
                // iOS refuses GPU work in the background: wait and go on.
                failures += 1
                if failures <= 3 { continue }
                // An error late in the run must not cost the whole result.
                guard trainer.step > 200 || begin > 0 else { throw error }
                note = String(describing: error)
                break
            }
            failures = 0
            Self.coolDown()
            seconds += elapsed(stepBegan.duration(to: clock.now))
            reached = first + (1 - first) * share
            if let mark = checkAt, !checked, reached >= mark {
                checked = true
                if try !check() { break }
            }
            error = error * 0.98 + Double(trainer.lastStats.mse)
            samples = samples * 0.98 + 1
            var model: PreparedSplats?
            if seconds >= nextModel, modelSent || seconds >= 2 * nextModel || Double(trainer.step) >= parameters.modelPasses * Double(frames) {
                modelSent = true
                let began = clock.now
                model = self.model(trainer)
                // At most about 5 % on top of the training, which gets its full time.
                nextModel = seconds + max(parameters.modelEvery, 20 * elapsed(began.duration(to: clock.now)))
            }
            if model != nil || preview != nil || seconds - lastReport > 0.3 {
                lastReport = seconds
                var now = Progress(phase: .training, fraction: share, step: trainer.step, seconds: offset + seconds, splats: trainer.count,
                                   psnr: Self.psnr(error / samples), preview: preview, previewTurns: previewCamera.pose.uprightQuarterTurns)
                now.round = round?.0
                now.rounds = round?.1 ?? []
                now.model = model
                if !progress(now) { cancelled = true; break }
            }
        }
        return (seconds, reached, samples > 0 ? Self.psnr(error / samples) : nil, cancelled, note)
    }

    /// Writes the splats, what more training needs, and the summary. The
    /// first time in a run the old model moves into the archive; returns the version.
    @discardableResult
    private func save(_ trainer: SceneTrainer, frames: [ScanFrameInfo], all: (cameras: [TrainingState.Camera], chosen: [Int], frames: [ScanFrameInfo])? = nil, summary: Summary, reached: Double, steps: Int, seconds: Double) throws -> Int? {
        trainer.freeWork()
        var cloud = trainer.cloud
        let scales = cloud.logScales
        var cameras = frames.indices.map { TrainingState.Camera(image: frames[$0].imagePath, pose: trainer.camera($0).pose, gain: trainer.gains[$0]) }
        var views = frames.indices.map(trainer.camera)
        if let all {
            // Photos this run had no room for stay part of the model.
            var merged = all.cameras
            for (i, j) in all.chosen.enumerated() { merged[j] = cameras[i] }
            cameras = merged
            let used = Set(all.chosen), w = trainer.photoWidth
            views += all.frames.indices.filter { !used.contains($0) }.map { i in
                let k = all.frames[i].intrinsics
                return RenderCamera(pose: all.frames[i].cameraToWorld, intrinsics: k.scaled(toWidth: w, height: w * k.height / k.width), near: 0.05)
            }
        }
        if parameters.detailLimit > 0 { DetailLimit.bake(&cloud, cameras: views, share: parameters.detailLimit) }
        let result = scan.appendingPathComponent(Self.resultFile)
        var summary = summary
        // Later rounds of one run replace their own result.
        if parameters.keepVersions, summary.version == nil {
            // Written completely before the old model leaves its place.
            let ready = scan.appendingPathComponent("new_" + Self.resultFile)
            try? FileManager.default.removeItem(at: ready)
            try GaussianPLY.write(cloud, to: ready)
            summary.version = ModelVersions.next(scan)
            try ModelVersions.archiveCurrent(scan)
            try FileManager.default.moveItem(at: ready, to: result)
        } else {
            try GaussianPLY.write(cloud, to: result)
        }
        // Without it the model is still complete, it just cannot be continued.
        try? FileManager.default.removeItem(at: scan.appendingPathComponent(TrainingState.file))
        try? TrainingState(cameras: cameras, logScales: scales, result: cloud, reached: reached, steps: steps, seconds: seconds).write(to: scan)
        try Self.write(summary, to: scan)
        return summary.version
    }
    #endif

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
    /// The part of each photo to train on, for a photo of the given size.
    private func cropping(_ start: GaussianCloud, _ frames: [ScanFrameInfo]) -> (Int, CameraIntrinsics) -> PhotoCrop {
        guard parameters.cropToObject, mode == .component,
              let box = parameters.objectBox
                ?? ObjectProposal.find(in: start, cameras: frames.map { RenderCamera(pose: $0.cameraToWorld, intrinsics: $0.intrinsics, near: 0.05) })?.box else {
            return { _, k in .whole(k) }
        }
        let depth = frames.map { f -> (width: Int, height: Int)? in
            guard let path = f.depthPath, let d = try? StoredPNGReader.gray16(Data(contentsOf: scan.appendingPathComponent(path))) else { return nil }
            return (d.width, d.height)
        }
        return { i, k in
            i % PhotoCrop.wholeEvery == 0 ? .whole(k)
                : .around(box, camera: RenderCamera(pose: frames[i].cameraToWorld, intrinsics: k, near: 0.05), depth: depth[i])
        }
    }

    private static func photoShare(_ trainer: SceneTrainer, _ frames: [ScanFrameInfo]) -> Double? {
        let share = frames.indices.reduce(0.0) { sum, i in
            let part = trainer.camera(i).intrinsics, k = frames[i].intrinsics, w = Double(trainer.photoWidth)
            return sum + Double(part.width * part.height) / (w * w * Double(k.height) / Double(k.width))
        } / Double(max(1, frames.count))
        return share < 0.99 ? share : nil
    }

    /// Which photos a finished model is trained further on, and how wide:
    /// as wide as before, and as many of them as there is memory for.
    func photosThatFit(_ frames: [ScanFrameInfo], splats: Int, crops: (Int, CameraIntrinsics) -> PhotoCrop,
                       free: Int = TrainingMemory.free(), loaded: Int = 0, most: Int = .max) throws -> (chosen: [Int], width: Int) {
        guard let k = frames.first?.intrinsics else { throw ReconstructError.noFrames }
        let target = min(k.width, parameters.workingWidth ?? ScanImage.workingWidth(for: mode)), before = Self.summary(of: scan)?.width ?? 0
        func bytes(_ factor: Int) -> (all: Int, largest: Int) {
            let w = k.width / factor, h = k.height / factor
            let sizes = frames.indices.map { i in let c = crops(i, frames[i].intrinsics.scaled(toWidth: w, height: h)); return c.width * c.height }
            return (sizes.reduce(0, +) * 4 + frames.count * TrainingMemory.perPhoto, sizes.max() ?? 0)
        }
        var factor = max(1, k.width / max(1, target))
        while true {
            let need = bytes(factor), planned = TrainingMemory.photos(splats: splats, pixels: need.largest, free: free, loaded: loaded)
            let room = Int(Double(parameters.imageBudgetBytes.map { Int(clamping: $0) } ?? min(1_536 << 20, planned)) * parameters.photoMemoryShare)
            let count = min(frames.count, most, Int(Double(frames.count) * Double(room) / Double(max(1, need.all))))
            if count == frames.count || count >= 3 && count * 10 >= frames.count * 3 { return (TrainingMemory.spread(count, of: frames.count), k.width / factor) }
            factor += 1
            // Narrower photos than before would take sharpness away.
            guard k.width / factor >= max(before, 160) else { throw ReconstructError.noMemory }
        }
    }

    /// The finished splats with as many photos as there is memory for. The
    /// viewer may just have closed: waits a moment for what it gives back.
    private func trainerThatFits(_ state: TrainingState, frames: [ScanFrameInfo], gains: [SIMD3<Float>],
                                 progress: (Progress) -> Bool) throws -> (SceneTrainer, chosen: [Int]) {
        guard let file = Self.result(in: scan) else { throw ReconstructError.noSplats }
        var most = Int.max, waits = 20
        while true {
            guard let start = state.restore(try GaussianPLY.read(contentsOf: file)) else { throw ReconstructError.stateMismatch }
            let crops = cropping(start, frames), splats = start.count, loaded = start.bytes
            guard progress(Progress(phase: .placing, fraction: 0.5, splats: splats)) else { throw ReconstructError.cancelled }
            func plan() throws -> (chosen: [Int], width: Int) {
                try photosThatFit(frames, splats: splats, crops: crops, free: freeMemory(), loaded: loaded, most: most)
            }
            var fit = try? plan()
            while waits > 0, parameters.imageBudgetBytes == nil, (fit?.chosen.count ?? 0) < min(frames.count, most) {
                waits -= 1
                Thread.sleep(forTimeInterval: 0.2)
                guard progress(Progress(phase: .placing, fraction: 0.5, splats: splats)) else { throw ReconstructError.cancelled }
                fit = try? plan()
            }
            let (chosen, width) = try fit ?? plan()
            do {
                return (try makeTrainer(start: consume start, frames: chosen.map { frames[$0] }, gains: chosen.map { gains[$0] },
                                        continuing: (width, { crops(chosen[$0], $1) })), chosen)
            } catch ReconstructError.noMemory where chosen.count > 3 {
                most = chosen.count * 7 / 10 // the phone needs more than planned
            }
        }
    }

    /// Trainer on `frames` at the working width, after a check against the CPU.
    /// `continuing` has the width and the cutouts of `photosThatFit`.
    func makeTrainer(start: consuming GaussianCloud, frames: [ScanFrameInfo], gains: [SIMD3<Float>]? = nil,
                     continuing: (width: Int, crops: (Int, CameraIntrinsics) -> PhotoCrop)? = nil) throws -> SceneTrainer {
        guard let first = frames.first else { throw ReconstructError.noFrames }
        let budget = parameters.imageBudgetBytes ?? ScanImage.defaultBudget()
        let crops = continuing?.crops ?? cropping(start, frames), splats = start.count
        // Share of the photos' pixels that is kept decides the resolution.
        let full = first.intrinsics, target = min(full.width, parameters.workingWidth ?? ScanImage.workingWidth(for: mode))
        let kept = frames.indices.reduce(0) { sum, i in
            let k = frames[i].intrinsics.scaled(toWidth: target, height: target * full.height / full.width), c = crops(i, k)
            return sum + Double(c.width * c.height) / Double(max(1, k.width * k.height))
        }
        let width = continuing?.width ?? ScanImage.plannedWidth(fullWidth: full.width, fullHeight: full.height, target: target,
                                           keyframes: Int(kept.rounded(.up)), budgetBytes: budget, bytesPerPixel: 5)
        let probe = try image(first, width: width)
        let filter = DepthEdgeFilter(), maxDepth = mode.maxDepthMeters
        let sizes = frames.map { $0.intrinsics.scaled(toWidth: probe.width, height: probe.height) }, parts = frames.indices.map { crops($0, sizes[$0]) }
        let views = try frames.enumerated().map { i, f -> SceneTrainer.View in
            let gain = gains?[i] ?? .one
            let camera = parts[i].applied(to: RenderCamera(pose: f.cameraToWorld, intrinsics: sizes[i], near: 0.05))
            let blur = (f.blurPixels ?? 0) * Float(probe.width) / Float(f.intrinsics.width)
            guard f.depthPath != nil else { return SceneTrainer.View(camera: camera, depth: nil, gain: gain, blur: blur) }
            let (raw, confidence) = try depth(f, maxDepth: maxDepth)
            var d = filter.apply(raw, confidence: confidence).0
            if let c = confidence { for i in d.meters.indices where c.values[i] < ConfidenceMap.high { d.meters[i] = 0 } }
            return SceneTrainer.View(camera: camera, depth: parts[i].applied(to: d, size: sizes[i]), gain: gain, blur: blur)
        }
        var p = parameters.training
        p.densifier.maxSplats = splatLimit
        if continuing != nil {
            p.startsAt = parameters.continueFrom
            // Only as many more as fit beside the photos.
            let photos = parts.reduce(0) { $0 + $1.width * $1.height } * 4, largest = parts.map { $0.width * $0.height }.max() ?? 0
            let room = TrainingMemory.photos(splats: 0, pixels: largest, free: TrainingMemory.free() - photos, loaded: start.bytes) / TrainingMemory.perSplat
            p.densifier.maxSplats = min(p.densifier.maxSplats, max(splats, room))
        }
        if let d = detail { p.densifier.refine(to: d) }
        p.photoWidth = probe.width
        // Before the photos take the memory: the splats are given away with the next step.
        let check = Self.reference(start, camera: views[views.count / 2].camera), available = availableMemory
        let trainer = try SceneTrainer(cloud: start, views: views, parameters: p, mask: { i in try self.mask(frames[i]).map { parts[i].applied(to: $0, size: sizes[i]) } }) { i in
            if continuing != nil, i % 4 == 0, TrainingMemory.isShort(splats: splats, pixels: sizes[i].width * sizes[i].height, available: available()) {
                throw ReconstructError.noMemory
            }
            return parts[i].applied(to: i == 0 ? probe : try self.image(frames[i], width: width))
        }
        let deviation = try Self.deviation(trainer, from: check)
        guard deviation < 0.02 else { throw ReconstructError.gpuMismatch(deviation) }
        return trainer
    }

    /// A small picture of the splats, drawn by the CPU.
    static func reference(_ start: GaussianCloud, camera: RenderCamera) -> (camera: RenderCamera, pixels: [Float]) {
        var small = camera
        small.intrinsics = camera.intrinsics.scaled(toWidth: 160, height: max(1, 160 * camera.intrinsics.height / camera.intrinsics.width))
        var normalized = start
        normalized.normalizeRotations()
        return (small, CPURasterizer.render(normalized, camera: small).pixels)
    }

    /// Mean difference between the GPU and the CPU reference.
    static func deviation(_ trainer: SceneTrainer, from reference: (camera: RenderCamera, pixels: [Float])) throws -> Float {
        let gpu = try trainer.render(reference.camera), cpu = reference.pixels
        guard cpu.count == gpu.rgb.count else { return 1 }
        var sum: Float = 0
        for (a, b) in zip(cpu, gpu.rgb) { sum += abs(min(max(a, 0), 1) - min(max(b, 0), 1)) }
        return sum / Float(cpu.count)
    }
    #endif
}
