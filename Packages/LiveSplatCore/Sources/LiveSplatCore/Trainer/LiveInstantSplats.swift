// Runs depth upsampling and the instant splatter for keyframes during a
// scan, on its own serial queue. Keyframes arriving while one is still being
// processed are skipped (at most one waits), so the camera preview and ARKit
// tracking never wait for splats (CLAUDE.md: live operation).
//
// With `training` set, the same queue also trains the splats between
// keyframes (M6 live loop): before each keyframe the splatter takes over the
// trained cloud, afterwards the trainer takes over removals and new splats.
// Training runs in slices whose share of wall time follows
// LiveTrainingBudget (thermal state, late camera frames).
//
// Platform independent; the capture session feeds it on iOS, the tests on
// Linux.

import Foundation

public final class LiveInstantSplats: @unchecked Sendable {
    public struct Input: Sendable {
        public var color: ColorImage
        public var depth: DepthMap
        public var confidence: ConfidenceMap?
        /// Intrinsics of `color`.
        public var intrinsics: CameraIntrinsics
        public var cameraToWorld: Pose

        public init(color: ColorImage, depth: DepthMap, confidence: ConfidenceMap?, intrinsics: CameraIntrinsics, cameraToWorld: Pose) {
            self.color = color
            self.depth = depth
            self.confidence = confidence
            self.intrinsics = intrinsics
            self.cameraToWorld = cameraToWorld
        }
    }

    public struct Snapshot: Sendable {
        public var cloud: GaussianCloud
        public var report: InstantSplatter.Report
        public var keyframes: Int
        public var skipped: Int
        /// Upsampling plus splatting of the last keyframe.
        public var lastMilliseconds: Double
        /// Live training steps so far and the loss of the last one.
        public var trainingSteps = 0
        public var trainingLoss: Float = 0
    }

    /// Live training settings; the defaults keep each slice short (a few
    /// small patches, two threads) so ARKit keeps the CPU it needs.
    public struct Training: Sendable {
        public var parameters: SplatTrainer.Parameters
        public var budget = LiveTrainingBudget.Parameters()
        /// Views kept for training, newest first; older keyframes drop out.
        public var maxViews = 60
        public var thermal: @Sendable () -> ThermalLevel = { ThermalLevel.current }
        /// Seconds between snapshots that only report training progress.
        public var snapshotInterval: Double = 1

        public init() {
            var p = SplatTrainer.Parameters()
            p.patchesPerStep = 4
            p.patchSize = 64
            p.errorSampling = 0
            p.recentViews = 8
            p.recentShare = 0.7
            p.pruneEvery = 0
            p.threads = 2
            parameters = p
        }
    }

    /// Color solver passes for the splats a keyframe adds (T3 live), 0 = off.
    public var colorPasses: Int

    /// Working width (1920 x 1440 keyframes are box filtered by 4).
    public static let workingWidth = 480

    private let queue = DispatchQueue(label: "livesplat.instant", qos: .utility)
    private let lock = NSLock()
    private let onUpdate: @Sendable (Snapshot) -> Void

    // Guarded by `lock`.
    private var waiting = 0
    private var skipped = 0
    // Confined to `queue`.
    private let depthBackend: DepthBackend
    private let edgeFilter: DepthEdgeFilter?
    private var splatter: InstantSplatter
    private var keyframes = 0
    private let training: Training?
    private var trainer: SplatTrainer?
    private var trainingScheduled = false
    private var stopped = false
    private var lastReport = InstantSplatter.Report()
    private var lastMilliseconds = 0.0
    private var lastSnapshot = ContinuousClock.now
    private var trainingLoss: Float = 0
    // Guarded by `lock`.
    private var budget: LiveTrainingBudget

    /// - Parameter onUpdate: called on a background queue after each keyframe.
    public init(maxDepth: Float = .infinity, maxSplats: Int = 2_000_000,
                parameters: InstantSplatter.Parameters = .init(),
                training: Training? = nil, colorPasses: Int = 0, depth: DepthBackend? = nil,
                edgeFilter: DepthEdgeFilter? = DepthEdgeFilter(),
                onUpdate: @escaping @Sendable (Snapshot) -> Void) {
        let depthParameters = Self.depthParameters(maxDepth: maxDepth)
        var parameters = parameters
        parameters.maxSplats = maxSplats
        self.depthBackend = depth ?? .cpu(parameters: depthParameters)
        self.edgeFilter = edgeFilter
        self.splatter = InstantSplatter(parameters: parameters)
        self.training = training
        self.colorPasses = colorPasses
        self.budget = LiveTrainingBudget(parameters: training?.budget ?? .init())
        self.onUpdate = onUpdate
    }

    /// "CPU" or "GPU", for the scan screen.
    public var depthBackendName: String { depthBackend.name }

    /// Depth settings for a scan up to `maxDepth`; pass to `DepthBackend.best`.
    public static func depthParameters(maxDepth: Float) -> DepthUpsampler.Parameters {
        var p = DepthUpsampler.Parameters()
        p.maxDepth = maxDepth
        return p
    }

    /// Reports the time between two camera frames; late frames slow training down.
    public func reportFrame(interval: Double, expected: Double) {
        guard training != nil else { return }
        lock.lock()
        budget.frame(interval: interval, expected: expected)
        lock.unlock()
    }

    /// Waits until queued keyframes are processed (tests).
    public func flush() {
        queue.sync {}
    }

    /// Live training steps so far.
    public var trainingSteps: Int {
        queue.sync { trainer?.step ?? 0 }
    }

    /// Queues a keyframe; returns false if it was skipped because the
    /// previous one is still waiting.
    @discardableResult
    public func submit(_ input: Input) -> Bool {
        lock.lock()
        guard waiting == 0 else {
            skipped += 1
            lock.unlock()
            return false
        }
        waiting += 1
        lock.unlock()
        queue.async { [self] in
            lock.lock()
            waiting -= 1
            lock.unlock()
            process(input)
        }
        return true
    }

    /// Current cloud, after all queued keyframes; stops live training.
    public func finish() -> GaussianCloud {
        queue.sync {
            stopped = true
            return trainer?.cloud ?? splatter.cloud
        }
    }

    private var currentCloud: GaussianCloud { trainer?.cloud ?? splatter.cloud }

    private func process(_ input: Input) {
        let start = ContinuousClock.now
        if let trainer { splatter.replaceCloud(trainer.cloud) }
        // Flying pixels at silhouettes would become floating disks (E59).
        let raw = edgeFilter?.apply(input.depth, confidence: input.confidence).0 ?? input.depth
        let dense = depthBackend.upsample(raw, input.confidence, input.color.luma)
        let report = splatter.add(InstantKeyframe(color: input.color, depth: dense, intrinsics: input.intrinsics, cameraToWorld: input.cameraToWorld))
        keyframes += 1
        let view = TrainingView(image: input.color, camera: RenderCamera(pose: input.cameraToWorld, intrinsics: input.intrinsics, near: 0.05))
        if colorPasses > 0, report.added > 0 {
            // New splats blend with their neighbours; solve their colors
            // against this keyframe so they match it at once.
            var p = ColorSolver.Parameters()
            p.passes = colorPasses
            p.threads = 1
            p.only = (splatter.cloud.count - report.added)..<splatter.cloud.count
            var cloud = splatter.cloud
            ColorSolver.solve(&cloud, views: [view], parameters: p)
            splatter.replaceCloud(cloud)
        }
        if let training, !stopped, splatter.cloud.count > 0 {
            if trainer == nil {
                trainer = SplatTrainer(cloud: splatter.cloud, views: [view], parameters: training.parameters)
            } else {
                trainer!.sync(cloud: splatter.cloud, removed: report.removedIndices, newView: view, maxViews: training.maxViews)
            }
            scheduleTraining(after: 0)
        }
        let d = start.duration(to: .now)
        lastReport = report
        lastMilliseconds = Double(d.components.seconds) * 1000 + Double(d.components.attoseconds) / 1e15
        sendSnapshot()
    }

    private func sendSnapshot() {
        lock.lock()
        let skippedNow = skipped
        lock.unlock()
        lastSnapshot = .now
        onUpdate(Snapshot(cloud: currentCloud, report: lastReport, keyframes: keyframes, skipped: skippedNow,
                          lastMilliseconds: lastMilliseconds, trainingSteps: trainer?.step ?? 0, trainingLoss: trainingLoss))
    }

    // MARK: Live training

    private func scheduleTraining(after delay: Double) {
        guard !trainingScheduled, !stopped else { return }
        trainingScheduled = true
        queue.asyncAfter(deadline: .now() + delay) { [self] in
            trainingScheduled = false
            trainSlice()
        }
    }

    /// One training step, then a pause that keeps training to its share.
    private func trainSlice() {
        guard let training, !stopped, trainer != nil else { return }
        let thermal = training.thermal()
        lock.lock()
        let budget = self.budget
        lock.unlock()
        guard budget.share(thermal: thermal) >= training.budget.minimumShare else {
            scheduleTraining(after: training.budget.maximumPause)
            return
        }
        let start = ContinuousClock.now
        trainingLoss = trainer!.trainStep().loss
        let d = start.duration(to: .now)
        let work = Double(d.components.seconds) + Double(d.components.attoseconds) / 1e18
        if lastSnapshot.duration(to: .now) >= .seconds(training.snapshotInterval) { sendSnapshot() }
        scheduleTraining(after: budget.pause(afterWorking: work, thermal: thermal) ?? training.budget.maximumPause)
    }
}
