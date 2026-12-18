// Runs depth upsampling and the instant splatter for keyframes during a
// scan, on its own serial queue. Keyframes arriving while one is still being
// processed are skipped (at most one waits), so the camera preview and ARKit
// tracking never wait for splats (CLAUDE.md: live operation).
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
    }

    /// Working width (1920 x 1440 keyframes are box filtered by 4).
    public static let workingWidth = 480

    private let queue = DispatchQueue(label: "livesplat.instant", qos: .utility)
    private let lock = NSLock()
    private let onUpdate: @Sendable (Snapshot) -> Void

    // Guarded by `lock`.
    private var waiting = 0
    private var skipped = 0
    // Confined to `queue`.
    private var upsampler: DepthUpsampler
    private var splatter: InstantSplatter
    private var keyframes = 0

    /// - Parameter onUpdate: called on a background queue after each keyframe.
    public init(maxDepth: Float = .infinity, maxSplats: Int = 2_000_000,
                parameters: InstantSplatter.Parameters = .init(),
                onUpdate: @escaping @Sendable (Snapshot) -> Void) {
        var upsampler = DepthUpsampler()
        upsampler.parameters.maxDepth = maxDepth
        var parameters = parameters
        parameters.maxSplats = maxSplats
        self.upsampler = upsampler
        self.splatter = InstantSplatter(parameters: parameters)
        self.onUpdate = onUpdate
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

    /// Current cloud, after all queued keyframes.
    public func finish() -> GaussianCloud {
        queue.sync { splatter.cloud }
    }

    private func process(_ input: Input) {
        let start = ContinuousClock.now
        let dense = upsampler.upsample(depth: input.depth, confidence: input.confidence, guide: input.color.luma)
        let report = splatter.add(InstantKeyframe(color: input.color, depth: dense, intrinsics: input.intrinsics, cameraToWorld: input.cameraToWorld))
        keyframes += 1
        let d = start.duration(to: .now)
        lock.lock()
        let skippedNow = skipped
        lock.unlock()
        onUpdate(Snapshot(cloud: splatter.cloud, report: report, keyframes: keyframes, skipped: skippedNow,
                          lastMilliseconds: Double(d.components.seconds) * 1000 + Double(d.components.attoseconds) / 1e15))
    }
}
