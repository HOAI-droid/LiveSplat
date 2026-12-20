// Keyframe choice (docs/KONZEPT.md, "Aufnahme"): a new keyframe is due after
// 5 cm of movement or 5° of rotation since the last one. The next eight frames
// form a window, and the sharpest of them becomes the keyframe.
//
// Sharpness is judged in two steps: motion blur is first estimated from the
// camera's motion and its exposure time (how far points at the scene depth
// move in the image, BlurEstimator); frames above the blur limit are dropped. Among the rest, a measured edge score (if supplied)
// decides, otherwise the lower blur estimate.
//
// The selector only ever holds one payload (the best frame of the current
// window), so ARKit frames are released early and the camera pool never runs dry.

import Foundation

public struct KeyframePolicy: Hashable, Sendable {
    public var minTranslation: Float = 0.05
    public var minRotationDegrees: Float = 5
    public var windowSize: Int = 8
    /// Frames with more estimated motion blur than this (pixels of the
    /// captured image) are never keyframes.
    public var maxBlurPixels: Float = 2

    public init() {}

    /// Policy for a scan mode: the blur limit is 2 px at the width the
    /// Feinschliff trains at (rooms 960 px, components 1920 px, E60), counted
    /// in pixels of the captured image. Blur below one training pixel cannot
    /// be seen in the result, so a stricter limit only slows the scan down.
    public static func forCapture(width captureWidth: Int, mode: ScanMode) -> KeyframePolicy {
        var p = KeyframePolicy()
        let working = min(captureWidth, ScanRefiner.workingWidth(for: mode))
        p.maxBlurPixels = 2 * Float(captureWidth) / Float(max(1, working))
        return p
    }

    public var minRotationRadians: Float { minRotationDegrees * .pi / 180 }
}

/// What the selector needs to know about a camera frame. Cheap to fill (< 1 ms).
public struct FrameSample: Sendable {
    public var timestamp: Double
    /// Camera-to-world.
    public var pose: Pose
    /// Horizontal focal length in pixels of the captured image.
    public var focalLengthPixels: Float
    public var exposureDuration: Double
    /// Typical scene distance in meters, used for the translational blur term.
    public var sceneDepth: Float?
    /// Measured edge score of the image (higher = sharper), see `Sharpness`.
    public var sharpness: Float?
    /// False while ARKit tracking is limited or not available.
    public var trackingNormal: Bool

    public init(timestamp: Double, pose: Pose, focalLengthPixels: Float, exposureDuration: Double, sceneDepth: Float? = nil, sharpness: Float? = nil, trackingNormal: Bool = true) {
        self.timestamp = timestamp
        self.pose = pose
        self.focalLengthPixels = focalLengthPixels
        self.exposureDuration = exposureDuration
        self.sceneDepth = sceneDepth
        self.sharpness = sharpness
        self.trackingNormal = trackingNormal
    }
}

public struct SelectedKeyframe<Payload> {
    public var sample: FrameSample
    public var payload: Payload
    public var blurPixels: Float
    /// Running number of the keyframe, starting at 0.
    public var index: Int
}

extension SelectedKeyframe: Sendable where Payload: Sendable {}

public struct KeyframeSelector<Payload> {
    public var policy: KeyframePolicy
    public private(set) var keyframeCount = 0
    public private(set) var lastKeyframePose: Pose?
    /// Number of windows that ended without any frame under the blur limit.
    public private(set) var blurryWindows = 0

    private var motion = BlurEstimator()
    private var windowFrames = 0
    private var windowActive = false
    private var best: (sample: FrameSample, payload: Payload, blur: Float)?

    public init(policy: KeyframePolicy = KeyframePolicy()) {
        self.policy = policy
    }

    /// True while a window is open, i.e. the caller should keep sending
    /// sharpness scores (they are only needed then).
    public var isCollecting: Bool { windowActive }

    /// Estimated motion blur in pixels between two frames (see BlurEstimator).
    public static func estimateBlur(from previous: FrameSample, to current: FrameSample) -> Float {
        BlurEstimator.blur(from: previous, to: current)
    }

    /// Feeds one frame. Returns a keyframe when a window completes.
    public mutating func process(_ sample: FrameSample, payload: Payload) -> SelectedKeyframe<Payload>? {
        // Every frame enters the motion history, also during limited tracking.
        let blur = motion.blur(for: sample) ?? .infinity
        guard sample.trackingNormal, sample.pose.isFinite else {
            // Poses during limited tracking are unreliable: drop the window.
            resetWindow()
            return nil
        }
        // Without a previous frame the motion is unknown: such a frame never wins (blur = infinity).

        if !windowActive {
            guard isKeyframeDue(sample.pose) else { return nil }
            windowActive = true
            windowFrames = 0
            best = nil
        }

        windowFrames += 1
        if blur <= policy.maxBlurPixels, isBetter(sample, blur: blur) {
            best = (sample, payload, blur)
        }
        guard windowFrames >= policy.windowSize else { return nil }

        guard let chosen = best else {
            // Everything was blurred: keep looking with a fresh window.
            blurryWindows += 1
            windowFrames = 0
            return nil
        }
        let keyframe = SelectedKeyframe(sample: chosen.sample, payload: chosen.payload, blurPixels: chosen.blur, index: keyframeCount)
        keyframeCount += 1
        lastKeyframePose = chosen.sample.pose
        resetWindow()
        return keyframe
    }

    /// Ends the scan: returns the best frame of an open window, if any.
    public mutating func flush() -> SelectedKeyframe<Payload>? {
        defer { resetWindow() }
        guard windowActive, let chosen = best else { return nil }
        let keyframe = SelectedKeyframe(sample: chosen.sample, payload: chosen.payload, blurPixels: chosen.blur, index: keyframeCount)
        keyframeCount += 1
        lastKeyframePose = chosen.sample.pose
        return keyframe
    }

    private func isKeyframeDue(_ pose: Pose) -> Bool {
        guard let last = lastKeyframePose else { return true }
        return pose.distance(to: last) >= policy.minTranslation
            || pose.rotationAngle(to: last) >= policy.minRotationRadians
    }

    private func isBetter(_ sample: FrameSample, blur: Float) -> Bool {
        guard let best else { return true }
        if let s = sample.sharpness, let b = best.sample.sharpness {
            return s > b
        }
        return blur < best.blur
    }

    private mutating func resetWindow() {
        windowActive = false
        windowFrames = 0
        best = nil
    }
}

/// Motion blur estimate from camera poses.
///
/// Points on a plane at the scene depth are moved from the earlier camera into
/// the later one; the largest image motion (center and four points at about
/// 60 % of the half-width) times exposure over elapsed time is the blur. Unlike
/// adding angular and linear speed, this lets rotation and translation cancel
/// where they do (panning towards the room's middle while walking sideways),
/// and a roll still counts at the off-center points.
///
/// Poses 1/60 s apart carry ARKit's tracking jitter, which looks like fast
/// motion. The estimate therefore compares with the frame at least `minSpan`
/// earlier, averaging the motion over about three frames at 60 Hz.
public struct BlurEstimator: Sendable {
    public var minSpan: Double = 0.045
    public var maxSpan: Double = 0.2
    private var history: [FrameSample] = []

    public init() {}

    /// Feeds one frame; returns its blur estimate in pixels, nil for the first frame.
    public mutating func blur(for sample: FrameSample) -> Float? {
        history.removeAll { sample.timestamp - $0.timestamp > maxSpan || $0.timestamp >= sample.timestamp }
        defer { history.append(sample) }
        let reference = history.last { sample.timestamp - $0.timestamp >= minSpan } ?? history.first
        return reference.map { Self.blur(from: $0, to: sample) }
    }

    public mutating func reset() { history.removeAll() }

    /// Normalized image points (x/-z, y/-z) the motion is measured at.
    static let points: [SIMD2<Float>] = [[0, 0], [0.4, 0], [-0.4, 0], [0, 0.3], [0, -0.3]]

    public static func blur(from previous: FrameSample, to current: FrameSample) -> Float {
        let dt = Float(current.timestamp - previous.timestamp)
        guard dt > 0 else { return 0 }
        // Without depth only rotation matters: points far away.
        let depth = current.sceneDepth.flatMap { $0 > 0 && $0.isFinite ? $0 : nil } ?? 100
        let previousToCurrent = current.pose.inverse * previous.pose
        var flow: Float = 0
        for p in points {
            let q = previousToCurrent.transform(SIMD3(p.x * depth, p.y * depth, -depth))
            // Behind or at the camera: the motion is huge.
            guard q.z < -1e-3 else { return .infinity }
            let moved = SIMD2(q.x / -q.z, q.y / -q.z) - p
            flow = max(flow, (moved * moved).sum().squareRoot())
        }
        return flow / dt * Float(current.exposureDuration) * current.focalLengthPixels
    }
}
