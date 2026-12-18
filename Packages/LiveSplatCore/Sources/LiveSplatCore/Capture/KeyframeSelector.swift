// Keyframe choice (docs/KONZEPT.md, "Aufnahme"): a new keyframe is due after
// 5 cm of movement or 5° of rotation since the last one. The next eight frames
// form a window, and the sharpest of them becomes the keyframe.
//
// Sharpness is judged in two steps: motion blur is first estimated from the
// camera's angular and linear speed and its exposure time; frames above the
// blur limit are dropped. Among the rest, a measured edge score (if supplied)
// decides, otherwise the lower blur estimate.
//
// The selector only ever holds one payload (the best frame of the current
// window), so ARKit frames are released early and the camera pool never runs dry.

import Foundation

public struct KeyframePolicy: Hashable, Sendable {
    public var minTranslation: Float = 0.05
    public var minRotationDegrees: Float = 5
    public var windowSize: Int = 8
    /// Frames with more estimated motion blur than this are never keyframes.
    public var maxBlurPixels: Float = 2

    public init() {}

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

    private var previous: FrameSample?
    private var windowFrames = 0
    private var windowActive = false
    private var best: (sample: FrameSample, payload: Payload, blur: Float)?

    public init(policy: KeyframePolicy = KeyframePolicy()) {
        self.policy = policy
    }

    /// True while a window is open, i.e. the caller should keep sending
    /// sharpness scores (they are only needed then).
    public var isCollecting: Bool { windowActive }

    /// Estimated motion blur in pixels between two consecutive frames.
    public static func estimateBlur(from previous: FrameSample, to current: FrameSample) -> Float {
        let dt = Float(current.timestamp - previous.timestamp)
        guard dt > 0 else { return 0 }
        let exposure = Float(current.exposureDuration)
        let angularSpeed = previous.pose.rotationAngle(to: current.pose) / dt
        var blur = angularSpeed * exposure * current.focalLengthPixels
        if let depth = current.sceneDepth, depth > 0 {
            let speed = previous.pose.distance(to: current.pose) / dt
            blur += speed * exposure * current.focalLengthPixels / depth
        }
        return blur
    }

    /// Feeds one frame. Returns a keyframe when a window completes.
    public mutating func process(_ sample: FrameSample, payload: Payload) -> SelectedKeyframe<Payload>? {
        defer { previous = sample }
        guard sample.trackingNormal, sample.pose.isFinite else {
            // Poses during limited tracking are unreliable: drop the window.
            resetWindow()
            return nil
        }
        // Without a previous frame the motion is unknown: such a frame never wins.
        let blur = previous.map { Self.estimateBlur(from: $0, to: sample) } ?? .infinity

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
