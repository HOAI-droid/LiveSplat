// Scan hints: turns per-frame measurements (tracking state, estimated motion
// blur, exposure, distance, keyframe progress) into at most one hint for the
// person scanning. Platform independent, so the rules are tested on Linux;
// ARCaptureSession feeds it, the app shows the text.
//
// Hints appear only after their condition has held for `showAfter` and stay
// for at least `holdFor`, so they do not flicker.

import Foundation

public enum TrackingQuality: Equatable, Sendable {
    case normal
    case initializing
    case excessiveMotion
    case insufficientFeatures
    case relocalizing
    case notAvailable
}

/// One hint, ordered by priority (first wins).
public enum ScanHint: Int, Comparable, CaseIterable, Sendable {
    /// Tracking lost: go back to a place seen before.
    case trackingLost
    /// Moving or turning too fast: keyframes would be blurred.
    case slowDown
    /// Long exposure: blur comes quickly, more light helps.
    case moreLight
    /// Too little texture for tracking.
    case moreTexture
    /// Nearer than LiDAR measures reliably.
    case tooClose
    /// Surfaces mostly beyond the depth limit of the mode.
    case tooFar
    /// Standing still for a while: move on to new areas.
    case keepMoving

    public static func < (a: ScanHint, b: ScanHint) -> Bool { a.rawValue < b.rawValue }
}

public struct ScanAdvisor: Sendable {
    public struct Policy: Sendable {
        /// Share of the keyframe blur limit from which "slow down" appears.
        public var blurWarning: Float = 0.8
        /// Exposure from which "more light" is shown (with blur, or after the lock).
        public var longExposure: Double = 1.0 / 40
        /// "More light" after the exposure lock is shown this long, then only with blur.
        public var lightHintSeconds: Double = 4
        public var minDepth: Float = 0.3
        /// Share of the mode's depth limit beyond which "too far" appears.
        public var farShare: Float = 0.9
        /// No keyframe for this long while tracking is fine: "keep moving".
        public var idleSeconds: Double = 5
        public var showAfter: Double = 0.5
        public var holdFor: Double = 1.5
        /// Blur is smoothed over this many frames (median).
        public var blurWindow = 15

        public init() {}
    }

    public struct Observation: Sendable {
        public var timestamp: Double
        public var tracking: TrackingQuality
        /// Estimated motion blur of this frame in pixels (KeyframeSelector.estimateBlur).
        public var blurPixels: Float?
        public var exposureSeconds: Double
        /// Median scene depth in meters, if measured.
        public var sceneDepth: Float?
        public var keyframes: Int
        /// Windows dropped because every frame was blurred.
        public var blurryWindows: Int

        public init(timestamp: Double, tracking: TrackingQuality, blurPixels: Float?, exposureSeconds: Double,
                    sceneDepth: Float?, keyframes: Int, blurryWindows: Int) {
            self.timestamp = timestamp
            self.tracking = tracking
            self.blurPixels = blurPixels
            self.exposureSeconds = exposureSeconds
            self.sceneDepth = sceneDepth
            self.keyframes = keyframes
            self.blurryWindows = blurryWindows
        }
    }

    public var policy: Policy
    public let maxBlurPixels: Float
    public let maxDepth: Float
    public private(set) var hint: ScanHint?

    private var blurs: [Float] = []
    private var start: Double?
    private var lastKeyframeTime: Double?
    private var keyframes = 0
    private var blurryWindows = 0
    private var lastBlurryWindow: Double?
    private var candidate: (hint: ScanHint, since: Double)?
    private var shownSince: Double = -.infinity
    private var conditionGone: Double?

    public init(maxBlurPixels: Float, maxDepth: Float, policy: Policy = Policy()) {
        self.maxBlurPixels = maxBlurPixels
        self.maxDepth = maxDepth
        self.policy = policy
    }

    /// Feeds one frame; returns true when the shown hint changed.
    @discardableResult
    public mutating func observe(_ o: Observation) -> Bool {
        let before = hint
        let now = o.timestamp
        if start == nil { start = now }
        if o.keyframes != keyframes || lastKeyframeTime == nil {
            keyframes = o.keyframes
            lastKeyframeTime = now
        }
        if o.blurryWindows > blurryWindows {
            blurryWindows = o.blurryWindows
            lastBlurryWindow = now
        }
        if let b = o.blurPixels, b.isFinite {
            blurs.append(b)
            if blurs.count > policy.blurWindow { blurs.removeFirst(blurs.count - policy.blurWindow) }
        }

        let wanted = condition(o, now: now)
        // Debounce: a new condition must hold for `showAfter`.
        if let w = wanted {
            if candidate?.hint != w { candidate = (w, now) }
        } else {
            candidate = nil
        }
        let ready = candidate.flatMap { now - $0.since >= policy.showAfter ? $0.hint : nil }
        if let ready {
            // A more important hint replaces the shown one at once; a less
            // important one waits until the shown one has had its time.
            if hint == nil || ready < hint! || ready == hint || now - shownSince >= policy.holdFor {
                if ready != hint { shownSince = now }
                hint = ready
            }
            conditionGone = nil
        } else if hint != nil {
            // Hold the last hint a little after its condition is gone.
            if conditionGone == nil { conditionGone = now }
            if now - conditionGone! >= policy.showAfter && now - shownSince >= policy.holdFor {
                hint = nil
                conditionGone = nil
            }
        }
        return hint != before
    }

    /// The most important condition that holds right now.
    func condition(_ o: Observation, now: Double) -> ScanHint? {
        var hints: [ScanHint] = []
        switch o.tracking {
        case .relocalizing, .notAvailable: hints.append(.trackingLost)
        case .excessiveMotion: hints.append(.slowDown)
        case .insufficientFeatures: hints.append(.moreTexture)
        case .initializing, .normal: break
        }
        let blur = median(blurs)
        let blurry = blur.map { $0 >= policy.blurWarning * maxBlurPixels } ?? false
            || lastBlurryWindow.map { now - $0 < 2 } ?? false
        let dark = o.exposureSeconds >= policy.longExposure
        if blurry { hints.append(dark ? .moreLight : .slowDown) }
        if dark, let start, now - start < policy.lightHintSeconds { hints.append(.moreLight) }
        if let d = o.sceneDepth, d > 0 {
            if d < policy.minDepth { hints.append(.tooClose) }
            if d > policy.farShare * maxDepth { hints.append(.tooFar) }
        }
        if o.tracking == .normal, !blurry, let last = lastKeyframeTime, now - last >= policy.idleSeconds {
            hints.append(.keepMoving)
        }
        return hints.min()
    }

    private func median(_ a: [Float]) -> Float? {
        guard a.count >= 3 else { return nil }
        return a.sorted()[a.count / 2]
    }
}
