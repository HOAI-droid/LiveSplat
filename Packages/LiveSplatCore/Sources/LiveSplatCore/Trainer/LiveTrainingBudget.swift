// Time budget of the training during a scan (M6, T11 thermal controller).
//
// The trainer works in slices on its own queue and pauses between them, so
// it takes at most `share` of the wall time. The share shrinks when the
// phone gets warm (thermal state) and when camera frames arrive late
// (multiplicative back-off, slow recovery), so preview and ARKit tracking
// always come first (CLAUDE.md: live operation).

import Foundation

/// Mirrors `ProcessInfo.ThermalState`, which Linux Foundation does not have.
public enum ThermalLevel: Int, Comparable, Sendable {
    case nominal, fair, serious, critical

    public static func < (a: ThermalLevel, b: ThermalLevel) -> Bool { a.rawValue < b.rawValue }

    /// Fraction of the training share allowed at this level.
    public var factor: Float {
        switch self {
        case .nominal: 1
        case .fair: 0.6
        case .serious: 0.25
        case .critical: 0
        }
    }

    #if canImport(Darwin)
    public init(_ state: ProcessInfo.ThermalState) {
        switch state {
        case .nominal: self = .nominal
        case .fair: self = .fair
        case .serious: self = .serious
        default: self = .critical
        }
    }

    public static var current: ThermalLevel { ThermalLevel(ProcessInfo.processInfo.thermalState) }
    #else
    public static var current: ThermalLevel { .nominal }
    #endif
}

public struct LiveTrainingBudget: Sendable {
    public struct Parameters: Sendable {
        /// Largest share of wall time for training (concept: about 40 %).
        public var share: Float = 0.4
        /// A frame counts as late beyond this multiple of the expected interval.
        public var lateFactor: Double = 1.5
        /// Back-off per late frame and recovery per frame on time.
        public var backoff: Float = 0.7
        public var recovery: Float = 0.01
        /// Below this the trainer waits instead of taking tiny slices.
        public var minimumShare: Float = 0.02
        /// Longest pause, so training resumes quickly when the load drops.
        public var maximumPause: Double = 1
        public init() {}
    }

    public var parameters: Parameters
    /// 0...1, lowered by late frames.
    public private(set) var health: Float = 1
    public private(set) var lateFrames = 0

    public init(parameters: Parameters = .init()) {
        self.parameters = parameters
    }

    /// Reports the interval between two camera frames.
    public mutating func frame(interval: Double, expected: Double) {
        if interval > parameters.lateFactor * expected {
            health *= parameters.backoff
            lateFrames += 1
        } else {
            health = min(1, health + parameters.recovery)
        }
    }

    /// Current share of wall time for training.
    public func share(thermal: ThermalLevel) -> Float {
        parameters.share * health * thermal.factor
    }

    /// Pause after a slice of `work` seconds so training keeps to its share;
    /// nil means do not train now (check again after `maximumPause`).
    public func pause(afterWorking work: Double, thermal: ThermalLevel) -> Double? {
        let s = Double(share(thermal: thermal))
        guard s >= Double(parameters.minimumShare) else { return nil }
        return min(parameters.maximumPause, work * (1 - s) / s)
    }
}
