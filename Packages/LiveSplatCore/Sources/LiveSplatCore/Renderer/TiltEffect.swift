// Tilting the phone moves the camera a little around what is in the middle of
// the picture (E91): near things shift against far ones, as if one looked into
// a box behind the screen. Platform independent; the app feeds in the gyroscope.

import Foundation

public struct TiltEffect: Sendable, Equatable {
    /// Tilt with the full effect. Beyond it the resting position comes along,
    /// so the phone can be held any way, and tilting back answers at once.
    static let reach: Float = 20 * .pi / 180
    /// Trembling of the hand up to here does nothing.
    static let slack: Float = 0.25 * .pi / 180
    /// Slower than anyone tilts on purpose: a phone at rest costs no GPU time.
    static let slowest: Float = 0.01
    /// Largest turn of the camera. Smaller inside a room, where walls are near.
    static let mostOutside: Float = 12 * .pi / 180, mostInside: Float = 6 * .pi / 180

    /// How much of the effect: 1 = as designed, 0 = none.
    public var strength: Float = 1
    /// Seconds the picture takes to catch up with the hand. The picture hangs
    /// on it like on a damped spring, so it starts and stops gently.
    public var ease: Float = 0.12

    /// Radians about the right and the up axis of the screen.
    private var tilt = SIMD2<Float>.zero
    /// `tilt` without the trembling, the place the picture moves to.
    private var goal = SIMD2<Float>.zero
    private var shown = SIMD2<Float>.zero
    private var speed = SIMD2<Float>.zero
    /// Rate without the trembling (about a third of a second).
    private var pace = SIMD2<Float>.zero
    /// Seconds the sensor still counts: turning back passes through a standstill.
    private var awake: Float = 0

    public init() {}

    public var isResting: Bool { shown == .zero && goal == .zero }

    /// Someone tilts on purpose: other work should leave the GPU to the picture.
    public var isMoving: Bool { Self.size(speed) > 0.02 }

    /// `rate`: radians per second about the axes of the phone held upright
    /// (right, up, out of the screen), right-hand rule. `quarterTurns`: how
    /// often the phone is turned counterclockwise against that. True if the
    /// picture changes.
    public mutating func turn(rate: SIMD3<Float>, seconds: Float, quarterTurns: Int = 0) -> Bool {
        let turned: SIMD2<Float> = switch quarterTurns & 3 {
        case 1: SIMD2(-rate.y, rate.x)
        case 2: SIMD2(-rate.x, -rate.y)
        case 3: SIMD2(rate.y, -rate.x)
        default: SIMD2(rate.x, rate.y)
        }
        guard seconds > 0, turned.x.isFinite, turned.y.isFinite else { return false }
        pace += (turned - pace) * min(1, 3 * seconds)
        awake = Self.size(pace) > Self.slowest ? 0.3 : awake - seconds
        if awake > 0 {
            tilt += turned * min(seconds, 0.1)
            let size = Self.size(tilt)
            if size > Self.reach { tilt *= Self.reach / size }
            let way = tilt - goal, far = Self.size(way)
            if far > Self.slack { goal += way * ((far - Self.slack) / far) }
        }
        return follow(min(seconds, 0.1))
    }

    /// Critically damped spring, solved exactly: the same movement at any frame rate.
    private mutating func follow(_ seconds: Float) -> Bool {
        let way = shown - goal
        if Self.size(way) < 2e-5, Self.size(speed) < 2e-4 {
            let changed = shown != goal
            (shown, speed) = (goal, .zero)
            return changed
        }
        let w = 2 / max(ease, 0.01), e = exp(-w * seconds), k = (speed + w * way) * seconds
        shown = goal + (way + k) * e
        speed = (speed - w * k) * e
        return true
    }

    /// Glides back to the plain view; true while the picture changes.
    public mutating func release(seconds: Float) -> Bool {
        guard !isResting else { return false }
        shown *= max(0, 1 - 8 * min(max(0, seconds), 0.1))
        if Self.size(shown) < 0.1 * Self.slack { shown = .zero }
        (tilt, goal) = (shown, shown)
        (pace, speed) = (.zero, .zero)
        return true
    }

    /// The camera to draw. Top edge towards the eye: seen from higher up;
    /// right edge away: seen from further left.
    public func applied(to orbit: OrbitCamera, inside: Bool) -> OrbitCamera {
        let size = Self.size(shown)
        guard size > 0 else { return orbit }
        // Gently levels off towards the end.
        let angle = (inside ? Self.mostInside : Self.mostOutside) * sin(min(1, size / Self.reach) * .pi / 2) * strength
        var camera = orbit
        camera.orbit(deltaYaw: -shown.y / size * angle, deltaPitch: shown.x / size * angle)
        return camera
    }

    private static func size(_ v: SIMD2<Float>) -> Float { (v * v).sum().squareRoot() }
}
