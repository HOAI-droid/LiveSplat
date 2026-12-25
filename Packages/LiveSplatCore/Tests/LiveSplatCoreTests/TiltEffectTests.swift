import Foundation
import Testing
@testable import LiveSplatCore

/// Tilting the phone (E91).
@Suite struct TiltEffectTests {
    let orbit = OrbitCamera(target: [0.2, 1, -0.4], distance: 2, yaw: 0.4, pitch: 0.2)
    static let degree = Float.pi / 180

    /// `degrees` about right and up within half a second.
    func tilted(_ degrees: SIMD2<Float>, from start: TiltEffect = TiltEffect(), quarterTurns: Int = 0) -> TiltEffect {
        var t = start
        for _ in 0..<30 { _ = t.turn(rate: SIMD3(degrees.x, degrees.y, 0) * Self.degree * 2, seconds: 1 / 60, quarterTurns: quarterTurns) }
        return t
    }

    @Test func looksAroundTheMiddle() {
        let right = orbit.pose.rotate([1, 0, 0])
        // Top edge towards the eye: from above. Right edge away: from the left.
        let above = tilted([8, 0]).applied(to: orbit, inside: false), left = tilted([0, 8]).applied(to: orbit, inside: false)
        #expect(above.eye.y > orbit.eye.y + 0.1 && abs(above.yaw - orbit.yaw) < 1e-5)
        #expect(((left.eye - orbit.eye) * right).sum() < -0.1 && abs(left.pitch - orbit.pitch) < 1e-5)
        for c in [above, left] {
            #expect(c.target == orbit.target && c.distance == orbit.distance && abs(length(c.eye - c.target) - 2) < 1e-4)
        }
        #expect(TiltEffect().applied(to: orbit, inside: false) == orbit)
    }

    @Test func staysWithinItsLimitsAndAnswersAtOnceOnTheWayBack() {
        let far = tilted([0, 90])
        #expect(abs(abs(far.applied(to: orbit, inside: false).yaw - orbit.yaw) - TiltEffect.mostOutside) < 0.002)
        #expect(abs(abs(far.applied(to: orbit, inside: true).yaw - orbit.yaw) - TiltEffect.mostInside) < 0.001)
        // 90° too far, but 20° back are enough for the plain view.
        let back = tilted([0, -20], from: far).applied(to: orbit, inside: false)
        #expect(abs(back.yaw - orbit.yaw) < 0.5 * Self.degree)
    }

    @Test func aHandAtRestDrawsNothing() {
        var t = TiltEffect()
        for i in 0..<600 { // 0.1° of trembling, five times a second, and a sensor that drifts
            let trembling = 0.1 * Self.degree * 2 * .pi * 5 * cos(Float(i) / 60 * 2 * .pi * 5)
            let draws = t.turn(rate: [trembling, 0.004, 3], seconds: 1 / 60)
            #expect(!draws)
        }
        #expect(t.isResting)
        #expect(!t.turn(rate: [.nan, 1, 0], seconds: 1 / 60) && !t.turn(rate: [1, 1, 0], seconds: 0))
    }

    /// Held sideways: the same movement as seen by the eye, in the axes of the phone.
    @Test func worksInLandscape() {
        let upright = tilted([5, 8]).applied(to: orbit, inside: false)
        for (turns, degrees) in [(1, SIMD2<Float>(8, -5)), (2, [-5, -8]), (3, [-8, 5])] {
            let c = tilted(degrees, quarterTurns: turns).applied(to: orbit, inside: false)
            #expect(length(c.eye - upright.eye) < 1e-4)
        }
    }

    @Test func glidesBackWhenSwitchedOff() {
        var t = tilted([10, 10]), frames = 0
        while t.release(seconds: 1 / 60) { frames += 1 }
        #expect(t.isResting && frames > 10 && frames < 90, "\(frames)")
        #expect(t.applied(to: orbit, inside: false) == orbit)
    }
}
