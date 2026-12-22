import Foundation
import Testing
@testable import LiveSplatCore

@Suite struct OrbitCameraTests {
    private func near(_ a: SIMD3<Float>, _ b: SIMD3<Float>, _ e: Float = 1e-4) -> Bool { length(a - b) < e }

    @Test func takesOverARecordedCamera() {
        let pose = Pose.lookAt(eye: [0.4, 1.4, -0.2], target: [2, 1.0, 1])
        let c = OrbitCamera(pose: pose, distance: 1.2)
        #expect(near(c.eye, pose.translation))
        #expect(near(c.forward, pose.rotate([0, 0, -1])))
        // Held in portrait the sensor image is rolled; the view stays upright.
        let rolled = pose * Pose.exp(rotation: [0, 0, .pi / 2], translation: .zero)
        #expect(near(OrbitCamera(pose: rolled).forward, c.forward) && near(OrbitCamera(pose: rolled).eye, c.eye))
    }

    @Test func lookingKeepsTheEyeAndMovingKeepsTheDirection() {
        var c = OrbitCamera(pose: .lookAt(eye: [0, 1.5, 0], target: [1, 1.4, -2]))
        let eye = c.eye
        c.look(deltaYaw: 0.7, deltaPitch: -0.2)
        #expect(near(c.eye, eye))
        let f = c.forward, axes = c.pose
        c.move(right: 0.3, up: 0.2, forward: 0.5)
        #expect(near(c.forward, f))
        #expect(near(c.eye - eye, axes.rotate([0.3, 0.2, -0.5]), 1e-3))
    }

    @Test func startsWhereMostOfTheRoomIsVisible() throws {
        var cloud = GaussianCloud(count: 2000, shDegree: 0)
        var rng = SplitMix(seed: 2)
        for i in 0..<cloud.count {
            cloud.positions[i * 3] = rng.uniform(-1, 1)
            cloud.positions[i * 3 + 1] = rng.uniform(0, 2)
            cloud.positions[i * 3 + 2] = -3
        }
        let away = Pose.lookAt(eye: [0, 1, 0], target: [0, 1, 3]), towards = Pose.lookAt(eye: [0.1, 1, 0], target: [0, 1, -3])
        let c = try #require(OrbitCamera.start(in: cloud, cameras: [away, towards, away]))
        #expect(near(c.eye, towards.translation))
        #expect(OrbitCamera.start(in: cloud, cameras: [away]) == nil)
    }
}
