import Foundation
import Testing
@testable import LiveSplatCore

@Suite struct FloatingSplatsTests {
    static let k = CameraIntrinsics(fx: 60, fy: 60, cx: 32, cy: 24, width: 64, height: 48)

    /// Cameras side by side, all looking at a wall at z = -3 through `depth`.
    static func surfaces(_ count: Int, depth: (Int, Int) -> Float = { _, _ in 3 }) -> [FloatingSplats.Surface] {
        let map = DepthMap(width: 64, height: 48, meters: (0..<(64 * 48)).map { depth($0 % 64, $0 / 64) })
        return (0..<count).map { i in
            var pose = Pose.identity
            pose.translation = SIMD3(Float(i) * 0.05, 0, 0)
            return .init(camera: RenderCamera(pose: pose, intrinsics: k, near: 0.05), depth: map)
        }
    }

    @Test func onlySplatsInFreeSpaceFloat() {
        let points: [Float] = [0, 0, -3, // on the wall
                               0, 0, -2.9, // within the tolerance
                               0, 0, -1.5, // in the middle of the room
                               0, 0, -4, // behind the wall: unknown, not empty
                               0, 0, 2, // behind the cameras
                               9, 0, -1] // seen by nobody
        #expect(FloatingSplats().find(positions: points, surfaces: Self.surfaces(4)) == [false, false, true, false, false, false])
        // Two views are not enough to be sure, nor are pixels without a measurement.
        #expect(!FloatingSplats().find(positions: points, surfaces: Self.surfaces(2)).contains(true))
        #expect(!FloatingSplats().find(positions: points, surfaces: Self.surfaces(4) { _, _ in 0 }).contains(true))
    }

    /// A splat on the rim of a near object, one pixel off its measured
    /// silhouette, belongs to the object.
    @Test func rimsBelongToTheFrontSide() {
        let object = Self.surfaces(1) { x, _ in x < 32 ? 1 : 3 }
        var rule = FloatingSplats()
        rule.minViews = 1
        let k = Self.k
        func at(_ u: Float) -> [Float] { let p = k.unproject(u: u, v: 24, depth: 1); return [p.x, p.y, p.z] }
        #expect(rule.find(positions: at(31.5) + at(32.5) + at(35.5), surfaces: object) == [false, false, true])
    }

    /// Some views may disagree (glass, a wrong pose): the share decides.
    @Test func shareDecides() {
        let wall = Self.surfaces(4), near = Self.surfaces(8) { _, _ in 1.5 }
        #expect(FloatingSplats().find(positions: [0, 0, -1.5], surfaces: wall + near) == [true])
        #expect(FloatingSplats().find(positions: [0, 0, -1.5], surfaces: wall + near + near) == [false])
    }
}
