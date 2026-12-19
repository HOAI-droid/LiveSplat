import Foundation
import Testing
@testable import LiveSplatCore

@Suite struct PoseRefinerTests {
    /// Depth of an axis-aligned room (5 x 2.6 x 4 m) with a box in it, ray cast at 256 x 192.
    static func depth(_ pose: Pose, _ k: CameraIntrinsics) -> DepthMap {
        let lo = SIMD3<Float>(-2.5, 0, -2), hi = SIMD3<Float>(2.5, 2.6, 2)
        let boxLo = SIMD3<Float>(0.6, 0, -1.6), boxHi = SIMD3<Float>(1.4, 0.9, -0.9)
        let boxLo2 = SIMD3<Float>(-1.8, 0, 0.8), boxHi2 = SIMD3<Float>(-1.1, 1.4, 1.5)
        var meters = [Float](repeating: 0, count: k.width * k.height)
        let o = pose.translation
        let forward = PoseRefiner.forward(pose)
        for y in 0..<k.height {
            for x in 0..<k.width {
                let c = k.unproject(u: Float(x) + 0.5, v: Float(y) + 0.5, depth: 1)
                let dir = pose.transform(c) - o
                // Inside the room: nearest exit through a wall.
                var t = Float.infinity
                for a in 0..<3 where dir[a] != 0 {
                    let tt = ((dir[a] > 0 ? hi[a] : lo[a]) - o[a]) / dir[a]
                    if tt > 0 { t = min(t, tt) }
                }
                for (bl, bh) in [(boxLo, boxHi), (boxLo2, boxHi2)] {
                    var tn: Float = -.infinity, tf: Float = .infinity
                    for a in 0..<3 {
                        let inv = 1 / dir[a]
                        var t0 = (bl[a] - o[a]) * inv, t1 = (bh[a] - o[a]) * inv
                        if t0 > t1 { swap(&t0, &t1) }
                        tn = max(tn, t0)
                        tf = min(tf, t1)
                    }
                    if tn <= tf, tn > 0 { t = min(t, tn) }
                }
                meters[y * k.width + x] = t * ((dir * forward).sum())
            }
        }
        return DepthMap(width: k.width, height: k.height, meters: meters)
    }

    /// A closed loop of 60 views around the room center, looking outward and slightly down.
    static func truth() -> [Pose] {
        (0..<60).map { i in
            let a = Float(i) / 60 * 2 * .pi
            let eye = SIMD3<Float>(0.9 * cos(a), 1.4, 0.7 * sin(a))
            let target = eye + SIMD3(cos(a + 0.6), -0.35, sin(a + 0.6))
            return Pose.lookAt(eye: eye, target: target)
        }
    }

    /// ARKit-like drift: 3 mm and 0.05° yaw per frame, accumulated.
    static func drifted(_ poses: [Pose]) -> [Pose] {
        var drift = Pose.identity
        return poses.enumerated().map { i, p in
            if i > 0 { drift = Pose(axis: [0, 1, 0], angle: 0.05 * .pi / 180, translation: [0.003, 0, 0.0015]) * drift }
            return drift * p
        }
    }

    static func meanError(_ a: [Pose], _ b: [Pose]) -> Float {
        zip(a, b).map { $0.distance(to: $1) }.reduce(0, +) / Float(a.count)
    }

    @Test func loopsRemoveDrift() {
        let k = CameraIntrinsics(fx: 1440, fy: 1440, cx: 960, cy: 720, width: 1920, height: 1440).scaled(toWidth: 256, height: 192)
        let truth = Self.truth()
        let observed = Self.drifted(truth)
        let inputs = zip(truth, observed).map { t, o in
            PoseRefiner.Input(depth: Self.depth(t, k), confidence: nil, intrinsics: k, cameraToWorld: o)
        }
        let result = PoseRefiner().refine(inputs)
        let before = Self.meanError(observed, truth), after = Self.meanError(result.poses, truth)
        print("pose refiner: loops \(result.loops.count)/\(result.candidates), rejected \(result.rejected), mean error \(before) -> \(after) m, \(result.seconds) s")
        #expect(!result.loops.isEmpty)
        #expect(after < before * 0.4)
    }

    @Test func noLoopsKeepsPoses() {
        let k = CameraIntrinsics(fx: 200, fy: 200, cx: 128, cy: 96, width: 256, height: 192)
        // A straight walk never revisits: poses stay as they are.
        let poses = (0..<20).map { Pose.lookAt(eye: [Float($0) * 0.2 - 2, 1.4, 0], target: [Float($0) * 0.2 - 2, 1.4, -1]) }
        let inputs = poses.map { PoseRefiner.Input(depth: Self.depth($0, k), confidence: nil, intrinsics: k, cameraToWorld: $0) }
        let result = PoseRefiner().refine(inputs)
        #expect(result.loops.isEmpty)
        #expect(result.maxShift == 0)
    }

    @Test func icpRecoversAKnownOffset() {
        let k = CameraIntrinsics(fx: 200, fy: 200, cx: 128, cy: 96, width: 256, height: 192)
        let a = Pose.lookAt(eye: [0.2, 1.4, 0.3], target: [1.5, 0.9, -1.5])
        let b = Pose.lookAt(eye: [0.0, 1.5, 0.1], target: [1.4, 1.0, -1.6])
        let wrongB = Pose(axis: [0, 1, 0], angle: 0.03, translation: [0.08, -0.03, 0.1]) * b
        let frames = [PoseRefiner.Prepared(.init(depth: Self.depth(a, k), confidence: nil, intrinsics: k, cameraToWorld: a)),
                      PoseRefiner.Prepared(.init(depth: Self.depth(b, k), confidence: nil, intrinsics: k, cameraToWorld: wrongB))]
        let loop = PoseRefiner().match(frames, 0, 1)
        #expect(loop != nil)
        if let loop {
            let expected = b.inverse * a
            #expect(loop.relative.distance(to: expected) < 0.01)
            #expect(loop.relative.rotationAngle(to: expected) < 0.005)
        }
    }
}
