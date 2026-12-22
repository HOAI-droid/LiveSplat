import Foundation
import Testing
@testable import LiveSplatCore

@Suite struct SceneAlignerTests {
    @Test func rigidFitRecoversAMotion() throws {
        let t = Pose.exp(rotation: [0.3, -0.5, 0.2], translation: [1, 2, -0.5])
        var rng = SplitMix(seed: 4)
        let a = (0..<10).map { _ in SIMD3<Float>(rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1)) }
        let r = try #require(SceneAligner.rigid(a, a.map(t.transform)))
        #expect(r.distance(to: t) < 1e-4 && r.rotationAngle(to: t) < 1e-3)
    }

    /// Exact correspondences, wrong start: the adjustment finds the cameras.
    @Test func bundleAdjustmentFindsTheCameras() {
        let room = TestRoom(count: 12), k = TestRoom.full.scaled(toWidth: 480, height: 360)
        let start = room.drifted(centimeters: 4)
        var rng = SplitMix(seed: 9)
        var points: [SIMD3<Double>] = [], tracks: [[BundleAdjuster.Observation]] = []
        while points.count < 600 {
            let d = normalize(SIMD3<Float>(rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1))), eye = SIMD3<Float>(0, 1.2, 0)
            let p = eye + d * TestRoom.hit(eye, d).t
            var track: [BundleAdjuster.Observation] = []
            for (i, pose) in room.poses.enumerated() {
                let c = pose.inverse.transform(p)
                guard let uv = k.project(c), uv.x > 0, uv.y > 0, uv.x < 480, uv.y < 360 else { continue }
                // Every 20th match is wrong.
                let wrong: Float = rng.uniform(0, 1) < 0.05 ? 40 : 0
                track.append(.init(camera: i, pixel: uv + SIMD2(wrong, 0), depth: -c.z))
            }
            guard track.count >= 2 else { continue }
            tracks.append(track)
            points.append(SIMD3(Double(p.x), Double(p.y), Double(p.z)) + SIMD3(0.02, -0.03, 0.02))
        }
        var adjuster = BundleAdjuster()
        adjuster.parameters.pixelScales = [20, 6, 3]
        let first = adjuster.solve(cameras: start.map { .init(worldToCamera: $0.inverse, intrinsics: k) }, reference: start, points: points, tracks: tracks)
        #expect(first.medianBefore > 3 && first.medianAfter < 0.5, "\(first.medianBefore) -> \(first.medianAfter) px")
        // Second round from there, as SceneAligner does.
        let s = BundleAdjuster().solve(cameras: first.worldToCamera.map { .init(worldToCamera: $0, intrinsics: k) }, reference: start, points: first.points, tracks: tracks)
        let e = room.error(s.worldToCamera.map(\.inverse))
        #expect(e.max < 0.005, "\(e)")
    }

    @Test func findsDriftFromTheImages() throws {
        let room = TestRoom(count: 16), wrong = room.drifted(centimeters: 6)
        let frames = parallelMap(room.poses.count) { i in
            AlignmentFrame(luma: TestRoom.photo(room.poses[i], width: 480).luma, depth: TestRoom.depth(room.poses[i]), confidence: nil,
                           intrinsics: TestRoom.full.scaled(toWidth: 480, height: 360), cameraToWorld: wrong[i])
        }
        let before = room.error(wrong)
        let r = try #require(try SceneAligner().align(count: frames.count) { frames[$0] })
        let after = room.error(r.poses)
        #expect(after.median < 0.004 && after.max < 0.015, "\(before) -> \(after)")
        #expect(after.median < before.median / 4)
        #expect(r.pixelsAfter < 0.4 && r.constrained == frames.count)
    }

    /// Blank walls: nothing to match, the caller keeps ARKit's poses.
    @Test func withoutFeaturesThereIsNoResult() throws {
        let room = TestRoom(count: 6)
        let gray = GrayImage(width: 480, height: 360, values: .init(repeating: 0.5, count: 480 * 360))
        let r = try SceneAligner().align(count: 6) { i in
            AlignmentFrame(luma: gray, depth: TestRoom.depth(room.poses[i]), confidence: nil,
                           intrinsics: TestRoom.full.scaled(toWidth: 480, height: 360), cameraToWorld: room.poses[i])
        }
        #expect(r == nil)
    }
}
