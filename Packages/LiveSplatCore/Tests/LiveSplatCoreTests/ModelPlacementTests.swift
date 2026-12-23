import Foundation
import Testing
@testable import LiveSplatCore

struct ModelPlacementTests {
    private func box(_ lo: SIMD3<Float>, _ hi: SIMD3<Float>) -> GaussianCloud {
        var cloud = GaussianCloud(count: 1000, shDegree: 0)
        for i in 0..<1000 {
            let g = SIMD3(Float(i % 10), Float(i / 10 % 10), Float(i / 100)) / 9, p = lo + (hi - lo) * g
            for a in 0..<3 { cloud.positions[i * 3 + a] = p[a] }
            cloud.rotations[i * 4] = 1
            cloud.logitOpacities[i] = 3
        }
        return cloud
    }

    @Test func objectStandsOnTheSurfaceInLifeSize() throws {
        let cloud = box([1, 0.7, -2], [1.4, 1.0, -1.8])
        var placement = try #require(ModelPlacement.object(cloud, viewer: [1.2, 1.5, 0]))
        #expect(placement.pose == nil)
        placement.put(at: [3, 0.4, 5], viewer: [3, 1.6, 7])
        let pose = try #require(placement.pose)
        #expect(length(pose.transform([1.2, 0.7, -1.9]) - [3, 0.4, 5]) < 1e-3)
        let a = pose.transform([1, 0.7, -2]), b = pose.transform([1.4, 1.0, -1.8])
        #expect(abs(length(b - a) - length(SIMD3<Float>(0.4, 0.3, 0.2))) < 1e-4)
        #expect(abs(b.y - a.y - 0.3) < 1e-4, "stays upright")
    }

    /// The side seen first in the viewer looks at the person, wherever they stand.
    @Test func frontTurnsToTheViewer() throws {
        let cloud = box([-0.1, 0, -0.1], [0.1, 0.2, 0.1])
        for viewer in [SIMD3<Float>(2, 1.5, 0), [0, 1.5, 2], [-1, 1.5, -1]] {
            var placement = try #require(ModelPlacement.object(cloud, viewer: [1, 0.5, 0]))
            placement.put(at: .zero, viewer: viewer)
            let front = try #require(placement.pose).rotate([1, 0, 0])
            #expect(dot(front, normalize(SIMD3(viewer.x, 0, viewer.z))) > 0.999)
            // Moving it later keeps the orientation the person chose.
            placement.turn(by: 0.5)
            let yaw = placement.yaw
            placement.put(at: [1, 0, 1], viewer: [0, 1, -3])
            #expect(placement.yaw == yaw)
        }
    }

    @Test func dragFollowsTheFinger() throws {
        var placement = ModelPlacement(pivot: .zero)
        placement.put(at: [0, 0, 0], viewer: [0, 1, 2])
        let eye = SIMD3<Float>(0, 1, 2)
        placement.drag(from: (eye, normalize([0, 0, 0] - eye)), to: (eye, normalize(SIMD3(0.3, 0, -0.2) - eye)))
        #expect(length(try #require(placement.anchor) - [0.3, 0, -0.2]) < 1e-4)
        let before = placement.anchor
        placement.drag(from: (eye, normalize([0, 0, 0] - eye)), to: (eye, normalize([0, 0.01, -1])))
        #expect(placement.anchor == before, "above the horizon there is no surface")
    }

    /// The room's camera sees a model point where the placed point is.
    @Test func cameraSeesThePlacedModel() throws {
        var placement = ModelPlacement(pivot: [0.5, 0, 0.5], front: [0, 0, 1])
        placement.put(at: [2, 0, -1], viewer: [1, 1.5, 1])
        let k = CameraIntrinsics(fx: 100, fy: 100, cx: 50, cy: 50, width: 100, height: 100)
        let camera = RenderCamera(pose: .lookAt(eye: [1, 1.5, 1], target: [2, 0, -1]), intrinsics: k)
        let seen = try #require(placement.camera(camera)), pose = try #require(placement.pose), p = SIMD3<Float>(0.6, 0.2, 0.3)
        let a = try #require(k.project(seen.view.transform(p))), b = try #require(k.project(camera.view.transform(pose.transform(p))))
        #expect(abs(a.x - b.x) < 1e-2 && abs(a.y - b.y) < 1e-2)
    }

    /// In a room the viewer stands where the photo was taken and looks the same way.
    @Test func roomPutsTheViewerAtAPhoto() throws {
        let start = Pose.lookAt(eye: [1, 1.5, 0], target: [1, 1.5, -2])
        var placement = ModelPlacement.room(box([-2, 0, -3], [2, 2.4, 3]), start: start)
        #expect(placement.pivot.x == 1 && placement.pivot.z == 0 && abs(placement.pivot.y) < 0.3)
        placement.put(at: [0, 0, 0], viewer: [-1, 1.5, 0]) // looks along +x
        #expect(dot(try #require(placement.pose).rotate([0, 0, -1]), [1, 0, 0]) > 0.999)
    }
}
