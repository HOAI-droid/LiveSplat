import Foundation
import Testing
@testable import LiveSplatCore

@Suite struct CoverageMapTests {
    private func map(_ poses: [Pose]) -> CoverageMap {
        var m = CoverageMap()
        for p in poses {
            m.add(depth: TestRoom.depth(p), confidence: nil, intrinsics: TestRoom.full, cameraToWorld: p, maxDepth: 5)
        }
        return m
    }

    /// Many photos from one spot are not enough, walking past the wall is.
    @Test func needsSeveralDirections() {
        let still = map((0..<8).map { _ in Pose.lookAt(eye: [0, 1.2, 1], target: [0, 1.2, -1.5]) })
        #expect(still.count > 300 && still.covered == 0 && still.share == 0)
        let walked = map((0..<8).map { i in
            let x = Float(i) * 0.2 - 0.7
            return Pose.lookAt(eye: [x, 1.2, 1], target: [x * 0.3, 1.2, -1.5])
        })
        #expect(walked.share > 0.5, "\(walked.share)")
    }

    @Test func dotsShowTheState() {
        let m = map((0..<8).map { i in Pose.lookAt(eye: [Float(i) * 0.2 - 0.7, 1.2, 1], target: [0, 1.2, -1.5]) })
        let dots = m.dots
        #expect(dots.count == m.count && dots.isConsistent)
        let green = (0..<dots.count).filter { dots.baseColor($0).y > dots.baseColor($0).x }.count
        #expect(green == m.covered)
        // Dots lie on the walls of the room.
        #expect((0..<dots.count).allSatisfy { i in
            let p = dots.position(i)
            return (0..<3).contains { min(abs(p[$0] - TestRoom.lo[$0]), abs(p[$0] - TestRoom.hi[$0])) < 0.01 }
        })
    }

    @Test func respectsLimits() {
        var p = CoverageMap.Parameters()
        p.maxCells = 50
        var m = CoverageMap(parameters: p)
        let pose = Pose.lookAt(eye: [0, 1.2, 1], target: [0, 1.2, -1.5])
        m.add(depth: TestRoom.depth(pose), confidence: ConfidenceMap(width: 128, height: 96, values: .init(repeating: 1, count: 128 * 96)),
              intrinsics: TestRoom.full, cameraToWorld: pose, maxDepth: 5)
        #expect(m.count == 0)
        m.add(depth: TestRoom.depth(pose), confidence: nil, intrinsics: TestRoom.full, cameraToWorld: pose, maxDepth: 5)
        #expect(m.count == 50)
    }
}
