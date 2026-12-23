import Foundation
import Testing
@testable import LiveSplatCore

@Suite struct CoverageMapTests {
    private func map(_ poses: [Pose]) -> CoverageMap {
        var parameters = CoverageMap.Parameters()
        parameters.detail = 1 // only the directions count here
        var m = CoverageMap(parameters: parameters)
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
        let green = (0..<dots.count).filter { dots.baseColor($0).y > dots.baseColor($0).x + 0.1 }.count
        #expect(green == m.covered)
        // Dots lie on the walls of the room.
        #expect((0..<dots.count).allSatisfy { i in
            let p = dots.position(i)
            return (0..<3).contains { min(abs(p[$0] - TestRoom.lo[$0]), abs(p[$0] - TestRoom.hi[$0])) < 0.01 }
        })
    }

    /// Enough directions, but too far away or blurred: yellow; a closer walk turns it green.
    @Test func sharpnessNeedsDistanceAndCalm() {
        func walk(_ m: inout CoverageMap, z: Float, blur: Float) {
            for i in 0..<8 {
                let pose = Pose.lookAt(eye: [Float(i) * 0.2 - 0.7, 1.2, z], target: [0, 1.2, -1.5])
                m.add(depth: TestRoom.depth(pose), confidence: nil, intrinsics: TestRoom.full, cameraToWorld: pose, maxDepth: 5, blurPixels: blur)
            }
        }
        let k = TestRoom.full, wall = SIMD3<Float>(0, 1.2, TestRoom.lo.z)
        var p = CoverageMap.Parameters()
        p.trainingWidth = k.width
        p.detail = 1.8 / k.fx // sharp up to 1.8 m
        var m = CoverageMap(parameters: p)
        walk(&m, z: wall.z + 2.5, blur: 0)
        #expect(m.state(at: wall) == .coarse)
        var blurred = m
        walk(&blurred, z: wall.z + 1.2, blur: 4)
        #expect(blurred.state(at: wall) == .coarse)
        walk(&m, z: wall.z + 1.2, blur: 0.5)
        #expect(m.state(at: wall) == .good && m.covered > blurred.covered)
        #expect(m.state(at: wall + SIMD3(0, 0, 0.5)) == nil)
    }

    /// Too many cells: coarser ones, and areas scanned later still get dots.
    @Test func coarsensInsteadOfStopping() {
        var p = CoverageMap.Parameters()
        p.maxCells = 400
        var m = CoverageMap(parameters: p)
        for i in 0..<12 {
            let a = Float(i) * .pi / 6, pose = Pose.lookAt(eye: [0, 1.2, 0], target: [sin(a), 1.1, cos(a)])
            m.add(depth: TestRoom.depth(pose), confidence: nil, intrinsics: TestRoom.full, cameraToWorld: pose, maxDepth: 5)
        }
        #expect(m.count <= 400 && m.parameters.cellSize > 0.03)
        let dots = m.dots
        for wall in [TestRoom.lo.x, TestRoom.hi.x] {
            #expect((0..<dots.count).contains { abs(dots.position($0).x - wall) < 0.05 })
        }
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
        #expect(m.count > 10 && m.count <= 50 && m.parameters.cellSize > 0.03)
    }
}
