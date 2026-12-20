import Foundation
import Testing
@testable import BenchKit
import LiveSplatCore

@Suite struct PoseConsistencyTests {
    @Test func exactPosesAgreeAndAJumpStandsOut() {
        var frames = SyntheticRoom.frames(count: 24)
        let clean = PoseConsistency.check(frames)
        #expect(!clean.consecutive.isEmpty)
        #expect((clean.consecutive.map(\.median).max() ?? 1) < 0.01)

        // Frame 10 shifted 10 cm sideways, as after a relocalization jump.
        frames[10].pose.translation += SIMD3(0.1, 0, 0)
        let jumped = PoseConsistency.check(frames)
        let worst = jumped.consecutive.max { $0.median < $1.median }!
        #expect([9, 10].contains(worst.to) || [10, 11].contains(worst.from))
        #expect(worst.median > 0.02)
    }
}

@Suite struct ScanPosesTests {
    /// Correcting a scan writes transforms.json, keeps ARKit's poses and
    /// starts from them again on a second run.
    @Test func correctPosesKeepsARKitPoses() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("poses-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        _ = try CaptureInspectionTests().writeSimulatedScan(to: dir)
        let before = try ScanDatasetReader.frames(root: dir)
        let refiner = ScanRefiner(scan: dir)
        _ = try refiner.correctPoses()
        let json = try JSONSerialization.jsonObject(with: Data(contentsOf: dir.appendingPathComponent("transforms.json"))) as! [String: Any]
        let frames = json["frames"] as! [[String: Any]]
        #expect(frames.allSatisfy { $0["arkit_transform_matrix"] != nil })
        let arkit = try ScanDatasetReader.frames(root: dir, arkit: true)
        #expect(zip(before, arkit).allSatisfy { $0.cameraToWorld.distance(to: $1.cameraToWorld) < 1e-6 })
        let first = try ScanDatasetReader.frames(root: dir).map(\.cameraToWorld)
        _ = try refiner.correctPoses()
        let second = try ScanDatasetReader.frames(root: dir).map(\.cameraToWorld)
        #expect(zip(first, second).allSatisfy { $0.distance(to: $1) < 1e-5 })
    }
}
