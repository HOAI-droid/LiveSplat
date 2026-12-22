import Foundation
import Testing
@testable import LiveSplatCore

@Suite struct ScanReconstructorTests {
    @Test func plannedWidthFollowsTargetAndBudget() {
        let gb: UInt64 = 1 << 30
        #expect(ScanImage.plannedWidth(fullWidth: 1920, fullHeight: 1440, target: 960, keyframes: 300, budgetBytes: gb * 3 / 2, bytesPerPixel: 5) == 960)
        // Component in 4K at 1920 px: 180 keyframes need 1.9 GB, the budget forces 1280 px.
        #expect(ScanImage.plannedWidth(fullWidth: 3840, fullHeight: 2160, target: 1920, keyframes: 180, budgetBytes: gb * 3 / 2, bytesPerPixel: 5) == 1280)
        #expect(ScanImage.plannedWidth(fullWidth: 1920, fullHeight: 1440, target: 3840, keyframes: 10, budgetBytes: gb, bytesPerPixel: 5) == 1920)
        #expect(ScanImage.workingWidth(for: .room) == 960)
        #expect(ScanImage.workingWidth(for: .component) == 1920)
    }

    @Test func readsPPM() throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("\(UUID().uuidString).ppm")
        defer { try? FileManager.default.removeItem(at: url) }
        let bytes: [UInt8] = [255, 0, 0, 255, 0, 0, 0, 0, 255, 0, 0, 255, 255, 0, 0, 255, 0, 0, 0, 0, 255, 0, 0, 255]
        try (Data("P6\n4 2\n255\n".utf8) + Data(bytes)).write(to: url)
        let image = try ScanImage.decode(url, width: 2)
        #expect(image.width == 2 && image.height == 1)
        #expect(image[0, 0] == [1, 0, 0] && image[1, 0] == [0, 0, 1])
    }

    /// Aligning writes the poses, keeps ARKit's and starts from them again.
    @Test func alignKeepsARKitPoses() throws {
        let room = TestRoom(count: 10, turns: 0.4), wrong = room.drifted(centimeters: 4)
        let (scan, loader) = try room.scan(poses: wrong)
        defer { try? FileManager.default.removeItem(at: scan) }
        let reconstructor = ScanReconstructor(scan: scan, loadImage: loader)
        _ = try #require(try reconstructor.align())
        let first = try ScanDatasetReader.frames(root: scan).map(\.cameraToWorld)
        #expect(room.error(first).median < 0.005)
        let arkit = try ScanDatasetReader.frames(root: scan, arkit: true).map(\.cameraToWorld)
        #expect(zip(arkit, wrong).allSatisfy { $0.distance(to: $1) < 1e-5 })
        _ = try reconstructor.align()
        let second = try ScanDatasetReader.frames(root: scan).map(\.cameraToWorld)
        #expect(zip(first, second).allSatisfy { $0.distance(to: $1) < 1e-4 })
    }

    /// The sensor's x axis points down in portrait: one clockwise turn.
    @Test func previewsAreTurnedUpright() {
        let level = Pose.lookAt(eye: .zero, target: [0, 0, -1])
        #expect(level.uprightQuarterTurns == 0)
        for (degrees, turns) in [(Float(-90), 1), (180, 2), (90, 3)] {
            let rolled = level * Pose(axis: [0, 0, 1], angle: degrees * .pi / 180, translation: .zero)
            #expect(rolled.uprightQuarterTurns == turns, "\(degrees)")
        }
    }

    @Test func missingFramesAreAnError() throws {
        let (scan, loader) = try TestRoom(count: 2).scan(poses: TestRoom(count: 2).poses)
        defer { try? FileManager.default.removeItem(at: scan) }
        try Data(#"{"frames": []}"#.utf8).write(to: scan.appendingPathComponent("transforms.json"))
        #expect(throws: (any Error).self) { try ScanReconstructor(scan: scan, loadImage: loader).run() }
    }

    #if canImport(Metal)
    /// The whole way on a small drifted scan: aligned, sharp from an unseen camera.
    @Test func reconstructsADriftedRoom() throws {
        let room = TestRoom(count: 14, turns: 0.5)
        let (scan, loader) = try room.scan(poses: room.drifted(centimeters: 5))
        defer { try? FileManager.default.removeItem(at: scan) }
        var p = ScanReconstructor.Parameters()
        p.workingWidth = 480 // the test loader halves it
        p.seconds = 1e9
        p.maxSteps = 400
        p.maxSplats = 60_000
        p.previewEvery = 1e-6 // after every step
        var phases: Set<String> = [], previews = 0
        let r = ScanReconstructor(scan: scan, parameters: p, loadImage: loader)
        let summary = try r.run {
            phases.insert($0.phase.rawValue)
            if let picture = $0.preview, picture.width > 0 { previews += 1 }
            return true
        }
        #expect(phases == ["aligning", "placing", "training"] && summary.steps == 400 && !summary.cancelled && summary.note == nil)
        #expect(previews == 400)
        #expect((summary.pixelsAfter ?? 9) < 0.5)
        #expect((summary.psnr ?? 0) > 24, "\(summary)")
        let cloud = try GaussianPLY.read(contentsOf: try #require(ScanReconstructor.result(in: scan)))
        #expect(cloud.count == summary.splatsAfter)
    }

    @Test func cancelKeepsTheResultSoFar() throws {
        let room = TestRoom(count: 6, turns: 0.25)
        let (scan, loader) = try room.scan(poses: room.poses)
        defer { try? FileManager.default.removeItem(at: scan) }
        var p = ScanReconstructor.Parameters()
        p.workingWidth = 320
        p.align = false
        let r = ScanReconstructor(scan: scan, parameters: p, loadImage: loader)
        let summary = try r.run { $0.phase != .training }
        #expect(summary.cancelled && summary.steps > 0 && ScanReconstructor.result(in: scan) != nil)
    }
    #endif
}
