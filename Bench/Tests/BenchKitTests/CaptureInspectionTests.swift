import Foundation
import Testing
@testable import BenchKit
import LiveSplatCore

@Suite struct CaptureInspectionTests {
    /// Simulated scan: camera walks 1 m along a wall 2 m away at 0.25 m/s.
    func writeSimulatedScan(to dir: URL) throws -> Int {
        let meta = CaptureMetadata(appVersion: "test", device: "sim", mode: .room, quality: .standard1440p, startedAt: Date(timeIntervalSince1970: 0), exposureDurationSeconds: 1.0 / 120, policy: KeyframePolicy())
        let writer = try NerfstudioDatasetWriter(directory: dir, metadata: meta)
        let k = CameraIntrinsics(fx: 80, fy: 80, cx: 48, cy: 32, width: 96, height: 64)
        var selector = KeyframeSelector<Int>()
        var cloud = StartPointCloud(voxelSize: 0.02)
        let depth = DepthMap(width: 24, height: 16, meters: .init(repeating: 2, count: 24 * 16))
        let confidence = ConfidenceMap(width: 24, height: 16, values: .init(repeating: 2, count: 24 * 16))
        for i in 0..<240 {
            let pose = Pose(axis: [0, 1, 0], angle: 0, translation: [Float(i) / 60 * 0.25, 1.5, 0])
            let sample = FrameSample(timestamp: Double(i) / 60, pose: pose, focalLengthPixels: k.fx, exposureDuration: 1.0 / 120, sceneDepth: 2)
            guard let keyframe = selector.process(sample, payload: i) else { continue }
            let image = RGBImage(width: k.width, height: k.height) { x, y, c in Float((x + y + c * 20 + i) % 64) / 64 }
            try writer.add(KeyframeRecord(index: keyframe.index, timestamp: sample.timestamp, cameraToWorld: keyframe.sample.pose, intrinsics: k, image: image.encodePPM(), imageExtension: "ppm", depth: depth, confidence: confidence, blurPixels: keyframe.blurPixels))
            cloud.add(depth: depth, confidence: confidence, intrinsics: k, cameraToWorld: keyframe.sample.pose) { _, _ in [200, 100, 50] }
        }
        try writer.finish(startPoints: cloud.points)
        return writer.frameCount
    }

    @Test func simulatedScanIsComplete() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("scan-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let written = try writeSimulatedScan(to: dir)
        let report = try CaptureInspection.inspect(dir)
        #expect(report.frames == written)
        #expect(written >= 15 && written <= 20, "\(written)") // 1 m / 5 cm
        #expect(report.problems.isEmpty, "\(report.problems)")
        #expect(report.medianStepMeters.map { $0 >= 0.05 && $0 < 0.08 } == true)
        #expect(report.exposureLocked)
        #expect((report.startPoints ?? 0) > 0)
        #expect(report.text().contains("in Ordnung"))

        // The benchmark reads the same dataset (held-out split).
        let dataset = try BenchDataset.load(root: dir)
        #expect(dataset.testFrames.count == (written + 7) / 8)

        // Overlay of the first keyframe.
        let image = try RGBImage.load(contentsOf: dir.appendingPathComponent("images/frame_00000.ppm"))
        let depth = try StoredPNGReader.gray16(Data(contentsOf: dir.appendingPathComponent("depth/frame_00000.png")))
        #expect(depth.values.allSatisfy { $0 == 2000 })
        let overlay = DepthOverlay.render(image: image, depthMillimeters: depth)
        #expect(overlay.count == 96 * 64 * 3)
    }

    @Test func missingFilesAreReported() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("scan-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        _ = try writeSimulatedScan(to: dir)
        try FileManager.default.removeItem(at: dir.appendingPathComponent("depth/frame_00003.png"))
        let report = try CaptureInspection.inspect(dir)
        #expect(report.missingFiles == ["depth/frame_00003.png"])
        #expect(!report.problems.isEmpty)
    }

    @Test func storedPNGRoundTrip() throws {
        let values: [UInt16] = (0..<(300 * 250)).map { UInt16(($0 * 31) % 65536) }
        let decoded = try StoredPNGReader.gray16(PNGEncoder.gray16(width: 300, height: 250, pixels: values))
        #expect(decoded.width == 300 && decoded.height == 250)
        #expect(decoded.values == values)
    }

    @Test func storedPNGRoundTrip8Bit() throws {
        let values: [UInt8] = (0..<(70 * 33)).map { UInt8($0 % 3) }
        let decoded = try StoredPNGReader.gray8(PNGEncoder.gray8(width: 70, height: 33, pixels: values))
        #expect(decoded.width == 70 && decoded.height == 33)
        #expect(decoded.values == values)
    }

    @Test func instantSplatsFromSimulatedScan() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("instant-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let written = try writeSimulatedScan(to: dir)
        let frames = try InstantBench.loadScan(dir)
        #expect(frames.count == written)
        #expect(frames[0].depth.meters.allSatisfy { abs($0 - 2) < 1e-3 })
        let (result, cloud) = InstantBench.run(frames: frames, source: "sim", holdoutEvery: 4, workingWidth: 96)
        #expect(cloud.count > 0)
        // All splats lie on the wall 2 m in front of the path.
        #expect((0..<cloud.count).allSatisfy { abs(cloud.position($0).z + 2) < 0.01 })
        #expect(result.heldOut == written / 4)
        #expect((result.coverage ?? 0) > 0.9)
    }

    @Test func colormapStaysInRange() {
        for i in 0...100 {
            let c = DepthOverlay.colormap(Float(i) / 100)
            #expect(c.min() >= 0 && c.max() <= 1)
        }
    }
}
