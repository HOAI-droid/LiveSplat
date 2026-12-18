import Foundation
import Testing
@testable import LiveSplatCore

@Suite struct ScanRefinerTests {
    /// A scan on disk (transforms.json, instant splats) whose images come from
    /// rendering a known cloud; the loader returns them at the working width.
    private func syntheticScan() throws -> (URL, [String: ColorImage], GaussianCloud) {
        var rng = SplitMix(seed: 7)
        var truth = GaussianCloud(count: 80, shDegree: 0)
        for i in 0..<truth.count {
            truth.positions[i * 3] = rng.uniform(-0.8, 0.8)
            truth.positions[i * 3 + 1] = rng.uniform(-0.6, 0.6)
            truth.positions[i * 3 + 2] = rng.uniform(-0.2, 0.2)
            for a in 0..<3 { truth.logScales[i * 3 + a] = log(rng.uniform(0.05, 0.12)) }
            truth.logitOpacities[i] = 3
            for a in 0..<3 { truth.shDC[i * 3 + a] = rng.uniform(-1.5, 1.5) }
        }
        let full = CameraIntrinsics(fx: 160, fy: 160, cx: 96, cy: 64, width: 192, height: 128)
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("refiner-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        var images: [String: ColorImage] = [:]
        var frames: [[String: Any]] = []
        for v in 0..<5 {
            let pose = Pose.lookAt(eye: [Float(v) * 0.2 - 0.4, 0.1, 2.2], target: .zero)
            let k = full.scaled(toWidth: 48, height: 32)
            let render = CPURasterizer.render(truth, camera: RenderCamera(pose: pose, intrinsics: k, near: 0.05))
            let path = "images/frame_\(v).jpg"
            images[path] = ColorImage(width: 48, height: 32, rgb: render.pixels)
            let columns = [pose.c0, pose.c1, pose.c2, pose.c3]
            let rows = (0..<4).map { r in columns.map { Double($0[r]) } }
            frames.append(["file_path": path, "transform_matrix": rows])
        }
        let transforms: [String: Any] = ["fl_x": 160.0, "fl_y": 160.0, "cx": 96.0, "cy": 64.0, "w": 192, "h": 128, "frames": frames]
        try JSONSerialization.data(withJSONObject: transforms).write(to: directory.appendingPathComponent("transforms.json"))
        // Start: right geometry, wrong colors.
        var start = truth
        for k in start.shDC.indices { start.shDC[k] *= 0.3 }
        try GaussianPLY.write(start).write(to: directory.appendingPathComponent(NerfstudioDatasetWriter.instantSplatsFile))
        return (directory, images, truth)
    }

    @Test func readsFramesAndScalesIntrinsics() throws {
        let (scan, images, _) = try syntheticScan()
        defer { try? FileManager.default.removeItem(at: scan) }
        let frames = try ScanDatasetReader.frames(root: scan)
        #expect(frames.count == 5)
        #expect(frames[0].intrinsics.width == 192 && frames[0].intrinsics.fx == 160)
        var p = ScanRefiner.Parameters()
        p.workingWidth = 48
        let refiner = ScanRefiner(scan: scan, parameters: p) { url, _ in images["images/" + url.lastPathComponent]! }
        let views = try refiner.views()
        #expect(views[0].camera.intrinsics.width == 48 && abs(views[0].camera.intrinsics.fx - 40) < 1e-5)
        #expect(abs(views[2].camera.pose.translation.x - 0) < 1e-5)
    }

    @Test func refinesAndWritesResult() throws {
        let (scan, images, _) = try syntheticScan()
        defer { try? FileManager.default.removeItem(at: scan) }
        var p = ScanRefiner.Parameters()
        p.workingWidth = 48
        p.useGPU = false
        p.maxSteps = 150
        p.seconds = 3600 // only the step limit counts (tests run in parallel)
        p.training.patchesPerStep = 0 // whole (small) images
        p.training.threads = 2
        p.training.shDC = 0.02
        let refiner = ScanRefiner(scan: scan, parameters: p) { url, _ in images["images/" + url.lastPathComponent]! }
        let views = try refiner.views()
        func error(_ cloud: GaussianCloud) -> Float {
            views.map { v in
                zip(CPURasterizer.render(cloud, camera: v.camera).pixels, v.image.rgb).map { abs($0 - $1) }.reduce(0, +)
            }.reduce(0, +)
        }
        let before = error(try GaussianPLY.read(contentsOf: scan.appendingPathComponent(NerfstudioDatasetWriter.instantSplatsFile)))
        var reports = 0
        let summary = try refiner.run { _ in reports += 1; return true }
        #expect(summary.steps == 150 && summary.backend == .cpu && !summary.cancelled)
        #expect(reports > 0)
        let result = try #require(ScanRefiner.result(in: scan))
        let after = error(try GaussianPLY.read(contentsOf: result))
        #expect(after < 0.5 * before, "error \(before) -> \(after)")
        #expect(FileManager.default.fileExists(atPath: scan.appendingPathComponent(ScanRefiner.summaryFile).path))
    }

    @Test func cancelKeepsResultSoFar() throws {
        let (scan, images, _) = try syntheticScan()
        defer { try? FileManager.default.removeItem(at: scan) }
        var p = ScanRefiner.Parameters()
        p.workingWidth = 48
        p.useGPU = false
        p.training.patchesPerStep = 0
        let refiner = ScanRefiner(scan: scan, parameters: p) { url, _ in images["images/" + url.lastPathComponent]! }
        let summary = try refiner.run { _ in false }
        #expect(summary.cancelled && summary.steps > 0)
        #expect(ScanRefiner.result(in: scan) != nil)
    }

    @Test func missingInstantSplatsIsAnError() throws {
        let (scan, images, _) = try syntheticScan()
        defer { try? FileManager.default.removeItem(at: scan) }
        try FileManager.default.removeItem(at: scan.appendingPathComponent(NerfstudioDatasetWriter.instantSplatsFile))
        let refiner = ScanRefiner(scan: scan) { url, _ in images["images/" + url.lastPathComponent]! }
        #expect(throws: ScanRefiner.RefineError.self) { try refiner.run() }
    }
}
