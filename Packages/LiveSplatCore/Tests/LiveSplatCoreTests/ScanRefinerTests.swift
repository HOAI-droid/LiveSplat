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

    // MARK: Working width (E60)

    @Test func plannedWidthFollowsTargetAndBudget() {
        let gb: UInt64 = 1 << 30
        // Room scan 1920 x 1440 at 960 px, 300 keyframes in fp16: 1.2 GB fits 1.5 GB.
        #expect(ScanRefiner.plannedWidth(fullWidth: 1920, fullHeight: 1440, target: 960, keyframes: 300,
                                         budgetBytes: gb * 3 / 2, bytesPerPixel: 6) == 960)
        // Component in 4K at 1920 px: 150 keyframes need 1.9 GB, the budget forces 1280 px.
        #expect(ScanRefiner.plannedWidth(fullWidth: 3840, fullHeight: 2160, target: 1920, keyframes: 150,
                                         budgetBytes: gb * 3 / 2, bytesPerPixel: 6) == 1280)
        // Never wider than the stored image.
        #expect(ScanRefiner.plannedWidth(fullWidth: 1920, fullHeight: 1440, target: 3840, keyframes: 10,
                                         budgetBytes: gb, bytesPerPixel: 6) == 1920)
        #expect(ScanRefiner.workingWidth(for: .room) == 960)
        #expect(ScanRefiner.workingWidth(for: .component) == 1920)
        let refiner = ScanRefiner(scan: URL(fileURLWithPath: "/nonexistent"))
        #expect(refiner.training(width: 480).patchSize == 64)
        #expect(refiner.training(width: 960).patchSize == 128)
        #expect(refiner.training(width: 1920).patchSize == 256)
    }

    /// Scan of a textured wall (z = 0) with LiDAR depth PNGs; the loader
    /// renders the wall at any requested width.
    private func wallScan() throws -> (URL, ScanRefiner.ImageLoader) {
        let full = CameraIntrinsics(fx: 1440, fy: 1440, cx: 960, cy: 720, width: 1920, height: 1440)
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("refiner-wall-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory.appendingPathComponent("depth"), withIntermediateDirectories: true)
        var poses: [String: Pose] = [:]
        var frames: [[String: Any]] = []
        for v in 0..<4 {
            let pose = Pose.lookAt(eye: [Float(v) * 0.15 - 0.2, 0, 1.5], target: [0, 0, 0])
            let path = "images/frame_\(v).jpg", depthPath = "depth/frame_\(v).png"
            poses[path] = pose
            let kd = full.scaled(toWidth: 64, height: 48)
            var mm = [UInt16](repeating: 0, count: 64 * 48)
            for y in 0..<48 {
                for x in 0..<64 {
                    let dir = pose.rotate(kd.unproject(u: Float(x) + 0.5, v: Float(y) + 0.5, depth: 1))
                    let t = -pose.translation.z / dir.z // view depth, the ray has depth 1
                    mm[y * 64 + x] = UInt16((t * 1000).rounded())
                }
            }
            try PNGEncoder.gray16(width: 64, height: 48, pixels: mm).write(to: directory.appendingPathComponent(depthPath))
            let columns = [pose.c0, pose.c1, pose.c2, pose.c3]
            frames.append(["file_path": path, "depth_file_path": depthPath,
                           "transform_matrix": (0..<4).map { r in columns.map { Double($0[r]) } }])
        }
        let transforms: [String: Any] = ["fl_x": 1440.0, "fl_y": 1440.0, "cx": 960.0, "cy": 720.0, "w": 1920, "h": 1440, "frames": frames]
        try JSONSerialization.data(withJSONObject: transforms).write(to: directory.appendingPathComponent("transforms.json"))
        try GaussianPLY.write(GaussianCloud(count: 10, shDegree: 0)).write(to: directory.appendingPathComponent(NerfstudioDatasetWriter.instantSplatsFile))
        let posesByPath = poses
        let loader: ScanRefiner.ImageLoader = { url, width in
            let pose = posesByPath["images/" + url.lastPathComponent]!
            let w = width, h = width * 3 / 4
            let k = full.scaled(toWidth: w, height: h)
            var image = ColorImage(width: w, height: h)
            for y in 0..<h {
                for x in 0..<w {
                    let dir = pose.rotate(k.unproject(u: Float(x) + 0.5, v: Float(y) + 0.5, depth: 1))
                    let p = pose.translation + dir * (-pose.translation.z / dir.z)
                    let checker = (Int((p.x * 20).rounded(.down)) + Int((p.y * 20).rounded(.down))) & 1
                    image[x, y] = checker == 0 ? SIMD3(0.8, 0.7, 0.6) : SIMD3(0.2, 0.3, 0.4)
                }
            }
            return image
        }
        return (directory, loader)
    }

    @Test func rebuildsFinerSplatsAtTheWorkingWidth() throws {
        let (scan, loader) = try wallScan()
        defer { try? FileManager.default.removeItem(at: scan) }
        var p = ScanRefiner.Parameters()
        p.workingWidth = 640
        p.maxSteps = 2
        p.useGPU = false
        var phases: Set<String> = []
        let summary = try ScanRefiner(scan: scan, parameters: p, loadImage: loader).run { progress in
            phases.insert(progress.phase.rawValue)
            return true
        }
        #expect(summary.rebuilt == true)
        #expect(summary.splatsBefore > 1000)
        #expect(phases == ["aligning", "rebuilding", "training"])
        // A flat wall gives no usable loops (one plane): poses stay as ARKit's.
        #expect(summary.poseShift == 0)
        // CPU fallback trains at its own width.
        #expect(summary.workingWidth == 480)
        // Rebuilt splats lie on the wall.
        let cloud = try GaussianPLY.read(contentsOf: try #require(ScanRefiner.result(in: scan)))
        var off = 0
        for i in 0..<cloud.count where abs(cloud.position(i).z) > 0.01 { off += 1 }
        #expect(off < cloud.count / 100)
    }

    @Test func noRebuildAtLiveWidthOrWithoutDepth() throws {
        let (scan, loader) = try wallScan()
        defer { try? FileManager.default.removeItem(at: scan) }
        var p = ScanRefiner.Parameters()
        p.workingWidth = 480
        p.maxSteps = 1
        p.useGPU = false
        let summary = try ScanRefiner(scan: scan, parameters: p, loadImage: loader).run()
        #expect(summary.rebuilt == false)
        #expect(summary.splatsBefore == 10)
    }
}
