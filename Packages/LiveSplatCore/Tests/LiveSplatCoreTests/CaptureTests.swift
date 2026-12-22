import Foundation
import Testing
@testable import LiveSplatCore

func approx(_ a: Float, _ b: Float, _ tolerance: Float = 1e-4) -> Bool { abs(a - b) <= tolerance }

@Suite struct PoseTests {
    @Test func rotationAngleAndDistance() {
        let a = Pose.identity
        let b = Pose(axis: [0, 1, 0], angle: .pi / 6, translation: [0.03, 0, 0.04])
        #expect(approx(a.rotationAngle(to: b), .pi / 6))
        #expect(approx(b.rotationAngle(to: a), .pi / 6))
        #expect(approx(a.distance(to: b), 0.05))
        #expect(approx(a.rotationAngle(to: a), 0, 1e-3))
    }

    @Test func rowsAreRowMajor() {
        let p = Pose(axis: [0, 0, 1], angle: 0, translation: [1, 2, 3])
        #expect(p.rows[0] == [1, 0, 0, 1])
        #expect(p.rows[2] == [0, 0, 1, 3])
        #expect(p.rows[3] == [0, 0, 0, 1])
    }

    @Test func rotationAboutYTurnsForwardToLeft() {
        // +90° about +Y (right-handed) turns -Z (forward) into -X.
        let p = Pose(axis: [0, 1, 0], angle: .pi / 2)
        let v = p.transform([0, 0, -1])
        #expect(approx(v.x, -1) && approx(v.y, 0) && approx(v.z, 0))
    }

    @Test func projectUnprojectRoundTrip() throws {
        let k = CameraIntrinsics(fx: 1400, fy: 1400, cx: 960, cy: 720, width: 1920, height: 1440)
        let p = k.unproject(u: 100.5, v: 1300.25, depth: 2.5)
        #expect(approx(p.z, -2.5))
        #expect(p.y < 0) // lower image half lies below the optical axis
        let uv = try #require(k.project(p))
        #expect(approx(uv.x, 100.5, 1e-2) && approx(uv.y, 1300.25, 1e-2))
        #expect(k.project([0, 0, 1]) == nil)
    }

    @Test func scalingToDepthResolution() {
        let k = CameraIntrinsics(fx: 1400, fy: 1400, cx: 960, cy: 720, width: 1920, height: 1440)
        let d = k.scaled(toWidth: 256, height: 192)
        #expect(approx(d.fx, 1400 * 256 / 1920))
        #expect(approx(d.cx, 128) && approx(d.cy, 96))
    }
}

@Suite struct KeyframeSelectorTests {
    let fx: Float = 1400
    let exposure = 1.0 / 120

    /// Camera sliding sideways along +X at `speed` m/s, 60 Hz.
    func slide(_ count: Int, speed: Float, start: Int = 0, sharpness: ((Int) -> Float)? = nil, tracking: (Int) -> Bool = { _ in true }) -> [FrameSample] {
        (start..<(start + count)).map { i in
            FrameSample(
                timestamp: Double(i) / 60,
                pose: Pose(axis: [0, 1, 0], angle: 0, translation: [Float(i) / 60 * speed, 0, 0]),
                focalLengthPixels: fx,
                exposureDuration: exposure,
                sceneDepth: 2,
                sharpness: sharpness?(i),
                trackingNormal: tracking(i)
            )
        }
    }

    @Test func firstKeyframeAfterFirstWindow() {
        var selector = KeyframeSelector<Int>()
        var emitted: [SelectedKeyframe<Int>] = []
        for (i, s) in slide(8, speed: 0.1).enumerated() {
            if let k = selector.process(s, payload: i) { emitted.append(k) }
        }
        #expect(emitted.count == 1)
        #expect(emitted[0].index == 0)
    }

    @Test func spacingFollowsMovement() {
        var selector = KeyframeSelector<Int>()
        var poses: [Pose] = []
        // 0.3 m/s for 4 s = 1.2 m.
        for (i, s) in slide(240, speed: 0.3).enumerated() {
            if let k = selector.process(s, payload: i) { poses.append(k.sample.pose) }
        }
        #expect(poses.count >= 12 && poses.count <= 24, "\(poses.count)")
        for (a, b) in zip(poses, poses.dropFirst()) {
            #expect(a.distance(to: b) >= 0.05 - 1e-4)
        }
    }

    @Test func standingStillGivesOneKeyframe() {
        var selector = KeyframeSelector<Int>()
        var count = 0
        for (i, s) in slide(300, speed: 0).enumerated() where selector.process(s, payload: i) != nil {
            count += 1
        }
        #expect(count == 1)
    }

    @Test func rotationTriggersKeyframes() {
        var selector = KeyframeSelector<Int>()
        var count = 0
        // Turning on the spot at 30°/s for 3 s = 90° -> about one keyframe per 5°.
        for i in 0..<180 {
            let s = FrameSample(timestamp: Double(i) / 60, pose: Pose(axis: [0, 1, 0], angle: Float(i) / 60 * .pi / 6), focalLengthPixels: fx, exposureDuration: 1.0 / 1000)
            if selector.process(s, payload: i) != nil { count += 1 }
        }
        #expect(count >= 10 && count <= 19, "\(count)")
    }

    @Test func sharpestFrameOfWindowWins() {
        var selector = KeyframeSelector<Int>()
        let scores: [Float] = [10, 50, 20, 90, 30, 40, 15, 5]
        var emitted: SelectedKeyframe<Int>?
        for (i, s) in slide(8, speed: 0.1, sharpness: { scores[$0] }).enumerated() {
            if let k = selector.process(s, payload: i) { emitted = k }
        }
        #expect(emitted?.payload == 3)
    }

    @Test func blurEstimateMatchesMotion() {
        let samples = slide(2, speed: 1)
        // 1 m/s, 1/120 s exposure, 1400 px focal length, 2 m depth -> 5.83 px.
        let blur = KeyframeSelector<Int>.estimateBlur(from: samples[0], to: samples[1])
        #expect(approx(blur, 1 * Float(exposure) * fx / 2, 1e-2))
    }

    @Test func panningTowardsTheSceneCancelsSidewaysMotion() {
        // Orbit around a point 2 m ahead: the image center stays put, so the
        // blur is far below adding angular and linear speed.
        let center: SIMD3<Float> = [0, 0, -2]
        let samples = (0..<2).map { i -> FrameSample in
            let angle = Float(i) / 60 * 0.5 // 0.5 rad/s = 1 m/s at 2 m
            let eye = center + SIMD3(2 * sin(angle), 0, 2 * cos(angle))
            return FrameSample(timestamp: Double(i) / 60, pose: .lookAt(eye: eye, target: center),
                               focalLengthPixels: fx, exposureDuration: exposure, sceneDepth: 2)
        }
        let blur = BlurEstimator.blur(from: samples[0], to: samples[1])
        let added = Float(0.5 * exposure) * fx * 2 // rotation term plus translation term
        #expect(blur < 0.5 * added)
        #expect(blur > 0) // off-center points still move
    }

    @Test func jitterIsAveragedOverThreeFrames() {
        // Still camera with 0.1° pose noise per frame alternating: consecutive
        // frames see 12°/s, the three-frame span far less.
        var estimator = BlurEstimator()
        var last: Float = 0
        for i in 0..<12 {
            let angle: Float = (i % 2 == 0 ? 1 : -1) * 0.05 * .pi / 180
            let s = FrameSample(timestamp: Double(i) / 60, pose: Pose(axis: [0, 1, 0], angle: angle),
                                focalLengthPixels: fx, exposureDuration: exposure, sceneDepth: 2)
            if let b = estimator.blur(for: s) { last = b }
        }
        let consecutive = Float(0.1 * .pi / 180 * 60 * exposure) * fx
        #expect(last < 0.5 * consecutive)
    }

    @Test func blurLimitFollowsTheTrainingWidth() {
        #expect(KeyframePolicy.forCapture(width: 1920, mode: .room).maxBlurPixels == 4)
        #expect(KeyframePolicy.forCapture(width: 3840, mode: .component).maxBlurPixels == 4)
        #expect(KeyframePolicy.forCapture(width: 1920, mode: .component).maxBlurPixels == 2)
    }

    @Test func fastMotionIsRejected() {
        var selector = KeyframeSelector<Int>()
        // 1 m/s -> ~5.8 px blur, above the 2 px limit: no keyframes.
        for (i, s) in slide(64, speed: 1).enumerated() {
            #expect(selector.process(s, payload: i) == nil)
        }
        #expect(selector.keyframeCount == 0)
        #expect(selector.blurryWindows > 0)
    }

    @Test func lostTrackingDropsWindow() {
        var selector = KeyframeSelector<Int>()
        var emitted: [Int] = []
        for (i, s) in slide(16, speed: 0.1, tracking: { $0 != 5 }).enumerated() {
            if let k = selector.process(s, payload: i) { emitted.append(k.payload) }
        }
        // Window restarts at frame 6 and closes at 13: frames 0...5 never count.
        #expect(emitted.count == 1)
        #expect(emitted[0] >= 6)
    }

    @Test func flushReturnsOpenWindow() {
        var selector = KeyframeSelector<Int>()
        for (i, s) in slide(3, speed: 0.1).enumerated() {
            #expect(selector.process(s, payload: i) == nil)
        }
        #expect(selector.isCollecting)
        #expect(selector.flush() != nil)
        #expect(!selector.isCollecting)
    }
}

@Suite struct SharpnessTests {
    func checkerboard(_ w: Int, _ h: Int, cell: Int) -> [UInt8] {
        (0..<(w * h)).map { i in ((i % w) / cell + (i / w) / cell) % 2 == 0 ? 40 : 210 }
    }

    func boxBlur(_ img: [UInt8], _ w: Int, _ h: Int, radius: Int) -> [UInt8] {
        var out = img
        for y in 0..<h {
            for x in 0..<w {
                var sum = 0, n = 0
                for dy in -radius...radius {
                    for dx in -radius...radius {
                        let sx = x + dx, sy = y + dy
                        guard sx >= 0, sx < w, sy >= 0, sy < h else { continue }
                        sum += Int(img[sy * w + sx]); n += 1
                    }
                }
                out[y * w + x] = UInt8(sum / n)
            }
        }
        return out
    }

    @Test func blurLowersScore() {
        let w = 160, h = 120
        let sharp = checkerboard(w, h, cell: 5)
        let soft = boxBlur(sharp, w, h, radius: 2)
        let s1 = Sharpness.laplacianVariance(luma: sharp, width: w, height: h, step: 3)
        let s2 = Sharpness.laplacianVariance(luma: soft, width: w, height: h, step: 3)
        #expect(s1 > s2 * 2, "\(s1) vs \(s2)")
    }

    @Test func flatImageScoresZero() {
        let flat = [UInt8](repeating: 128, count: 64 * 48)
        #expect(Sharpness.laplacianVariance(luma: flat, width: 64, height: 48) == 0)
    }

    @Test func respectsRowPadding() {
        let w = 40, h = 30, stride = 48
        let img = checkerboard(w, h, cell: 3)
        var padded = [UInt8](repeating: 255, count: stride * h)
        for y in 0..<h { padded.replaceSubrange((y * stride)..<(y * stride + w), with: img[(y * w)..<((y + 1) * w)]) }
        let a = Sharpness.laplacianVariance(luma: img, width: w, height: h, step: 2)
        let b = padded.withUnsafeBufferPointer { Sharpness.laplacianVariance(luma: $0, width: w, height: h, bytesPerRow: stride, step: 2) }
        #expect(a == b)
    }

    @Test func ycbcrPrimaries() {
        #expect(YCbCr.toRGB(y: 128, cb: 128, cr: 128) == SIMD3(128, 128, 128))
        #expect(YCbCr.toRGB(y: 255, cb: 128, cr: 128) == SIMD3(255, 255, 255))
        // Pure red in full-range BT.601: Y 76, Cb 85, Cr 255.
        let red = YCbCr.toRGB(y: 76, cb: 85, cr: 255)
        #expect(red.x >= 252 && red.y <= 3 && red.z <= 3, "\(red)")
    }
}

@Suite struct ExportTests {
    func tempDir() throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("capture-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    @Test func depthToMillimeters() {
        let d = DepthMap(width: 4, height: 1, meters: [1.2345, 0, .nan, 70])
        #expect(d.millimeters() == [1235, 0, 0, 0])
    }

    @Test func sparseMedianIgnoresInvalid() {
        let d = DepthMap(width: 4, height: 1, meters: [1, 0, 3, 2])
        #expect(d.sparseMedian(step: 1) == 2)
    }

    @Test func pngStructure() {
        let png = PNGEncoder.gray16(width: 3, height: 2, pixels: [0, 1, 256, 1000, 65535, 7])
        #expect(Array(png.prefix(8)) == [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A])
        #expect(Array(png[12..<16]) == Array("IHDR".utf8))
        #expect(png[24] == 16) // bit depth
        #expect(Array(png.suffix(8).prefix(4)) == Array("IEND".utf8))
    }

    @Test func crcAndAdlerKnownValues() {
        #expect(CRC32.checksum(Data("IEND".utf8)) == 0xAE42_6082)
        #expect(PNGEncoder.adler32(Array("Wikipedia".utf8)) == 0x11E6_0398)
    }

    @Test func largePNGUsesSeveralBlocks() {
        let pixels = [UInt8](repeating: 9, count: 400 * 400)
        let png = PNGEncoder.gray8(width: 400, height: 400, pixels: pixels)
        #expect(png.count > 160_400)
    }

    @Test func plyLayout() {
        let points = [ColoredPoint(position: [1, 2, 3], color: [10, 20, 30])]
        let data = PLYWriter.pointCloud(points)
        let header = String(decoding: data.prefix(while: { $0 != 0 }), as: UTF8.self)
        #expect(header.contains("element vertex 1"))
        let body = data.suffix(15)
        #expect(Array(body.prefix(4)) == [0, 0, 0x80, 0x3F]) // 1.0f little endian
        #expect(Array(body.suffix(3)) == [10, 20, 30])
    }

    @Test func startPointsLandOnPlane() {
        // Camera 1 m above the origin, looking straight down at the floor (y = 0).
        let pose = Pose(axis: [1, 0, 0], angle: -.pi / 2, translation: [0, 1, 0])
        let depth = DepthMap(width: 8, height: 6, meters: .init(repeating: 1, count: 48))
        var conf = ConfidenceMap(width: 8, height: 6, values: .init(repeating: 2, count: 48))
        conf.values[0] = 0
        let k = CameraIntrinsics(fx: 64, fy: 64, cx: 32, cy: 24, width: 64, height: 48)
        var cloud = StartPointCloud(voxelSize: 0.001)
        let added = cloud.add(depth: depth, confidence: conf, intrinsics: k, cameraToWorld: pose, stride: 1) { _, _ in [1, 2, 3] }
        #expect(added == 47)
        #expect(cloud.points.allSatisfy { approx($0.position.y, 0, 1e-5) })
        // Same keyframe again: every voxel is taken, nothing is added.
        #expect(cloud.add(depth: depth, confidence: conf, intrinsics: k, cameraToWorld: pose, stride: 1) { _, _ in [1, 2, 3] } == 0)
    }

    /// A full cloud gets coarser instead of missing what is scanned last.
    @Test func fullCloudKeepsEveryArea() {
        let k = CameraIntrinsics(fx: 64, fy: 64, cx: 32, cy: 24, width: 64, height: 48)
        let depth = DepthMap(width: 64, height: 48, meters: .init(repeating: 1, count: 64 * 48))
        var cloud = StartPointCloud(voxelSize: 0.001, maxPoints: 5000)
        for i in 0..<10 { cloud.add(depth: depth, confidence: nil, intrinsics: k, cameraToWorld: Pose(axis: [0, 1, 0], angle: 0, translation: [Float(i) * 2, 0, 0]), stride: 1) { _, _ in [1, 2, 3] } }
        #expect(cloud.points.count <= 5000 && cloud.points.count > 1000)
        let perArea = (0..<10).map { i in cloud.points.count { abs($0.position.x - Float(i) * 2) < 1 } }
        #expect(perArea.min()! * 2 > perArea.max()!, "\(perArea)")
    }

    @Test func colorLookupUsesImageCoordinates() {
        var seen: [SIMD2<Float>] = []
        var cloud = StartPointCloud()
        let depth = DepthMap(width: 2, height: 1, meters: [1, 1])
        let k = CameraIntrinsics(fx: 10, fy: 10, cx: 10, cy: 5, width: 20, height: 10)
        cloud.add(depth: depth, confidence: nil, intrinsics: k, cameraToWorld: .identity, stride: 1) { u, v in
            seen.append([u, v]); return [0, 0, 0]
        }
        #expect(seen == [[5, 5], [15, 5]])
    }

    @Test func writesNerfstudioDataset() throws {
        let dir = try tempDir()
        defer { try? FileManager.default.removeItem(at: dir) }
        let meta = CaptureMetadata(appVersion: "0.1.0", device: "test", mode: .room, quality: .standard1440p, startedAt: Date(timeIntervalSince1970: 0), policy: KeyframePolicy())
        let writer = try NerfstudioDatasetWriter(directory: dir, metadata: meta)
        let k = CameraIntrinsics(fx: 1400, fy: 1401, cx: 960, cy: 720, width: 1920, height: 1440)
        for i in [1, 0] {
            try writer.add(KeyframeRecord(
                index: i, timestamp: Double(i), cameraToWorld: Pose(axis: [0, 1, 0], angle: 0, translation: [Float(i), 0, 0]),
                intrinsics: k, image: Data([0xFF, 0xD8]),
                depth: DepthMap(width: 2, height: 2, meters: [1, 2, 3, 4]),
                confidence: ConfidenceMap(width: 2, height: 2, values: [0, 1, 2, 2]),
                blurPixels: 0.5, sharpness: 12
            ))
        }
        let url = try writer.finish(startPoints: [ColoredPoint(position: [0, 0, 0], color: [1, 2, 3])])
        let json = try #require(try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any])
        #expect(json["camera_model"] as? String == "PINHOLE")
        #expect(json["depth_unit_scale_factor"] as? Double == 0.001)
        #expect(json["ply_file_path"] as? String == "sparse_pc.ply")
        let frames = try #require(json["frames"] as? [[String: Any]])
        #expect(frames.map { $0["file_path"] as? String } == ["images/frame_00000.jpg", "images/frame_00001.jpg"])
        let matrix = try #require(frames[1]["transform_matrix"] as? [[Double]])
        #expect(matrix[0][3] == 1)
        let livesplat = try #require(json["livesplat"] as? [String: Any])
        #expect(livesplat["mode"] as? String == "room")
        for path in ["images/frame_00001.jpg", "depth/frame_00001.png", "confidence/frame_00001.png", "sparse_pc.ply"] {
            #expect(FileManager.default.fileExists(atPath: dir.appendingPathComponent(path).path), "\(path)")
        }
    }

    @Test func emptyScanCannotFinish() throws {
        let dir = try tempDir()
        defer { try? FileManager.default.removeItem(at: dir) }
        let meta = CaptureMetadata(appVersion: "0", device: "t", mode: .room, quality: .standard1440p, startedAt: Date(), policy: KeyframePolicy())
        let writer = try NerfstudioDatasetWriter(directory: dir, metadata: meta)
        #expect(throws: NerfstudioDatasetWriter.WriterError.self) { try writer.finish(startPoints: []) }
    }
}

@Suite struct ScanStorageTests {
    @Test func listReadsModeAndPreview() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("scans-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let storage = ScanStorage(root: root)
        let date = Date(timeIntervalSince1970: 1_800_000_000)
        let first = try storage.newScanDirectory(mode: .room, date: date)
        let second = try storage.newScanDirectory(mode: .room, date: date)
        let images = second.appendingPathComponent("images")
        try FileManager.default.createDirectory(at: images, withIntermediateDirectories: true)
        for i in 0..<3 {
            try Data([0]).write(to: images.appendingPathComponent(NerfstudioDatasetWriter.frameName(i) + ".jpg"))
        }

        let scans = storage.list()
        #expect(scans.count == 2)
        #expect(scans.allSatisfy { $0.mode == .room })
        let withImages = try #require(scans.first { $0.url.lastPathComponent == second.lastPathComponent })
        #expect(withImages.previewImage?.lastPathComponent == NerfstudioDatasetWriter.frameName(1) + ".jpg")
        let empty = try #require(scans.first { $0.url.lastPathComponent == first.lastPathComponent })
        #expect(empty.previewImage == nil)
        #expect(ScanSummary(url: root, name: "x", keyframes: nil).mode == nil)
    }
}

@Suite struct ExposureLimitTests {
    let limit = ExposureLimit()

    @Test func shortExposureStaysUnchanged() {
        #expect(limit.adjusted(duration: 1.0 / 250, iso: 200, minISO: 32, maxISO: 3000, minDuration: 1e-5) == nil)
    }

    @Test func longExposureIsTradedForISOAtSameBrightness() throws {
        let r = try #require(limit.adjusted(duration: 1.0 / 30, iso: 400, minISO: 32, maxISO: 3000, minDuration: 1e-5))
        #expect(abs(r.duration - 1.0 / 120) < 1e-9)
        #expect(abs(r.iso - 1600) < 0.01)
        #expect(abs(r.duration * Double(r.iso) - (1.0 / 30) * 400) < 1e-6)
    }

    @Test func isoCeilingKeepsBrightnessAndShortensAsFarAsPossible() throws {
        let r = try #require(limit.adjusted(duration: 1.0 / 30, iso: 1500, minISO: 32, maxISO: 3000, minDuration: 1e-5))
        #expect(r.iso == 3000)
        #expect(abs(r.duration - 1.0 / 60) < 1e-9)
    }

    @Test func alreadyAtCeilingStaysUnchanged() {
        #expect(limit.adjusted(duration: 1.0 / 30, iso: 3000, minISO: 32, maxISO: 3000, minDuration: 1e-5) == nil)
    }
}
