import Foundation
import Testing
@testable import LiveSplatCore

/// Analytic test scene: planes seen by a pinhole camera.
struct SyntheticScene {
    struct Plane {
        /// Points p with dot(normal, p) == offset (world space).
        var normal: SIMD3<Float>
        var offset: Float
        var color: (SIMD3<Float>) -> SIMD3<Float>
    }

    var planes: [Plane]

    /// Color image, depth along the viewing axis (both at `intrinsics` size).
    func render(pose: Pose, intrinsics k: CameraIntrinsics) -> (ColorImage, [Float]) {
        var image = ColorImage(width: k.width, height: k.height)
        var depth = [Float](repeating: 0, count: k.width * k.height)
        let origin = pose.translation
        for y in 0..<k.height {
            for x in 0..<k.width {
                let dirCam = k.unproject(u: Float(x) + 0.5, v: Float(y) + 0.5, depth: 1)
                let dir = pose.rotate(dirCam)
                var best: (t: Float, color: SIMD3<Float>)?
                for plane in planes {
                    let denom = dot(plane.normal, dir)
                    guard abs(denom) > 1e-6 else { continue }
                    let t = (plane.offset - dot(plane.normal, origin)) / denom
                    guard t > 0.01, t < (best?.t ?? .infinity) else { continue }
                    best = (t, plane.color(origin + dir * t))
                }
                if let best {
                    image[x, y] = best.color
                    depth[y * k.width + x] = best.t // dirCam has z = -1, so t is the view depth
                }
            }
        }
        return (image, depth)
    }

    /// LiDAR-like low-resolution depth by point sampling.
    func lidar(pose: Pose, intrinsics k: CameraIntrinsics, width: Int, height: Int) -> DepthMap {
        let low = k.scaled(toWidth: width, height: height)
        let (_, d) = render(pose: pose, intrinsics: low)
        return DepthMap(width: width, height: height, meters: d)
    }

    func keyframe(pose: Pose, intrinsics k: CameraIntrinsics, lidarScale: Int = 4) -> InstantKeyframe {
        let (image, depth) = render(pose: pose, intrinsics: k)
        _ = depth
        let low = lidar(pose: pose, intrinsics: k, width: k.width / lidarScale, height: k.height / lidarScale)
        let dense = DepthUpsampler().upsample(depth: low, confidence: nil, guide: image.luma)
        return InstantKeyframe(color: image, depth: dense, intrinsics: k, cameraToWorld: pose)
    }

    static func wall(at z: Float = -2, color: @escaping (SIMD3<Float>) -> SIMD3<Float>) -> SyntheticScene {
        SyntheticScene(planes: [Plane(normal: [0, 0, 1], offset: z, color: color)])
    }

    static func checker(size: Float) -> (SIMD3<Float>) -> SIMD3<Float> {
        { p in
            let i = Int((p.x / size).rounded(.down)) + Int((p.y / size).rounded(.down))
            return i & 1 == 0 ? [0.85, 0.8, 0.7] : [0.2, 0.25, 0.35]
        }
    }
}

let testIntrinsics = CameraIntrinsics(fx: 200, fy: 200, cx: 96, cy: 72, width: 192, height: 144)

func psnr(_ a: [Float], _ b: [Float]) -> Double {
    var mse = 0.0
    for i in a.indices { let d = Double(a[i] - b[i]); mse += d * d }
    mse /= Double(a.count)
    return 10 * log10(1 / max(mse, 1e-12))
}

/// Alpha from two renders with black and white background.
func coverage(_ cloud: GaussianCloud, camera: RenderCamera) -> (color: [Float], alpha: [Float]) {
    let black = CPURasterizer.render(cloud, camera: camera, background: .zero)
    let white = CPURasterizer.render(cloud, camera: camera, background: .one)
    let n = black.width * black.height
    var alpha = [Float](repeating: 0, count: n)
    for i in 0..<n {
        let difference: Float = white.pixels[i * 3 + 1] - black.pixels[i * 3 + 1]
        alpha[i] = 1 - difference
    }
    return (black.pixels, alpha)
}

@Suite struct DepthUpsamplerTests {
    @Test func constantDepthStaysConstant() {
        let low = DepthMap(width: 16, height: 12, meters: .init(repeating: 1.7, count: 16 * 12))
        let guide = GrayImage(width: 64, height: 48, values: (0..<(64 * 48)).map { Float($0 % 7) / 7 })
        let dense = DepthUpsampler().upsample(depth: low, confidence: nil, guide: guide)
        #expect(dense.meters.allSatisfy { abs($0 - 1.7) < 1e-5 })
    }

    @Test func depthEdgesStaySharp() {
        // Left: dark at 1 m, right: bright at 3 m; edge at x = 32 in the guide.
        let low = DepthMap(width: 16, height: 12, meters: (0..<(16 * 12)).map { $0 % 16 < 8 ? 1 : 3 })
        let guide = GrayImage(width: 64, height: 48, values: (0..<(64 * 48)).map { $0 % 64 < 32 ? 0.1 : 0.9 })
        let dense = DepthUpsampler().upsample(depth: low, confidence: nil, guide: guide)
        for y in 0..<48 {
            for x in 0..<64 {
                let d = dense[x, y]
                // No flying pixels between the two surfaces, and the guide decides the side.
                #expect(abs(d - (x < 32 ? 1 : 3)) < 1e-4, "x \(x) y \(y) depth \(d)")
            }
        }
    }

    @Test func confidenceAndRangeLimits() {
        let low = DepthMap(width: 8, height: 6, meters: .init(repeating: 6, count: 48))
        let guide = GrayImage(width: 32, height: 24, values: .init(repeating: 0.5, count: 32 * 24))
        let lowConfidence = ConfidenceMap(width: 8, height: 6, values: .init(repeating: 0, count: 48))
        #expect(DepthUpsampler().upsample(depth: low, confidence: lowConfidence, guide: guide).validFraction == 0)
        var limited = DepthUpsampler()
        limited.parameters.maxDepth = 5
        #expect(limited.upsample(depth: low, confidence: nil, guide: guide).validFraction == 0)
        #expect(DepthUpsampler().upsample(depth: low, confidence: nil, guide: guide).validFraction == 1)
    }

    #if canImport(Metal)
    /// Smooth depth and guide: no near ties between samples, so GPU and CPU
    /// must agree closely everywhere.
    @Test func metalMatchesCPUOnSmoothInput() throws {
        guard let gpu = try? MetalDepthUpsampler() else { return } // no GPU on this machine
        let low = DepthMap(width: 64, height: 48, meters: (0..<(64 * 48)).map { 1 + Float($0 % 64) / 40 + Float($0 / 64) / 60 })
        let guide = GrayImage(width: 256, height: 192, values: (0..<(256 * 192)).map { Float($0 % 256) / 255 * 0.5 + Float($0 / 256) / 400 })
        let cpu = DepthUpsampler().upsample(depth: low, confidence: nil, guide: guide)
        let metal = try gpu.upsample(depth: low, confidence: nil, guide: guide)
        let report = Self.differences(cpu, metal)
        #expect(report.count == 0, "\(report.text)")
    }

    /// Noisy guide, holes and confidence levels. White noise as guide is ill
    /// conditioned: most pixels have several nearly equally strong samples, so
    /// changing sigma_range by one part in a million already changes about a
    /// quarter of the pixels on the CPU (measured: 13420 of 49152). The GPU,
    /// whose exp() differs in the last bits, may differ as much, not more;
    /// holes must match exactly.
    @Test func metalMatchesCPU() throws {
        guard let gpu = try? MetalDepthUpsampler() else { return } // no GPU on this machine
        var meters = [Float](repeating: 0, count: 64 * 48)
        for i in meters.indices { meters[i] = i % 17 == 0 ? 0 : 0.5 + Float(i % 64) / 20 + Float(i / 64 % 5) }
        let low = DepthMap(width: 64, height: 48, meters: meters)
        let confidence = ConfidenceMap(width: 64, height: 48, values: (0..<(64 * 48)).map { UInt8($0 % 3) })
        let guide = GrayImage(width: 256, height: 192, values: (0..<(256 * 192)).map { Float(($0 * 7919) % 256) / 255 })
        let cpu = DepthUpsampler().upsample(depth: low, confidence: confidence, guide: guide)
        var nudged = DepthUpsampler.Parameters()
        nudged.sigmaRange *= 1.000001
        let sensitivity = Self.differences(cpu, DepthUpsampler(parameters: nudged).upsample(depth: low, confidence: confidence, guide: guide))
        let metal = try gpu.upsample(depth: low, confidence: confidence, guide: guide)
        let report = Self.differences(cpu, metal)
        #expect(report.count <= 2 * sensitivity.count, "gpu: \(report.text)\ncpu with sigma_range + 1e-6: \(sensitivity.text)")
        #expect(zip(cpu.meters, metal.meters).allSatisfy { ($0 > 0) == ($1 > 0) }, "holes differ")
    }

    static func differences(_ cpu: DenseDepth, _ gpu: DenseDepth) -> (count: Int, text: String) {
        let wrong = cpu.meters.indices.filter { abs(cpu.meters[$0] - gpu.meters[$0]) >= 1e-4 }
        let validCPU = cpu.meters.filter { $0 > 0 }.count, validGPU = gpu.meters.filter { $0 > 0 }.count
        let first = wrong.prefix(6).map { "(\($0 % cpu.width), \($0 / cpu.width)): gpu \(gpu.meters[$0]) cpu \(cpu.meters[$0])" }
        let worst = wrong.map { abs(cpu.meters[$0] - gpu.meters[$0]) }.max() ?? 0
        return (wrong.count, "\(wrong.count) of \(cpu.meters.count) pixels differ (worst \(worst)), valid gpu \(validGPU) cpu \(validCPU); first \(first.joined(separator: "; "))")
    }
    #endif
}

@Suite struct InstantSplatterTests {
    let pose = Pose.identity

    @Test func plainWallGivesFlatCoveringDisks() throws {
        let scene = SyntheticScene.wall { _ in [0.6, 0.5, 0.4] }
        let keyframe = scene.keyframe(pose: pose, intrinsics: testIntrinsics)
        var splatter = InstantSplatter()
        let report = splatter.add(keyframe)
        let cloud = splatter.cloud
        // Plain and flat: one disk per 8 x 8 tile (16 px would exceed maxFootprint at 2 m).
        #expect(report.added == (192 / 8) * (144 / 8))
        for i in 0..<cloud.count {
            #expect(abs(cloud.position(i).z + 2) < 1e-3)
            let s = cloud.scale(i)
            #expect(s.z < 0.1 * min(s.x, s.y))
            // Disk normal (third rotation column) along the viewing axis.
            let r = Projection.rotationMatrix(cloud.rotation(i))
            #expect(abs(abs(r[2][2]) - 1) < 1e-3)
        }
        let camera = RenderCamera(pose: pose, intrinsics: testIntrinsics)
        let (color, alpha) = coverage(cloud, camera: camera)
        // Away from the image border the wall is fully covered with the right color.
        var interiorAlpha: Float = 1, worstColor: Float = 0
        for y in 12..<132 {
            for x in 12..<180 {
                interiorAlpha = min(interiorAlpha, alpha[y * 192 + x])
                worstColor = max(worstColor, abs(color[(y * 192 + x) * 3] - 0.6))
            }
        }
        #expect(interiorAlpha > 0.95, "alpha \(interiorAlpha)")
        #expect(worstColor < 0.035, "color error \(worstColor)")
    }

    @Test func textureGetsDenserSplatsAndBetterImage() throws {
        // Squares of 20 px at the working resolution.
        let scene = SyntheticScene.wall(color: SyntheticScene.checker(size: 0.2))
        let keyframe = scene.keyframe(pose: pose, intrinsics: testIntrinsics)
        var adaptive = InstantSplatter()
        adaptive.add(keyframe)
        var uniform = InstantSplatter()
        uniform.parameters.minTile = 16
        uniform.add(keyframe)
        #expect(adaptive.cloud.count > 2 * uniform.cloud.count)

        let camera = RenderCamera(pose: pose, intrinsics: testIntrinsics)
        let target = keyframe.color.rgb
        let a = psnr(CPURasterizer.render(adaptive.cloud, camera: camera).pixels, target)
        let u = psnr(CPURasterizer.render(uniform.cloud, camera: camera).pixels, target)
        // T2 must pay off clearly on texture. Instant splats are a start
        // value; sharp edges come from training (M4) and the color solver (T3).
        #expect(a > u + 4, "adaptive \(a) dB, uniform \(u) dB")
        print("instant splats on 20 px checker: adaptive \(adaptive.cloud.count) splats \(a) dB, uniform \(uniform.cloud.count) splats \(u) dB")
    }

    @Test func tiltedPlaneNormals() throws {
        // Floor-like plane through (0, -1, 0) tilted 45° towards the camera.
        let n = normalize(SIMD3<Float>(0, 1, 1))
        let scene = SyntheticScene(planes: [.init(normal: n, offset: dot(n, [0, -1, -2]), color: { _ in [0.5, 0.5, 0.5] })])
        var splatter = InstantSplatter()
        splatter.add(scene.keyframe(pose: pose, intrinsics: testIntrinsics))
        #expect(splatter.cloud.count > 20)
        for i in 0..<splatter.cloud.count {
            let p = splatter.cloud.position(i)
            #expect(abs(dot(n, p) - dot(n, [0, -1, -2])) < 0.01)
            let r = Projection.rotationMatrix(splatter.cloud.rotation(i))
            let normal = SIMD3(r[0][2], r[1][2], r[2][2])
            #expect(abs(dot(normal, n)) > 0.99)
        }
    }

    @Test func noSplatsBetweenSurfacesAtDepthEdges() {
        // Near box face (x < 0) at 1.2 m in front of a wall at 2.5 m.
        let near = SyntheticScene.Plane(normal: [0, 0, 1], offset: -1.2, color: { _ in [0.9, 0.9, 0.9] })
        let scene = SyntheticScene(planes: [
            .init(normal: [0, 0, 1], offset: -2.5, color: { _ in [0.15, 0.15, 0.2] }),
        ])
        // Compose by hand: the near plane only exists left of x = 0.
        var keyframe = scene.keyframe(pose: pose, intrinsics: testIntrinsics)
        let mixed = SyntheticScene(planes: [near])
        let (nearImage, _) = mixed.render(pose: pose, intrinsics: testIntrinsics)
        var low = scene.lidar(pose: pose, intrinsics: testIntrinsics, width: 48, height: 36)
        for y in 0..<36 { for x in 0..<24 { low.meters[y * 48 + x] = 1.2 } }
        for y in 0..<144 { for x in 0..<96 { keyframe.color[x, y] = nearImage[x, y] } }
        keyframe.depth = DepthUpsampler().upsample(depth: low, confidence: nil, guide: keyframe.color.luma)

        var splatter = InstantSplatter()
        splatter.add(keyframe)
        for i in 0..<splatter.cloud.count {
            let z = -splatter.cloud.position(i).z
            #expect(abs(z - 1.2) < 0.02 || abs(z - 2.5) < 0.02, "splat at depth \(z)")
        }
    }

    @Test func secondViewAddsOnlyNewSurface() {
        let scene = SyntheticScene.wall(color: SyntheticScene.checker(size: 0.1))
        var splatter = InstantSplatter()
        let first = splatter.add(scene.keyframe(pose: pose, intrinsics: testIntrinsics))
        let again = splatter.add(scene.keyframe(pose: pose, intrinsics: testIntrinsics))
        #expect(again.added <= first.added / 50)
        #expect(again.coveredFraction > 0.95)
        // Moving right by a quarter of the view adds roughly the new strip.
        let shifted = Pose(axis: [0, 1, 0], angle: 0, translation: [0.48, 0, 0])
        let third = splatter.add(scene.keyframe(pose: shifted, intrinsics: testIntrinsics))
        #expect(third.added > first.added / 10)
        #expect(third.added < first.added / 2)
    }

    @Test func freeSpaceRemovesFloatersOnly() {
        let scene = SyntheticScene.wall { _ in [0.5, 0.5, 0.5] }
        let keyframe = scene.keyframe(pose: pose, intrinsics: testIntrinsics)
        // A floater 1 m in front of the wall and one hidden behind it.
        let floater = ColoredPoint(position: [0, 0, -1], color: [255, 0, 0])
        let hidden = ColoredPoint(position: [0.1, 0, -3], color: [0, 255, 0])
        var splatter = InstantSplatter(cloud: .fromPoints([floater, hidden], radius: 0.01))
        let first = splatter.add(keyframe)
        #expect(first.carved == 1)
        #expect(splatter.cloud.position(0).z == -1)
        #expect(splatter.cloud.opacity(0) < 0.5)
        var pruned = 0
        for _ in 0..<5 { pruned += splatter.add(keyframe).pruned }
        #expect(pruned == 1)
        #expect(splatter.cloud.position(0) == hidden.position)
        #expect(splatter.cloud.opacity(0) > 0.9)
    }

    @Test func budgetIsRespected() {
        let scene = SyntheticScene.wall(color: SyntheticScene.checker(size: 0.02))
        var splatter = InstantSplatter()
        splatter.parameters.maxSplats = 100
        let report = splatter.add(scene.keyframe(pose: pose, intrinsics: testIntrinsics))
        #expect(report.added == 100)
        #expect(splatter.cloud.count == 100 && splatter.cloud.isConsistent)
    }

    @Test func quaternionFromColumnsRoundTrip() {
        for angle in stride(from: Float(0), through: 3.1, by: 0.37) {
            let axis = normalize(SIMD3<Float>(0.3, -0.8, 0.5))
            let pose = Pose(axis: axis, angle: angle)
            let q = Quaternion.fromColumns(pose.rotate([1, 0, 0]), pose.rotate([0, 1, 0]), pose.rotate([0, 0, 1]))
            let r = Projection.rotationMatrix(q)
            for col in 0..<3 {
                var e = SIMD3<Float>.zero
                e[col] = 1
                let expected = pose.rotate(e)
                #expect(abs(r[0][col] - expected.x) < 1e-4 && abs(r[1][col] - expected.y) < 1e-4 && abs(r[2][col] - expected.z) < 1e-4)
            }
        }
    }
}

@Suite struct LiveInstantSplatsTests {
    @Test func processesKeyframesAndSkipsWhenBusy() async throws {
        let scene = SyntheticScene.wall(color: SyntheticScene.checker(size: 0.2))
        let k = testIntrinsics
        let (color, _) = scene.render(pose: .identity, intrinsics: k)
        let depth = scene.lidar(pose: .identity, intrinsics: k, width: 48, height: 36)
        let updates = Counter()
        let live = LiveInstantSplats { snapshot in updates.add(snapshot.cloud.count) }
        let input = LiveInstantSplats.Input(color: color, depth: depth, confidence: nil, intrinsics: k, cameraToWorld: .identity)
        var accepted = 0
        for _ in 0..<5 where live.submit(input) { accepted += 1 }
        let cloud = live.finish()
        #expect(accepted >= 1 && accepted < 5) // busy: later submissions are skipped
        #expect(updates.values.count == accepted)
        #expect(cloud.count > 100 && updates.values.last == cloud.count)
    }
}

final class Counter: @unchecked Sendable {
    private let lock = NSLock()
    private var stored: [Int] = []
    func add(_ v: Int) { lock.lock(); stored.append(v); lock.unlock() }
    var values: [Int] { lock.lock(); defer { lock.unlock() }; return stored }
}
