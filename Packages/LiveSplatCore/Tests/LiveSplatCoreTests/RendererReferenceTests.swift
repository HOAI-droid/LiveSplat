import Foundation
import Testing
@testable import LiveSplatCore

/// Expected values in these tests are computed by hand in the comments.
@Suite struct ProjectionTests {
    // fx = fy = 100, principal point (50, 50), 100 x 100 px, camera at the
    // origin looking down -Z.
    static let camera = RenderCamera(
        pose: .identity,
        intrinsics: CameraIntrinsics(fx: 100, fy: 100, cx: 50, cy: 50, width: 100, height: 100))

    static func single(at p: SIMD3<Float>, scale: SIMD3<Float>, rotation: SIMD4<Float> = [0, 0, 0, 1], opacity: Float = 0.5) -> GaussianCloud {
        var c = GaussianCloud(count: 1, shDegree: 0)
        c.positions = [p.x, p.y, p.z]
        c.logScales = [log(scale.x), log(scale.y), log(scale.z)]
        c.rotations = [rotation.x, rotation.y, rotation.z, rotation.w]
        c.logitOpacities = [GaussianCloud.logit(opacity)]
        return c
    }

    @Test func isotropicOnAxis() throws {
        // depth 2, J = [[50, 0, 0], [0, -50, 0]], Σ = 0.01 I
        // -> cov2D = 25 I, + 0.3 = 25.3; conic = 1 / 25.3
        // λ = 25.3 + sqrt(0.1) = 25.616, radius = ceil(3 * 5.0612) = 16
        let p = try #require(Projection.project(cloud: Self.single(at: [0, 0, -2], scale: [0.1, 0.1, 0.1]), index: 0, camera: Self.camera))
        #expect(p.center == [50, 50])
        #expect(p.depth == 2)
        #expect(abs(p.covariance.x - 25.3) < 1e-4 && abs(p.covariance.y) < 1e-6 && abs(p.covariance.z - 25.3) < 1e-4)
        #expect(abs(p.conic.x - 1 / 25.3) < 1e-6 && abs(p.conic.z - 1 / 25.3) < 1e-6)
        #expect(p.radius == 16)
        #expect(abs(p.opacity - 0.5) < 1e-6)
    }

    @Test func offAxisUsesPerspectiveJacobian() throws {
        // x = 1, depth 2: J row 0 = [50, 0, fx * x / d² = 25]
        // a = 0.01 * (50² + 25²) + 0.3 = 31.55, c = 25.3, b = 0; u = 100 * 0.5 + 50 = 100
        let p = try #require(Projection.project(cloud: Self.single(at: [1, 0, -2], scale: [0.1, 0.1, 0.1]), index: 0, camera: Self.camera))
        #expect(abs(p.center.x - 100) < 1e-4 && abs(p.center.y - 50) < 1e-4)
        #expect(abs(p.covariance.x - 31.55) < 1e-3)
        #expect(abs(p.covariance.y) < 1e-5)
        #expect(abs(p.covariance.z - 25.3) < 1e-4)
    }

    @Test func yUpMapsToSmallerRow() throws {
        // y = +0.5 at depth 2 -> v = -100 * 0.25 + 50 = 25 (image rows grow downwards)
        let p = try #require(Projection.project(cloud: Self.single(at: [0, 0.5, -2], scale: [0.1, 0.1, 0.1]), index: 0, camera: Self.camera))
        #expect(abs(p.center.y - 25) < 1e-4)
    }

    @Test func rotationSwapsAxes() throws {
        // scale (0.2, 0.1, 0.1) rotated 90° about Z: long axis along Y.
        // Σ = diag(0.01, 0.04, 0.01) -> a = 25.3, c = 100.3
        let h = Float(0.5).squareRoot()
        let p = try #require(Projection.project(cloud: Self.single(at: [0, 0, -2], scale: [0.2, 0.1, 0.1], rotation: [0, 0, h, h]), index: 0, camera: Self.camera))
        #expect(abs(p.covariance.x - 25.3) < 1e-3)
        #expect(abs(p.covariance.z - 100.3) < 1e-3)
        // λ = 100.3 -> radius = ceil(3 * 10.015) = 31
        #expect(p.radius == 31)
    }

    @Test func cameraMovesWithPose() throws {
        // Camera at (0, 0, 3) looking at the origin sees a point at the origin at depth 3, centered.
        var camera = Self.camera
        camera.pose = .lookAt(eye: [0, 0, 3], target: [0, 0, 0])
        let p = try #require(Projection.project(cloud: Self.single(at: [0, 0, 0], scale: [0.1, 0.1, 0.1]), index: 0, camera: camera))
        #expect(abs(p.depth - 3) < 1e-5)
        #expect(abs(p.center.x - 50) < 1e-4 && abs(p.center.y - 50) < 1e-4)
        // Seen from the side (+X), a point at +Z appears on the left.
        camera.pose = .lookAt(eye: [3, 0, 0], target: [0, 0, 0])
        let q = try #require(Projection.project(cloud: Self.single(at: [0, 0, 1], scale: [0.1, 0.1, 0.1]), index: 0, camera: camera))
        #expect(q.center.x < 50)
    }

    @Test func behindNearPlaneIsCulled() {
        #expect(Projection.project(cloud: Self.single(at: [0, 0, 2], scale: [0.1, 0.1, 0.1]), index: 0, camera: Self.camera) == nil)
        #expect(Projection.project(cloud: Self.single(at: [0, 0, -0.1], scale: [0.1, 0.1, 0.1]), index: 0, camera: Self.camera) == nil)
    }

    @Test func poseInverse() {
        let pose = Pose.lookAt(eye: [1, 2, 3], target: [0, 0.5, -1])
        let p = SIMD3<Float>(0.3, -0.7, 2)
        let back = pose.inverse.transform(pose.transform(p))
        #expect(((back - p) * (back - p)).sum() < 1e-10)
    }

    @Test func tileRect() {
        // center 50, radius 16: x from 34 to 66 -> tiles floor(34/16) = 2 to ceil(66/16) = 5 (exclusive)
        let r = Projection.tileRect(center: [50, 50], radius: 16, tilesX: 7, tilesY: 7)
        #expect(r.min == [2, 2] && r.max == [5, 5])
        // clamped at the image border
        let e = Projection.tileRect(center: [2, 98], radius: 10, tilesX: 7, tilesY: 7)
        #expect(e.min == [0, 5] && e.max == [1, 7])
        // fully outside -> empty
        let o = Projection.tileRect(center: [-40, 50], radius: 10, tilesX: 7, tilesY: 7)
        #expect(o.min.x == o.max.x)
    }

    @Test func shDegreeOne() {
        // View direction (0, 0, -1): color = C0 * dc + C1 * z * sh[1] + 0.5 = -0.48860 * 0.2 + 0.5
        var c = Self.single(at: [0, 0, -2], scale: [0.1, 0.1, 0.1])
        c = GaussianCloud(count: 1, shDegree: 1)
        c.positions = [0, 0, -2]
        c.shRest = [0, 0, 0, 0.2, 0.2, 0.2, 0, 0, 0]
        let color = SphericalHarmonics.color(cloud: c, index: 0, cameraPosition: .zero)
        #expect(abs(color.x - (0.5 - 0.488_602_5 * 0.2)) < 1e-6)
    }
}

@Suite struct RadixSortTests {
    @Test func histogramAndScanByHand() {
        // Digits of the low byte: 1, 0, 1, 2 (one block) -> counts 1, 2, 1
        let keys: [UInt32] = [0x101, 0x200, 0x001, 0x302]
        let h = RadixSort.histogram(keys, shift: 0)
        #expect(Array(h[0..<3]) == [1, 2, 1])
        #expect(Array(RadixSort.exclusiveScan(h)[0..<4]) == [0, 1, 3, 4])
        let (k, v) = RadixSort.pass(keys: keys, values: [0, 1, 2, 3], shift: 0)
        #expect(k == [0x200, 0x101, 0x001, 0x302])
        #expect(v == [1, 0, 2, 3])
    }

    @Test(arguments: [0, 1, 255, 256, 257, 1000, 5000])
    func matchesStableSort(count: Int) {
        var rng = SplitMix(seed: UInt64(count) + 7)
        // Few distinct keys to exercise stability across blocks.
        let keys = (0..<count).map { _ in UInt32(truncatingIfNeeded: rng.next()) & 0xF0F0_0F0F }
        let values = (0..<UInt32(count)).map { $0 }
        let (k, v) = RadixSort.sort(keys: keys, values: values)
        let expected = zip(keys, values).sorted { $0.0 != $1.0 ? $0.0 < $1.0 : $0.1 < $1.1 }
        #expect(k == expected.map(\.0))
        #expect(v == expected.map(\.1))
    }

    @Test func backToFront() {
        #expect(RadixSort.backToFrontOrder(depths: [1, 3, 2, 0.5]) == [1, 2, 0, 3])
    }
}

@Suite struct TileAndRasterTests {
    @Test func binsAreFrontToBackPerTile() {
        var c = GaussianCloud(count: 2, shDegree: 0)
        c.positions = [0, 0, -3, 0, 0, -2]
        c.logScales = [Float](repeating: log(0.05), count: 6)
        let projected = CPURasterizer.project(c, camera: ProjectionTests.camera)
        let bins = TileBins.build(projected, width: 100, height: 100)
        #expect(bins.tilesX == 7 && bins.tilesY == 7)
        let center = bins.ranges[3 * 7 + 3]
        #expect(Array(bins.splats[center]) == [1, 0]) // nearer splat first
        #expect(bins.ranges[0].isEmpty)
    }

    @Test func singleSplatPixelValue() throws {
        // opacity 0.5, color 0.8 (dc = 0.3 / C0), black background.
        // Pixel (50, 50) has its center at (50.5, 50.5): d = (0.5, 0.5),
        // power = -0.5 * 0.5 / 25.3, alpha = 0.5 * exp(power), value = 0.8 * alpha.
        var c = ProjectionTests.single(at: [0, 0, -2], scale: [0.1, 0.1, 0.1])
        c.shDC = [Float](repeating: 0.3 / GaussianCloud.shC0, count: 3)
        let image = CPURasterizer.render(c, camera: ProjectionTests.camera)
        let alpha = 0.5 * exp(-0.25 / 25.3)
        let v = image.pixels[(50 * 100 + 50) * 3]
        #expect(abs(v - 0.8 * Float(alpha)) < 1e-4)
        #expect(image.pixels[0] == 0) // corner untouched
    }
}

@Suite struct ViewerSupportTests {
    @Test func orbitLooksAtTarget() throws {
        var orbit = OrbitCamera(target: [1, 0.5, -2], distance: 3, yaw: 0.7, pitch: 0.4)
        orbit.orbit(deltaYaw: 0.2, deltaPitch: 5) // pitch is clamped
        #expect(orbit.pitch == 1.5)
        let eye = orbit.eye
        let d = eye - orbit.target
        #expect(abs((d * d).sum().squareRoot() - 3) < 1e-5)
        let camera = orbit.renderCamera(width: 200, height: 100)
        var cloud = GaussianCloud(count: 1, shDegree: 0)
        cloud.positions = [1, 0.5, -2]
        let p = try #require(Projection.project(cloud: cloud, index: 0, camera: camera))
        #expect(abs(p.center.x - 100) < 1e-3 && abs(p.center.y - 50) < 1e-3)
    }

    @Test func framingFitsBounds() {
        var cloud = GaussianCloud(count: 2, shDegree: 0)
        cloud.positions = [-1, 0, 0, 1, 0, 0]
        let orbit = OrbitCamera.framing(cloud)
        #expect(orbit.target == [0, 0, 0])
        // radius 1, half fov 30° -> distance 2
        #expect(abs(orbit.distance - 2) < 1e-5)
    }

    @Test func loadsByExtension() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("splatfile-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        var cloud = GaussianCloud(count: 3, shDegree: 1)
        cloud.positions = [0, 1, 2, 3, 4, 5, 6, 7, 8]
        let ply = dir.appendingPathComponent("a.ply")
        try GaussianPLY.write(cloud).write(to: ply)
        #expect(try SplatFile.load(contentsOf: ply).positions == cloud.positions)
        let spz = dir.appendingPathComponent("b.spz")
        try fixture("v3_sh1.spz").write(to: spz)
        #expect(try SplatFile.load(contentsOf: spz).count == 40)
        #expect(throws: SplatFile.LoadError.self) { try SplatFile.load(contentsOf: dir.appendingPathComponent("c.obj")) }
    }
}
