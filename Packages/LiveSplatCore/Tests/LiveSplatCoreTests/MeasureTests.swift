import Foundation
import Testing
@testable import LiveSplatCore

@Suite struct MeasureTests {
    /// Square of flat disks on a plane: spacing 2 cm, sigma 1.5 cm, 0.5 mm thick.
    static func plane(center: SIMD3<Float>, normal: SIMD3<Float>, size: Float, opacity: Float = 0.9) -> GaussianCloud {
        let n = normal / (normal * normal).sum().squareRoot()
        let helper: SIMD3<Float> = abs(n.y) < 0.9 ? [0, 1, 0] : [1, 0, 0]
        func cross(_ a: SIMD3<Float>, _ b: SIMD3<Float>) -> SIMD3<Float> {
            SIMD3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x)
        }
        let u = cross(helper, n), uu = u / (u * u).sum().squareRoot()
        let v = cross(n, uu)
        // Rotation with columns (u, v, n) as a quaternion (local z = normal).
        let m = [[uu.x, v.x, n.x], [uu.y, v.y, n.y], [uu.z, v.z, n.z]]
        let w = (max(0, 1 + m[0][0] + m[1][1] + m[2][2])).squareRoot() / 2
        var q: SIMD4<Float>
        if w > 1e-3 {
            q = SIMD4((m[2][1] - m[1][2]) / (4 * w), (m[0][2] - m[2][0]) / (4 * w), (m[1][0] - m[0][1]) / (4 * w), w)
        } else {
            // 180° turns; build from the largest diagonal entry.
            let x = (max(0, 1 + m[0][0] - m[1][1] - m[2][2])).squareRoot() / 2
            q = SIMD4(x, (m[0][1] + m[1][0]) / (4 * x), (m[0][2] + m[2][0]) / (4 * x), (m[2][1] - m[1][2]) / (4 * x))
        }
        let steps = Int(size / 0.02)
        var cloud = GaussianCloud(count: steps * steps, shDegree: 0)
        for a in 0..<steps {
            for b in 0..<steps {
                let i = a * steps + b
                let p = center + (Float(a) - Float(steps - 1) / 2) * 0.02 * uu + (Float(b) - Float(steps - 1) / 2) * 0.02 * v
                for k in 0..<3 { cloud.positions[i * 3 + k] = p[k] }
                for k in 0..<4 { cloud.rotations[i * 4 + k] = q[k] }
                cloud.logScales[i * 3] = log(0.015)
                cloud.logScales[i * 3 + 1] = log(0.015)
                cloud.logScales[i * 3 + 2] = log(0.0005)
                cloud.logitOpacities[i] = GaussianCloud.logit(opacity)
            }
        }
        return cloud
    }

    static func merge(_ a: GaussianCloud, _ b: GaussianCloud) -> GaussianCloud {
        var out = GaussianCloud(count: a.count + b.count, shDegree: 0)
        out.positions = a.positions + b.positions
        out.rotations = a.rotations + b.rotations
        out.logScales = a.logScales + b.logScales
        out.logitOpacities = a.logitOpacities + b.logitOpacities
        out.shDC = a.shDC + b.shDC
        return out
    }

    static let camera: RenderCamera = {
        let k = CameraIntrinsics(fx: 500, fy: 500, cx: 320, cy: 240, width: 640, height: 480)
        return RenderCamera(pose: .lookAt(eye: [0, 0, 0], target: [0, 0, -1]), intrinsics: k, near: 0.05)
    }()

    @Test func rayAndScreenAreInverse() {
        let camera = RenderCamera(pose: .lookAt(eye: [1, 2, 3], target: [0, 0.5, -1]), intrinsics: Self.camera.intrinsics)
        for pixel in [SIMD2<Float>(10, 20), [320, 240], [600, 470]] {
            let (o, d) = SplatPicker.ray(camera: camera, pixel: pixel)
            let back = SplatPicker.screen(o + 4 * d, camera: camera)!
            #expect(abs(back.x - pixel.x) < 1e-2 && abs(back.y - pixel.y) < 1e-2)
        }
    }

    @Test func hitsAFrontalWall() throws {
        let wall = Self.plane(center: [0, 0, -3], normal: [0, 0, 1], size: 3)
        for pixel in [SIMD2<Float>(320, 240), [100, 50], [555, 400]] {
            let hit = try #require(SplatPicker.pick(wall, camera: Self.camera, pixel: pixel))
            #expect(abs(hit.point.z + 3) < 0.001, "z \(hit.point.z)")
            #expect(hit.coverage > 0.9)
        }
    }

    @Test func hitsAnObliqueWallOnItsPlane() throws {
        let normal = SIMD3<Float>(sin(0.8), 0, cos(0.8))
        let center = SIMD3<Float>(0.3, 0, -2.5)
        let wall = Self.plane(center: center, normal: normal, size: 3)
        for pixel in [SIMD2<Float>(320, 240), [250, 100], [400, 380]] {
            let hit = try #require(SplatPicker.pick(wall, camera: Self.camera, pixel: pixel))
            let offPlane = ((hit.point - center) * normal).sum()
            #expect(abs(offPlane) < 0.002, "pixel \(pixel): \(offPlane) m off the plane")
            let screen = SplatPicker.screen(hit.point, camera: Self.camera)!
            #expect(abs(screen.x - pixel.x) < 0.05 && abs(screen.y - pixel.y) < 0.05)
        }
    }

    @Test func distanceOnTheFloorMatchesGeometry() throws {
        // Floor 1.5 m below a camera that looks down the room.
        let floor = Self.plane(center: [0, -1.5, -3], normal: [0, 1, 0], size: 4)
        let k = Self.camera.intrinsics
        let camera = RenderCamera(pose: .lookAt(eye: [0, 0, 0], target: [0, -1, -2]), intrinsics: k, near: 0.05)
        let a = try #require(SplatPicker.pick(floor, camera: camera, pixel: [150, 300]))
        let b = try #require(SplatPicker.pick(floor, camera: camera, pixel: [500, 420]))
        func exact(_ pixel: SIMD2<Float>) -> SIMD3<Float> {
            let (o, d) = SplatPicker.ray(camera: camera, pixel: pixel)
            return o + (-1.5 - o.y) / d.y * d
        }
        let measured = ((a.point - b.point) * (a.point - b.point)).sum().squareRoot()
        let truth = ((exact([150, 300]) - exact([500, 420])) * (exact([150, 300]) - exact([500, 420]))).sum().squareRoot()
        #expect(abs(measured - truth) / truth < 0.002, "\(measured) vs \(truth)")
    }

    @Test func frontSurfaceOccludesTheBack() throws {
        let back = Self.plane(center: [0, 0, -4], normal: [0, 0, 1], size: 5)
        let front = Self.plane(center: [-0.75, 0, -2], normal: [0, 0, 1], size: 1.5)
        let scene = Self.merge(back, front)
        let left = try #require(SplatPicker.pick(scene, camera: Self.camera, pixel: [200, 240]))
        let right = try #require(SplatPicker.pick(scene, camera: Self.camera, pixel: [500, 240]))
        #expect(abs(left.point.z + 2) < 0.002)
        #expect(abs(right.point.z + 4) < 0.002)
        #expect(SplatPicker.pick(front, camera: Self.camera, pixel: [600, 50]) == nil)
    }

    @Test func faintSurfacesDoNotCount() {
        let glass = Self.plane(center: [0, 0, -2], normal: [0, 0, 1], size: 2, opacity: 0.1)
        #expect(SplatPicker.pick(glass, camera: Self.camera, pixel: [320, 240]) == nil)
    }

    @Test func calibrationScalesLengthsAndPersists() throws {
        var set = MeasurementSet()
        let segment = MeasurementSet.Segment(a: [0, 0, 0], b: [0, 0, 2.02])
        set.segments.append(segment)
        #expect(abs(set.length(segment) - 2.02) < 1e-6)
        #expect(abs(MeasurementSet.deviation(measured: 2.02, reference: 2) - 0.01) < 1e-6)
        set.calibrate(segment, toMeters: 2)
        #expect(abs(set.length(segment) - 2) < 1e-6)
        #expect(set.reference?.measuredMeters == 2.02)

        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("measure-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let file = directory.appendingPathComponent("trained_splats.ply")
        #expect(MeasurementSet.sidecar(for: file).lastPathComponent == "trained_splats.measure.json")
        #expect(MeasurementSet.load(for: file) == MeasurementSet())
        try set.save(for: file)
        #expect(MeasurementSet.load(for: file) == set)
        // Inside a scan folder the instant and trained splats share one file.
        try Data("{}".utf8).write(to: directory.appendingPathComponent("transforms.json"))
        #expect(MeasurementSet.sidecar(for: file).lastPathComponent == "measurements.json")
        #expect(MeasurementSet.sidecar(for: directory.appendingPathComponent("instant_splats.ply")) == MeasurementSet.sidecar(for: file))

        let cloud = randomCloud(10, degree: 1, seed: 2)
        let scaled = cloud.scaled(by: set.scale)
        #expect(abs(scaled.scale(3).x - cloud.scale(3).x * set.scale) < 1e-6)
        #expect(abs(scaled.position(3).y - cloud.position(3).y * set.scale) < 1e-6)
    }

    /// Uncertain along the view: that counts for lengths in depth, not for those across.
    @Test func toleranceFollowsTheSpreadOfTheSplats() {
        var hit = SplatHit(point: [0, 0, -2], distance: 2, coverage: 1, splat: 0, spread: 0.02)
        let blurred = MeasurementSet.PointError(hit: hit, from: .zero, metersPerPoint: 0.001)
        hit.spread = 0.001
        let sharp = MeasurementSet.PointError(hit: hit, from: .zero, metersPerPoint: 0.001)
        let set = MeasurementSet()
        func tolerance(_ b: SIMD3<Float>, _ e: MeasurementSet.PointError?) -> Float {
            set.tolerance(.init(a: [0, 0, -2], b: b, errorA: e, errorB: e))
        }
        #expect(tolerance([0, 0, -2.2], blurred) > 0.05 && tolerance([0, 0, -2.2], sharp) < 0.012)
        #expect(abs(tolerance([0.2, 0, -2], blurred) - tolerance([0.2, 0, -2], sharp)) < 0.001)
        #expect(tolerance([2, 0, -2], sharp) > 2 * tolerance([0.2, 0, -2], sharp), "the scale counts for long ones")
        #expect(tolerance([0.2, 0, -2], nil) >= 0.008, "measurements from before")
    }

    /// A long reference helps, a short one must not pretend to.
    @Test func longReferencesNarrowTheTolerance() {
        let long = MeasurementSet.Segment(a: .zero, b: [2, 0, 0]), short = MeasurementSet.Segment(a: .zero, b: [0.066, 0, 0])
        let plain = MeasurementSet().tolerance(long)
        var good = MeasurementSet(), bad = MeasurementSet()
        good.calibrate(long, toMeters: 2.02)
        bad.calibrate(short, toMeters: 0.068)
        #expect(good.tolerance(long) < plain && bad.tolerance(long) > 3 * plain)
        #expect(MeasurementSet.isUseful(reference: 2, segment: long) && !MeasurementSet.isUseful(reference: 0.066, segment: short))
    }

    @Test func showsNoMoreDigitsThanKnown() {
        #expect(MeasurementSet.format(0.0662, tolerance: 0.0082) == "6,6 cm ± 0,8")
        #expect(MeasurementSet.format(0.824, tolerance: 0.021) == "82 cm ± 2")
        #expect(MeasurementSet.format(2.4312, tolerance: 0.0613) == "2,43 m ± 0,06")
        #expect(MeasurementSet.format(2.4312, tolerance: 0.002, decimalSeparator: ".") == "2.43 m ± 0.01")
    }

    /// Points can be taken hold of and moved (E95).
    @Test func endsAreFoundAndMoved() throws {
        var set = MeasurementSet()
        let long = MeasurementSet.Segment(a: [-0.5, 0, -2], b: [0.5, 0, -2]), short = MeasurementSet.Segment(a: [0.5, 0.05, -2], b: [0.5, 0.5, -2])
        set.segments = [long, short]
        // 250 pixels per meter there, the middle at (320, 240).
        #expect(set.end(near: [200, 235], camera: Self.camera, reach: 28) == .init(segment: long.id, first: true))
        #expect(set.end(near: [446, 228], camera: Self.camera, reach: 28) == .init(segment: short.id, first: true))
        #expect(set.end(near: [446, 237], camera: Self.camera, reach: 28) == .init(segment: long.id, first: false))
        #expect(set.end(near: [320, 240], camera: Self.camera, reach: 28) == nil)

        let end = MeasurementSet.End(segment: long.id, first: false)
        let hit = GeometrySnap.Hit(kind: .corner, point: [0.7, 0, -2], normal: [0, 0, 1], axis: nil, scatter: 0.002)
        set.move(end, to: hit.point, error: .init(snapped: hit, from: .zero, metersPerPoint: 0.004))
        #expect(set.point(end) == hit.point && set.segments[1] == short)
        #expect(abs(set.length(set.segments[0]) - 1.2) < 1e-6 && set.scale == 1)
        #expect(set.segments[0].errorB?.spread == 0.002 && set.segments[0].errorA == nil)
        set.move(.init(segment: UUID(), first: true), to: .zero, error: nil)
        #expect(set.segments[1] == short)

        // The segment of the Kontrollmaß keeps its known length, the others follow.
        set.calibrate(set.segments[0], toMeters: 1.2)
        set.move(end, to: [0.5, 0, -2], error: nil)
        #expect(abs(set.length(set.segments[0]) - 1.2) < 1e-6 && abs(set.scale - 1.2) < 1e-6)
        #expect(abs(set.length(set.segments[1]) - 0.54) < 1e-6)
        set.move(.init(segment: short.id, first: false), to: [0.5, 1.05, -2], error: nil)
        #expect(abs(set.scale - 1.2) < 1e-6 && abs(set.length(set.segments[1]) - 1.2) < 1e-6)
    }

    /// Two sheets one behind the other: the spread shows it, a single wall has none.
    @Test func pickReportsTheSpread() throws {
        func wall(_ z: [Float], opacity: Float) -> GaussianCloud {
            var cloud = GaussianCloud(count: z.count, shDegree: 0)
            for i in z.indices {
                cloud.positions[i * 3 + 2] = z[i]
                for (c, s) in [Float(0.3), 0.3, 0.001].enumerated() { cloud.logScales[i * 3 + c] = log(s) }
                cloud.rotations[i * 4] = 1
                cloud.logitOpacities[i] = log(opacity / (1 - opacity))
            }
            return cloud
        }
        let camera = RenderCamera(pose: .lookAt(eye: [0, 0, 0], target: [0, 0, -1]),
                                  intrinsics: CameraIntrinsics(fx: 100, fy: 100, cx: 50, cy: 50, width: 100, height: 100), near: 0.05)
        let single = try #require(SplatPicker.pick(wall([-1], opacity: 0.95), camera: camera, pixel: [50, 50]))
        let double = try #require(SplatPicker.pick(wall([-1, -1.1], opacity: 0.6), camera: camera, pixel: [50, 50]))
        #expect(single.spread == 0 && abs(double.spread - 0.05) < 0.002)
    }
}
