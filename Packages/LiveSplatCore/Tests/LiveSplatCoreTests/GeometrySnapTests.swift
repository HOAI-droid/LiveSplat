import Foundation
import Testing
@testable import LiveSplatCore

/// Points that settle on surfaces, edges and corners (E95): a box on a table, looked at from above.
@Suite struct GeometrySnapTests {
    /// Table at y = 0; the box spans ±0.15, 0...0.12, ±0.1 m.
    static let high = SIMD3<Float>(0.15, 0.12, 0.1)

    static func distance(_ o: SIMD3<Float>, _ d: SIMD3<Float>) -> Float {
        var t: Float = d.y < 0 ? -o.y / d.y : .infinity
        let lo = SIMD3<Float>(-high.x, 0, -high.z), a = (lo - o) / d, b = (high - o) / d
        let near = SIMD3(min(a.x, b.x), min(a.y, b.y), min(a.z, b.z)), far = SIMD3(max(a.x, b.x), max(a.y, b.y), max(a.z, b.z))
        if near.max() < far.min(), near.max() > 0 { t = min(t, near.max()) }
        return t
    }

    static func depth(_ camera: RenderCamera) -> DepthMap {
        let k = camera.intrinsics, eye = camera.position
        return DepthMap(width: k.width, height: k.height, meters: (0..<(k.width * k.height)).map { i in
            let ray = camera.pose.transform(k.unproject(u: Float(i % k.width) + 0.5, v: Float(i / k.width) + 0.5, depth: 1)) - eye
            let t = distance(eye, ray)
            return t.isFinite ? t : 0
        })
    }

    /// Camera of a phone in screen points, 60 cm away.
    static let screen: RenderCamera = {
        let k = CameraIntrinsics(fx: 700, fy: 700, cx: 200, cy: 400, width: 400, height: 800)
        return RenderCamera(pose: .lookAt(eye: [0.3, 0.45, 0.35], target: [0.02, 0.08, 0]), intrinsics: k, near: 0.02)
    }()

    func look(at finger: SIMD2<Float>, previous: GeometrySnap.Hit? = nil) -> GeometrySnap.Hit? {
        let close = GeometrySnap.closeUp(Self.screen, around: finger)
        return GeometrySnap.find(depth: Self.depth(close.camera), camera: close.camera, finger: close.finger,
                                 scale: GeometrySnap.side / Float(GeometrySnap.pixels), previous: previous)
    }

    func length(_ v: SIMD3<Float>) -> Float { (v * v).sum().squareRoot() }

    @Test func settlesOnCornersEdgesAndSurfaces() throws {
        let corner = Self.high, at = try #require(SplatPicker.screen(corner, camera: Self.screen))
        let a = try #require(look(at: at + SIMD2(5, -4)))
        #expect(a.kind == .corner && length(a.point - corner) < 0.002, "\(a)")

        let middle = SIMD3<Float>(0.02, 0.12, 0.1), beside = try #require(SplatPicker.screen(middle, camera: Self.screen))
        let b = try #require(look(at: beside + SIMD2(3, 6)))
        #expect(b.kind == .edge && abs(b.point.y - 0.12) < 0.001 && abs(b.point.z - 0.1) < 0.001, "\(b)")
        #expect(abs(try #require(b.axis).x) > 0.999)

        let top = SIMD3<Float>(-0.03, 0.12, 0), on = try #require(SplatPicker.screen(top, camera: Self.screen))
        let c = try #require(look(at: on))
        #expect(c.kind == .surface && length(c.point - top) < 0.001 && c.normal.y > 0.999 && c.axis == nil, "\(c)")
    }

    @Test func staysAWhileOnceItSettled() throws {
        let middle = SIMD3<Float>(0.02, 0.12, 0.1), beside = try #require(SplatPicker.screen(middle, camera: Self.screen))
        let edge = try #require(look(at: beside))
        #expect(edge.kind == .edge)
        // Straight away from the edge on the screen, a little beyond its reach.
        let next = try #require(SplatPicker.screen(middle + SIMD3(0.01, 0, 0), camera: Self.screen)) - beside
        let across = SIMD2(-next.y, next.x) / (next * next).sum().squareRoot(), away = beside + 14 * across
        #expect(look(at: away)?.kind == .surface)
        #expect(look(at: away, previous: edge)?.kind == .edge)
    }

    @Test func nothingThereGivesNothing() {
        #expect(look(at: [200, -4000]) == nil)
    }

    @Test func closeUpShowsTheSamePlaces() throws {
        let finger = SIMD2<Float>(130, 512), close = GeometrySnap.closeUp(Self.screen, around: finger, side: 48, pixels: 360)
        #expect(close.finger == SIMD2(180, 180) && close.camera.intrinsics.width == 360)
        for p in [SIMD3<Float>(0, 0.12, 0), [0.1, 0.05, 0.1]] {
            let a = try #require(SplatPicker.screen(p, camera: Self.screen)), b = try #require(SplatPicker.screen(p, camera: close.camera))
            let there = (a - finger) * 7.5 + close.finger
            #expect(abs(there.x - b.x) < 0.02 && abs(there.y - b.y) < 0.02)
        }
    }

    @Test func clicksOnlyWhenSomethingNewIsReached() {
        typealias Hit = GeometrySnap.Hit
        let surface = Hit(kind: .surface, point: .zero, normal: [0, 1, 0], axis: nil, scatter: 0.001)
        let edge = Hit(kind: .edge, point: [0, 0, 0.1], normal: [0, 1, 0], axis: [1, 0, 0], scatter: 0.001)
        let corner = Hit(kind: .corner, point: [0.1, 0, 0.1], normal: [0, 1, 0], axis: nil, scatter: 0.001)
        #expect(GeometrySnap.click(from: nil, to: surface) == .surface)
        #expect(GeometrySnap.click(from: surface, to: edge) == .edge)
        #expect(GeometrySnap.click(from: edge, to: corner) == .corner)
        #expect(GeometrySnap.click(from: corner, to: surface) == .surface)
        // Along the same edge or surface: quiet. Another edge or a turned surface: not.
        var on = edge
        on.point.x = 0.05
        #expect(GeometrySnap.click(from: edge, to: on) == nil)
        on.point.z = 0.13
        #expect(GeometrySnap.click(from: edge, to: on) == .edge)
        #expect(GeometrySnap.click(from: surface, to: surface) == nil)
        var wall = surface
        wall.normal = [1, 0, 0]
        #expect(GeometrySnap.click(from: surface, to: wall) == .surface)
    }

    @Test func slowFingersMoveThePointFinely() {
        var slow = FineDrag(point: [100, 100], finger: [104, 97])
        #expect(slow.position == SIMD2(100, 100)) // no jump under the finger
        for i in 1...20 { slow.move(to: [104 + Float(i), 97], seconds: 0.05) } // 20 points per second
        #expect(abs(slow.position.x - 106) < 0.01 && slow.position.y == 100)
        var fast = FineDrag(point: [100, 100], finger: [100, 100])
        for i in 1...10 { fast.move(to: [100 + 10 * Float(i), 100], seconds: 0.016) }
        #expect(abs(fast.position.x - 200) < 0.01)
    }
}
