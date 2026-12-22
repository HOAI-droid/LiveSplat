import Foundation
import Testing
@testable import LiveSplatCore

/// Heat maps, photo comparison, walking and cutting in the viewer (E72–E74).
@Suite struct ViewerModesTests {
    private func near(_ a: SIMD3<Float>, _ b: SIMD3<Float>, _ e: Float = 1e-3) -> Bool { length(a - b) < e }

    // MARK: Heat maps

    @Test func heatScaleInterpolates() {
        let s = HeatScale.overdraw
        #expect(s.color(0) == s.stops[0].color && s.color(5000) == s.stops.last!.color)
        #expect(near(s.color(64), s.stops[3].color))
        // Halfway on the logarithmic scale between 64 and 128 layers.
        let middle = (s.stops[3].color + s.stops[4].color) / 2
        #expect(near(s.color(64 * Float(2).squareRoot()), middle))
    }

    /// The shader carries the same stops.
    @Test func shaderUsesTheSameScale() throws {
        let url = try #require(RendererResources.splatShader)
        let source = try String(contentsOf: url, encoding: .utf8)
        for s in HeatScale.overdraw.stops {
            let c = s.color
            #expect(source.contains(String(format: "float4(%.2ff, %.2ff, %.2ff, %.1ff)", c.x, c.y, c.z, s.value)))
        }
    }

    /// One wall without its drawing is found; a darker picture is no fault.
    @Test func scanQualityFindsTheBlurredWall() throws {
        let room = TestRoom(count: 16, turns: 1), (scan, loader) = try room.scan(poses: room.poses)
        defer { try? FileManager.default.removeItem(at: scan) }
        var cloud = GaussianCloud(count: 0, shDegree: 0), blurred: [Bool] = []
        var points: [SIMD3<Float>] = [], rng = SplitMix(seed: 4)
        for _ in 0..<4000 {
            let eye = SIMD3<Float>(0, 1.2, 0), d = normalize(SIMD3(rng.uniform(-1, 1), rng.uniform(-0.4, 0.4), rng.uniform(-1, 1)))
            let (t, axis) = TestRoom.hit(eye, d), p = eye + d * t
            guard axis != 1 else { continue }
            points.append(p)
            blurred.append(axis == 0 && p.x > 0)
        }
        cloud = GaussianCloud(count: points.count, shDegree: 0)
        for (i, p) in points.enumerated() {
            for a in 0..<3 {
                cloud.positions[i * 3 + a] = p[a]
                cloud.logScales[i * 3 + a] = -4
            }
            cloud.logitOpacities[i] = 3
        }
        let render: ScanQuality.Render = { camera in
            let k = camera.intrinsics
            var image = TestRoom.photo(camera.pose, width: k.width)
            for y in 0..<k.height {
                for x in 0..<k.width {
                    let d = camera.pose.rotate(k.unproject(u: Float(x) + 0.5, v: Float(y) + 0.5, depth: 1))
                    let (_, axis) = TestRoom.hit(camera.position, d)
                    if axis == 0, d.x > 0 { image[x, y] = SIMD3(0.5, 0.48, 0.45) }
                    image[x, y] *= 0.8
                }
            }
            return image
        }
        var p = ScanQuality.Parameters()
        p.width = 320
        let reconstructor = ScanReconstructor(scan: scan, loadImage: loader), frames = try ScanDatasetReader.frames(root: scan)
        let map = try #require(try ScanQuality(cloud: cloud, scan: reconstructor, frames: frames, parameters: p, render: render))
        func mean(_ wanted: Bool) -> Float {
            let v = map.difference.indices.filter { blurred[$0] == wanted && map.difference[$0] >= 0 }.map { map.difference[$0] }
            return v.reduce(0, +) / Float(max(1, v.count))
        }
        #expect(mean(true) > 5 * mean(false), "\(mean(true)) \(mean(false))")
        #expect(mean(false) < HeatScale.quality.stops[1].value)
        #expect(abs(map.good + map.medium + map.weak + map.unseen - 1) < 1e-3)
        let painted = map.painted(cloud)
        #expect(painted.count == cloud.count && painted.positions == cloud.positions)
        #expect(try ScanQuality(cloud: cloud, scan: reconstructor, frames: frames, parameters: p, render: render, progress: { _ in false }) == nil)
    }

    // MARK: Photos

    @Test func nearestPhotoLooksTheSameWay() {
        let k = TestRoom.full
        func frame(_ eye: SIMD3<Float>, _ target: SIMD3<Float>, blur: Float = 0) -> ScanFrameInfo {
            ScanFrameInfo(imagePath: "", cameraToWorld: .lookAt(eye: eye, target: target), intrinsics: k, blurPixels: blur)
        }
        let frames = [frame([0, 1, 0], [0, 1, 5]), frame([0.1, 1, 0], [0, 1, -5], blur: 30), frame([0.2, 1, 0], [0, 1, -5]), frame([3, 1, 0], [0, 1, -5])]
        #expect(ScanFrameInfo.nearest(to: .lookAt(eye: [0, 1, 0], target: [0, 1, -5]), in: frames) == 2)
        #expect(ScanFrameInfo.nearest(to: .identity, in: []) == nil)
    }

    @Test func exposureIsMatched() {
        var photo = ColorImage(width: 8, height: 4)
        for y in 0..<4 { for x in 0..<8 { photo[x, y] = SIMD3(Float(x) / 10, 0.3, Float(y) / 8) } }
        var dark = photo
        for i in dark.rgb.indices { dark.rgb[i] *= 0.6 }
        let out = dark.exposed(like: photo)
        #expect(zip(out.rgb, photo.rgb).allSatisfy { abs($0 - $1) < 1e-3 })
    }

    // MARK: Walking

    @Test func walkingKeepsTheHeight() {
        var c = OrbitCamera(pose: .lookAt(eye: [0, 1.5, 0], target: [2, 0.2, -2]))
        let eye = c.eye, f = c.forward
        c.walk(right: 0, ahead: 1)
        let level = normalize(SIMD3(f.x, 0, f.z))
        #expect(near(c.eye, eye + level) && near(c.forward, f))
        c.walk(right: 1, ahead: 0)
        #expect(abs(c.eye.y - 1.5) < 1e-4)
        #expect(near(c.eye - eye - level, c.pose.rotate([1, 0, 0])))
    }

    @Test func stickHasADeadZoneAndALimit() {
        #expect(OrbitCamera.walkingSpeed([0.05, 0.02]) == .zero)
        let half = OrbitCamera.walkingSpeed([0, 0.5]), full = OrbitCamera.walkingSpeed([0, 1])
        #expect(abs(full.y - 1.6) < 1e-4 && half.y > 0.3 && half.y < 0.8)
    }

    @Test func tapWalksOverTheFloorAndStopsAtWalls() {
        var c = OrbitCamera(pose: .lookAt(eye: [0, 1.5, 0], target: [0, 1, -3]))
        #expect(near(c.standpoint(for: [1, 0, -2]), [1, 1.5, -2]))
        #expect(near(c.standpoint(for: [0, 1.4, -3]), [0, 1.5, -2.2]))
        #expect(near(c.standpoint(for: [0, 1.4, -0.5]), [0, 1.5, 0])) // already there
        let f = c.forward, goal = c.standpoint(for: [1, 0, -2])
        var steps = 0
        while !c.glide(to: goal, seconds: 1 / 60), steps < 600 { steps += 1 }
        #expect(near(c.eye, goal, 0.02) && near(c.forward, f) && steps > 20 && steps < 180, "\(steps) steps")
    }

    // MARK: Cutting

    @Test func shapesKeepOrRemoveTheInside() {
        let cylinder = SplatCut(.cylinder(.init(base: [1, 0, 1], radius: 0.5, height: 2)))
        #expect(cylinder.keeps([1.3, 1, 1.3]) && !cylinder.keeps([1.4, 1, 1.4]) && !cylinder.keeps([1, 2.1, 1]) && !cylinder.keeps([1, -0.1, 1]))
        var inverse = cylinder
        inverse.keepsInside = false
        #expect(!inverse.keeps([1.3, 1, 1.3]) && inverse.keeps([1.4, 1, 1.4]))
    }

    /// What is inside the circle on the screen stays, whatever its distance.
    @Test func circleOnThePictureReachesThroughTheScene() {
        var orbit = OrbitCamera(target: [0.2, 0.5, 0], distance: 2, yaw: 0.7, pitch: 0.5)
        orbit.fieldOfView = 1
        let camera = orbit.renderCamera(width: 400, height: 800)
        let circle = SplatCut(.outline(.init(camera: camera, from: [150, 300], to: [210, 380], round: true))) // radius 100
        let square = SplatCut(.outline(.init(camera: camera, from: [300, 500], to: [100, 200], round: false)))
        var rng = SplitMix(seed: 9), inside = 0
        for _ in 0..<2000 {
            let p = SIMD3(rng.uniform(-1.5, 1.5), rng.uniform(-1, 2), rng.uniform(-1.5, 1.5))
            guard let s = SplatPicker.screen(p, camera: camera) else { continue }
            let d = s - SIMD2(150, 300), r = (d * d).sum().squareRoot()
            if abs(r - 100) > 0.1 { #expect(circle.keeps(p) == (r < 100)) }
            if min(abs(s.x - 100), abs(s.x - 300), abs(s.y - 200), abs(s.y - 500)) > 0.1 {
                #expect(square.keeps(p) == (s.x > 100 && s.x < 300 && s.y > 200 && s.y < 500))
            }
            if r < 100 { inside += 1 }
        }
        #expect(inside > 50)
        #expect(!circle.keeps(camera.position + camera.pose.rotate([0, 0, 1]))) // behind the camera
    }

    @Test func cutsAddUpAndAreMarkedFirst() {
        var cloud = GaussianCloud(count: 10, shDegree: 1)
        for i in 0..<10 { cloud.positions[i * 3] = Float(i) }
        cloud.shRest = cloud.shRest.map { _ in 0.5 }
        let right = SplatCut(.box(ClipBox(min: [2.5, -1, -1], max: [100, 1, 1]))), hole = SplatCut(.box(ClipBox(min: [4.5, -1, -1], max: [6.5, 1, 1])), keepsInside: false)
        #expect(cloud.clipped(to: nil, cuts: []) == cloud)
        let rest = cloud.clipped(to: ClipBox(min: [0, -1, -1], max: [8.5, 1, 1]), cuts: [right, hole])
        #expect((0..<rest.count).map { rest.position($0).x } == [3, 4, 7, 8])
        let marked = cloud.marked(right)
        #expect(marked.count == 10 && marked.shDC[0] > marked.shDC[1] && marked.shRest[0] == 0)
        #expect(marked.shDC[9] == cloud.shDC[9] && marked.shRest[3 * 9] == 0.5)
    }

    @Test func notesKeepCutsAndReadOldFiles() throws {
        var notes = ViewerNotes()
        let camera = OrbitCamera(target: .zero, distance: 1).renderCamera(width: 100, height: 100)
        notes.cuts = [SplatCut(.cylinder(.init(base: .zero, radius: 1, height: 2))), SplatCut(.outline(.init(camera: camera, from: [1, 2], to: [3, 4], round: true)), keepsInside: false),
                      SplatCut(.box(ClipBox(min: .zero, max: [1, 1, 1])))]
        #expect(try JSONDecoder().decode(ViewerNotes.self, from: JSONEncoder().encode(notes)) == notes)
        let old = try JSONDecoder().decode(ViewerNotes.self, from: Data(#"{"views":[],"clip":{"min":[0,0,0],"max":[1,2,3]}}"#.utf8))
        #expect(old.clip?.max == [1, 2, 3] && old.cuts.isEmpty)
    }

    // MARK: Proposal for an object

    /// A cup-like cylinder on a table, a second thing at the edge and a wall far behind.
    private func table(tilt: Float = 0) -> GaussianCloud {
        var points: [(SIMD3<Float>, SIMD3<Float>)] = [], rng = SplitMix(seed: 5) // position, normal axis
        for _ in 0..<12_000 { points.append((SIMD3(rng.uniform(-0.8, 0.8), 0.72 + rng.uniform(-0.002, 0.002), rng.uniform(-0.6, 0.6)), [0, 1, 0])) }
        for _ in 0..<8000 {
            let a = rng.uniform(0, 2 * .pi)
            points.append((SIMD3(0.12 * cos(a), rng.uniform(0.72, 1.0), 0.05 + 0.12 * sin(a)), [1, 0, 0]))
        }
        for _ in 0..<2000 { points.append((SIMD3(0.55 + rng.uniform(-0.05, 0.05), rng.uniform(0.72, 0.8), 0.4 + rng.uniform(-0.05, 0.05)), [1, 0, 0])) }
        for _ in 0..<8000 { points.append((SIMD3(rng.uniform(-2, 2), rng.uniform(0, 2.4), -2), [0, 0, 1])) }
        var cloud = GaussianCloud(count: points.count, shDegree: 0)
        for (i, (p, n)) in points.enumerated() {
            for a in 0..<3 {
                cloud.positions[i * 3 + a] = p[a]
                cloud.logScales[i * 3 + a] = n[a] > 0 ? log(0.0005) : log(0.006)
            }
            cloud.logitOpacities[i] = 3
        }
        return cloud
    }

    private func circle(around place: SIMD3<Float>, radius: Float) -> [RenderCamera] {
        (0..<60).map { i in
            let a = Float(i) / 60 * 4 * .pi, h: Float = i < 30 ? 0.25 : 0.6
            let eye = place + SIMD3(cos(a), h, sin(a)) * radius
            let aim = place + SIMD3(0.04 * sin(5 * a), 0.03 * cos(3 * a), 0.04 * cos(4 * a))
            return RenderCamera(pose: .lookAt(eye: eye, target: aim), intrinsics: TestRoom.full, near: 0.05)
        }
    }

    @Test func proposesTheObjectWithoutTheTable() throws {
        let cloud = table(), place = SIMD3<Float>(0, 0.85, 0.05)
        let found = try #require(ObjectProposal.find(in: cloud, cameras: circle(around: place, radius: 0.6)))
        #expect(abs(try #require(found.support) - 0.72) < 0.01)
        let box = found.box
        #expect(box.min.y > 0.72 && box.min.y < 0.75 && box.max.y > 0.99 && box.max.y < 1.06, "\(box)")
        #expect(box.min.x > -0.17 && box.max.x < 0.17 && box.min.x < -0.115 && box.max.x > 0.115, "\(box)")
        #expect(box.min.z > -0.12 && box.max.z < 0.22, "\(box)")
    }

    @Test func proposesNothingWithoutACommonPlace() {
        let ahead = (0..<30).map { i in
            RenderCamera(pose: .lookAt(eye: [Float(i) * 0.1, 1.5, 0], target: [Float(i) * 0.1, 1.5, -1]), intrinsics: TestRoom.full, near: 0.05)
        }
        #expect(ObjectProposal.find(in: table(), cameras: ahead) == nil)
        // Turning on the spot looks away from every common place.
        let around = TestRoom(count: 30, turns: 1).poses.map { RenderCamera(pose: $0, intrinsics: TestRoom.full, near: 0.05) }
        #expect(ObjectProposal.find(in: table(), cameras: around) == nil)
    }
}
