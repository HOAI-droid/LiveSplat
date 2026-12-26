#if canImport(Metal)
import Foundation
import Metal
import Testing
@testable import LiveSplatCore

/// Viewer renderer against the CPU reference (macOS only; skipped without a GPU).
/// The GPU draws quads back to front, the CPU blends per pixel front to
/// back; the images agree up to 8-bit rounding and the different radius
/// cut-offs, hence the loose bounds.
@Suite struct MetalRendererTests {
    static let device = MTLCreateSystemDefaultDevice()

    func render(_ renderer: MetalSplatRenderer, camera: RenderCamera) throws -> [Float] {
        let k = camera.intrinsics
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: MetalSplatRenderer.colorPixelFormat,
                                                         width: k.width, height: k.height, mipmapped: false)
        d.usage = [.renderTarget, .shaderRead]
        d.storageMode = .shared
        let texture = try #require(renderer.device.makeTexture(descriptor: d))
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = texture
        pass.colorAttachments[0].loadAction = .clear
        pass.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)
        pass.colorAttachments[0].storeAction = .store
        let queue = try #require(renderer.device.makeCommandQueue())
        let cb = try #require(queue.makeCommandBuffer())
        renderer.encode(into: cb, pass: pass, camera: camera)
        cb.commit()
        cb.waitUntilCompleted()
        var bytes = [UInt8](repeating: 0, count: k.width * k.height * 4)
        texture.getBytes(&bytes, bytesPerRow: k.width * 4, from: MTLRegionMake2D(0, 0, k.width, k.height), mipmapLevel: 0)
        var rgb = [Float](repeating: 0, count: k.width * k.height * 3)
        for p in 0..<(k.width * k.height) { // BGRA
            rgb[p * 3] = Float(bytes[p * 4 + 2]) / 255
            rgb[p * 3 + 1] = Float(bytes[p * 4 + 1]) / 255
            rgb[p * 3 + 2] = Float(bytes[p * 4]) / 255
        }
        return rgb
    }

    /// The detail of the photos (E92) as the reference composes it, and the small
    /// pictures of a renderer that shares the splats of another one (E95).
    @Test(.enabled(if: device?.supportsFamily(.apple4) == true)) func photoDetailMatchesCPU() throws {
        let device = try #require(Self.device), cloud = MeasureTests.plane(center: [0, 0, -2], normal: [0, 0, 1], size: 4)
        let camera = PhotoDetailTests.camera(0.1), near = PhotoDetailTests.camera(0)
        let renderer = try MetalSplatRenderer(device: device)
        try renderer.load(cloud)
        renderer.detailsAtOnce = true
        let plain = try render(renderer, camera: camera), snapshots = try SplatSnapshots(sharing: renderer)
        let picture = try snapshots.image(near), surface = try snapshots.depth(near)
        #expect(abs(surface[80, 60] - 2) < 0.01)
        let shared = try snapshots.image(camera).rgb
        #expect(zip(shared, plain).allSatisfy { abs($0 - $1) < 0.02 })
        let detail = PhotoDetail(photo: PhotoDetailTests.wall(near), picture: picture, depth: surface, camera: near)
        let details = try MetalPhotoDetails(device: device, places: PhotoDetails.places(cloud), capacity: 2, width: 160, height: 120)
        #expect(details.add(detail) && details.count == 1)
        renderer.details = details
        let image = try render(renderer, camera: camera)
        let reference = PhotoDetails.compose(ColorImage(width: 160, height: 120, rgb: plain), depth: try snapshots.depth(camera), camera: camera, photos: [(detail, 1)])
        let mean = zip(image, reference.rgb).map { abs($0 - min(max($1, 0), 1)) }.reduce(0, +) / Float(image.count)
        #expect(mean < 0.01, "mean difference \(mean)")
        #expect(zip(image, plain).contains { abs($0 - $1) > 0.05 })
        details.isOn = false
        #expect(try render(renderer, camera: camera) == plain)
    }

    /// The point under a finger, and the picture for the magnifier (E95).
    @Test(.enabled(if: device != nil)) func probeFindsTheSurface() throws {
        let renderer = try MetalSplatRenderer(device: Self.device)
        try renderer.load(MeasureTests.plane(center: [0, 0, -2], normal: [0, 0, 1], size: 3))
        let look = try SplatProbe(renderer).look(at: [200, 150], camera: MeasureTests.camera, magnifier: (120, 2.5, 3))
        let hit = try #require(look.hit), expected = SIMD3<Float>(-0.48, 0.36, -2)
        #expect(hit.kind == .surface && ((hit.point - expected) * (hit.point - expected)).sum() < 1e-4, "\(hit)")
        #expect(look.picture?.width == 360 && look.camera.intrinsics.width == 360)
        // It keeps what it saw, whatever the viewer loads next.
        let probe = try SplatProbe(renderer)
        try renderer.load(MeasureTests.plane(center: [0, 0, -1], normal: [0, 0, 1], size: 3))
        let again = try #require(try probe.look(at: [200, 150], camera: MeasureTests.camera).hit)
        #expect(abs(again.point.z + 2) < 0.01)
    }

    @Test(.enabled(if: device != nil)) func matchesCPUWithAndWithoutChunks() throws {
        let cloud = SplatChunksTests.room(3000)
        var orbit = OrbitCamera(target: SIMD3(0.5, 1.2, -0.3), distance: 0.5)
        orbit.yaw = 1.2
        orbit.pitch = 0.2
        let camera = orbit.renderCamera(width: 160, height: 120)
        let reference = CPURasterizer.render(cloud, camera: camera).pixels.map { min(max($0, 0), 1) }
        let renderer = try MetalSplatRenderer(device: Self.device)
        try renderer.load(cloud)
        for cull in [false, true] {
            renderer.cullChunks = cull
            let image = try render(renderer, camera: camera)
            let diffs = zip(image, reference).map { abs($0 - $1) }
            let mean = diffs.reduce(0, +) / Float(diffs.count)
            #expect(mean < 0.02, "cull \(cull): mean difference \(mean)")
            if cull { #expect(renderer.visibleCount < cloud.count) } else { #expect(renderer.visibleCount == cloud.count) }
        }
        // Culling must not change the picture.
        renderer.cullChunks = false
        let all = try render(renderer, camera: camera)
        renderer.cullChunks = true
        let culled = try render(renderer, camera: camera)
        let changed = zip(all, culled).filter { abs($0 - $1) > 1.5 / 255 }.count
        #expect(changed == 0, "\(changed) values differ with chunk culling")
    }

    /// Falling splats (E90): nothing at first, in between as computed on the CPU, at the end the model itself.
    @Test(.enabled(if: device != nil)) func splatsFallIntoTheirPlaces() throws {
        let cloud = SplatChunksTests.room(3000)
        let camera = OrbitCamera(target: SIMD3(0.5, 1.2, -0.3), distance: 0.5, yaw: 1.2, pitch: 0.2).renderCamera(width: 160, height: 120)
        let renderer = try MetalSplatRenderer(device: Self.device)
        let prepared = PreparedSplats(cloud)
        try renderer.load(prepared)
        let still = try render(renderer, camera: camera)
        renderer.entranceTime = 0
        let nothing = try render(renderer, camera: camera)
        #expect(nothing.allSatisfy { $0 == 0 })
        renderer.entranceTime = SplatEntrance.duration
        let done = try render(renderer, camera: camera)
        #expect(done == still)
        renderer.entranceTime = 0.9
        var falling = prepared.packed.unpacked()
        for i in 0..<falling.count {
            let s = prepared.entrance.state(y: falling.position(i).y, index: i, time: 0.9)
            falling.positions[i * 3 + 1] += s.lift
            for a in 0..<3 { falling.logScales[i * 3 + a] += log(s.size) }
            let opacity = min(0.9999, max(1e-6, falling.opacity(i) * s.opacity))
            falling.logitOpacities[i] = log(opacity / (1 - opacity))
        }
        let reference = CPURasterizer.render(falling, camera: camera).pixels.map { min(max($0, 0), 1) }
        let image = try render(renderer, camera: camera)
        let diffs = zip(image, reference).map { abs($0 - $1) }
        let mean = diffs.reduce(0, +) / Float(diffs.count)
        #expect(mean < 0.02, "mean difference \(mean)")
    }

    /// Pictures from a photo's place (E72) match the CPU reference.
    @Test(.enabled(if: device != nil)) func snapshotsMatchTheCPU() throws {
        let cloud = SplatChunksTests.room(3000)
        let camera = OrbitCamera(target: SIMD3(0.5, 1.2, -0.3), distance: 0.5, yaw: 1.2, pitch: 0.2).renderCamera(width: 160, height: 120)
        let image = try SplatSnapshots(cloud, device: Self.device).image(camera)
        let reference = CPURasterizer.render(cloud, camera: camera).pixels.map { min(max($0, 0), 1) }
        let mean = zip(image.rgb, reference).reduce(0) { $0 + abs($1.0 - $1.1) } / Float(reference.count)
        #expect(mean < 0.02, "mean difference \(mean)")
    }

    /// Depth for the mesh export (E75) matches the CPU reference.
    @Test(.enabled(if: device != nil)) func splatDepthMatchesTheCPU() throws {
        let cloud = SplatChunksTests.room(3000)
        let camera = OrbitCamera(target: SIMD3(0.5, 1.2, -0.3), distance: 0.5, yaw: 1.2, pitch: 0.2).renderCamera(width: 160, height: 120)
        let snapshots = try SplatSnapshots(cloud, device: Self.device)
        _ = try snapshots.image(camera) // the target changes its format in between
        let depth = try snapshots.depth(camera), reference = CPURasterizer.depth(cloud, camera: camera)
        let same = zip(depth.meters, reference.meters).filter { (a: Float, b: Float) -> Bool in
            (a > 0) == (b > 0) && abs(a - b) <= 0.01 * b
        }.count
        #expect(same > reference.meters.count * 97 / 100, "\(same) of \(reference.meters.count)")
    }

    /// Overdraw view (E72): the empty edge has the lowest color, the middle a higher one.
    @Test(.enabled(if: device != nil)) func overdrawShowsLayers() throws {
        var cloud = GaussianCloud(count: 300, shDegree: 0)
        for i in 0..<300 {
            for a in 0..<3 { cloud.logScales[i * 3 + a] = log(0.05) }
            cloud.positions[i * 3 + 2] = Float(i) * 1e-4
            cloud.logitOpacities[i] = 0
        }
        let renderer = try MetalSplatRenderer(device: Self.device)
        try renderer.load(cloud)
        renderer.overdraw = true
        let image = try render(renderer, camera: OrbitCamera(target: .zero, distance: 1, pitch: 0).renderCamera(width: 120, height: 120))
        func color(_ x: Int, _ y: Int) -> SIMD3<Float> { SIMD3(image[(y * 120 + x) * 3], image[(y * 120 + x) * 3 + 1], image[(y * 120 + x) * 3 + 2]) }
        #expect(length(color(2, 2) - HeatScale.overdraw.color(1)) < 0.02)
        #expect(length(color(60, 60) - HeatScale.overdraw.color(300)) < 0.02)
    }
}
#endif
