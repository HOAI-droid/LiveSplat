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
}
#endif
