// Metal renderer for Gaussian splats (M2 baseline, R3 chunk culling).
// Compiles only where Metal exists; runs on the iPhone since 22 Dec 2026. The
// CPU code in Projection.swift, RadixSort.swift and CPURasterizer.swift is
// the oracle for its results.

#if canImport(Metal)
import Foundation
import Metal

/// GPU frame time from the command buffer timestamps, thread-safe.
public final class FrameTimer: @unchecked Sendable {
    private let lock = NSLock()
    private var samples: [Double] = []
    private var perPixel = 0.0
    private let window: Int

    public init(window: Int = 60) { self.window = window }

    public func record(seconds: Double, pixels: Int = 0) {
        lock.lock()
        defer { lock.unlock() }
        if pixels > 0 { perPixel = seconds / Double(pixels) }
        samples.append(seconds)
        if samples.count > window { samples.removeFirst(samples.count - window) }
    }

    /// GPU time of the latest frame per rendered pixel, 0 before the first.
    public var secondsPerPixel: Double {
        lock.lock()
        defer { lock.unlock() }
        return perPixel
    }

    /// Mean GPU time per frame in milliseconds over the window.
    public var meanMilliseconds: Double {
        lock.lock()
        defer { lock.unlock() }
        return samples.isEmpty ? 0 : samples.reduce(0, +) / Double(samples.count) * 1000
    }
}

public enum MetalRendererError: Error {
    case noDevice, shaderMissing, functionMissing(String), allocationFailed
}

public final class MetalSplatRenderer {
    public static let colorPixelFormat: MTLPixelFormat = .bgra8Unorm // SH colors are already sRGB-encoded

    public let device: any MTLDevice
    public let timer = FrameTimer()
    public private(set) var splatCount = 0
    /// Splats in the visible chunks of the last frame (R3).
    public private(set) var visibleCount = 0
    /// Chunk culling (R3); off draws every splat.
    public var cullChunks = true
    /// Shows how many layers are drawn per pixel instead of the colors (E72).
    public var overdraw = false
    /// Seconds since the splats began to fall into their places (E90); nil: all are there.
    public var entranceTime: Float?

    private let preprocess: any MTLComputePipelineState
    private let histogram: any MTLComputePipelineState
    private let scan: any MTLComputePipelineState
    private let scatter: any MTLComputePipelineState
    private let draw: any MTLRenderPipelineState
    private let count: any MTLRenderPipelineState
    private let heat: any MTLRenderPipelineState
    private let surface: any MTLRenderPipelineState
    private var layers: (any MTLTexture)? // number of layers per pixel, only for `overdraw`
    static let depthFormat: MTLPixelFormat = .rgba16Float
    private static let layerFormat: MTLPixelFormat = .r16Float // exact up to 2048 layers

    private var core: (any MTLBuffer)?   // PackedSplats.core, 32 bytes per splat (R2)
    private var rest: (any MTLBuffer)?   // fp16 SH rest coefficients
    /// GPU bytes of the splat data (R2), for the memory display.
    public private(set) var splatBytes = 0
    private var records: (any MTLBuffer)?
    private var keys: [any MTLBuffer] = []
    private var values: [any MTLBuffer] = []
    private var counters: (any MTLBuffer)?
    private var shDegree = 0
    private var chunks = SplatChunks(chunks: [], count: 0)
    private var entrance = SplatEntrance(floor: 0, height: 1)

    private struct Uniforms {
        var view: (SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>)
        var intrinsics: SIMD4<Float>
        var cameraNear: SIMD4<Float>
        var sizes: SIMD4<UInt32>
        var entrance = SIMD4<Float>.zero
        var fall = SIMD4<Float>.zero
    }

    private struct SortParams {
        var count: UInt32
        var shift: UInt32
        var blockCount: UInt32
        var pad: UInt32 = 0
    }

    public init(device: (any MTLDevice)? = MTLCreateSystemDefaultDevice()) throws {
        guard let device else { throw MetalRendererError.noDevice }
        self.device = device
        guard let url = RendererResources.splatShader else {
            throw MetalRendererError.shaderMissing
        }
        let library = try device.makeLibrary(source: String(contentsOf: url, encoding: .utf8), options: nil)
        func compute(_ name: String) throws -> any MTLComputePipelineState {
            guard let f = library.makeFunction(name: name) else { throw MetalRendererError.functionMissing(name) }
            return try device.makeComputePipelineState(function: f)
        }
        preprocess = try compute("splat_preprocess")
        histogram = try compute("radix_histogram")
        scan = try compute("radix_scan")
        scatter = try compute("radix_scatter")

        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.vertexFunction = library.makeFunction(name: "splat_vertex")
        descriptor.fragmentFunction = library.makeFunction(name: "splat_fragment")
        let attachment = descriptor.colorAttachments[0]!
        attachment.pixelFormat = Self.colorPixelFormat
        attachment.isBlendingEnabled = true
        attachment.rgbBlendOperation = .add
        attachment.alphaBlendOperation = .add
        attachment.sourceRGBBlendFactor = .one
        attachment.sourceAlphaBlendFactor = .one
        attachment.destinationRGBBlendFactor = .oneMinusSourceAlpha
        attachment.destinationAlphaBlendFactor = .oneMinusSourceAlpha
        draw = try device.makeRenderPipelineState(descriptor: descriptor)

        descriptor.fragmentFunction = library.makeFunction(name: "splat_depth")
        attachment.pixelFormat = Self.depthFormat
        surface = try device.makeRenderPipelineState(descriptor: descriptor)

        descriptor.fragmentFunction = library.makeFunction(name: "splat_count")
        attachment.pixelFormat = Self.layerFormat
        attachment.destinationRGBBlendFactor = .one
        attachment.destinationAlphaBlendFactor = .one
        count = try device.makeRenderPipelineState(descriptor: descriptor)

        let screen = MTLRenderPipelineDescriptor()
        screen.vertexFunction = library.makeFunction(name: "fullscreen_vertex")
        screen.fragmentFunction = library.makeFunction(name: "overdraw_color")
        screen.colorAttachments[0]!.pixelFormat = Self.colorPixelFormat
        heat = try device.makeRenderPipelineState(descriptor: screen)
    }

    /// Chunks and packs the cloud, then uploads it (convenience; prepare
    /// large clouds off the main thread with `PreparedSplats`).
    public func load(_ cloud: GaussianCloud) throws {
        try load(PreparedSplats(cloud))
    }

    /// Uploads prepared splats (shared storage). Replaces the previous ones.
    public func load(_ prepared: PreparedSplats) throws {
        chunks = prepared.chunks
        entrance = prepared.entrance
        func buffer<T>(_ a: [T]) throws -> any MTLBuffer {
            let b = a.isEmpty
                ? device.makeBuffer(length: 16, options: .storageModeShared)
                : a.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared) }
            guard let b else { throw MetalRendererError.allocationFailed }
            return b
        }
        func empty(_ length: Int) throws -> any MTLBuffer {
            guard let b = device.makeBuffer(length: max(16, length), options: .storageModePrivate) else {
                throw MetalRendererError.allocationFailed
            }
            return b
        }
        let packed = prepared.packed
        core = try buffer(packed.core)
        rest = try buffer(packed.rest)
        splatBytes = packed.bytes
        let n = packed.count
        // A running training sends new splats every few seconds (E89): the
        // working memory stays while it fits.
        let room = (records?.length ?? 0) / 48
        if n > room || n < room / 2 {
            let size = records == nil || n < room ? n : n + n / 8
            records = try empty(size * 48)
            keys = try [empty(size * 4), empty(size * 4)]
            values = try [empty(size * 4), empty(size * 4)]
            let blocks = (size + RadixSort.blockSize - 1) / RadixSort.blockSize
            counters = try empty(RadixSort.buckets * blocks * 4)
        }
        shDegree = packed.shDegree
        splatCount = n
    }

    /// Encodes preprocessing, sorting and drawing. The caller presents and commits.
    public func encode(into commandBuffer: any MTLCommandBuffer, pass: MTLRenderPassDescriptor, camera: RenderCamera) {
        encode(into: commandBuffer, pass: pass, camera: camera, depth: false)
    }

    /// `depth` draws the surface instead of the colors, into a target of `depthFormat`.
    func encode(into commandBuffer: any MTLCommandBuffer, pass: MTLRenderPassDescriptor, camera: RenderCamera, depth: Bool) {
        let timer = self.timer, pixels = camera.intrinsics.width * camera.intrinsics.height
        commandBuffer.addCompletedHandler { cb in
            let t = cb.gpuEndTime - cb.gpuStartTime
            if t > 0 { timer.record(seconds: t, pixels: pixels) }
        }
        var table: [UInt32] = []
        var n = splatCount
        if cullChunks && chunks.chunks.count > 1 {
            (table, n) = chunks.visibleRanges(camera: camera, lift: entranceTime == nil ? 0 : entrance.drop)
            if n == splatCount { table = [] } // everything visible: identity mapping
        }
        // Small tables go inline with setBytes (limit 4 KB), larger ones in a buffer.
        var rangeBuffer: (any MTLBuffer)?
        if table.count * 4 > 4096 {
            rangeBuffer = device.makeBuffer(bytes: table, length: table.count * 4, options: .storageModeShared)
            if rangeBuffer == nil {
                table = []
                n = splatCount
            }
        }
        visibleCount = n
        guard n > 0, let records, let counters else {
            commandBuffer.makeRenderCommandEncoder(descriptor: pass)?.endEncoding()
            return
        }
        let v = camera.view
        let k = camera.intrinsics
        var uniforms = Uniforms(
            view: (v.c0, v.c1, v.c2, v.c3),
            intrinsics: SIMD4(k.fx, k.fy, k.cx, k.cy),
            cameraNear: SIMD4(camera.position, camera.near),
            sizes: SIMD4(UInt32(k.width), UInt32(k.height), UInt32(n), UInt32(shDegree) | (depth ? 256 : 0)))
        if let time = entranceTime {
            uniforms.entrance = SIMD4(time, entrance.floor, entrance.height, entrance.drop)
            uniforms.fall = SIMD4(SplatEntrance.duration - SplatEntrance.fall, SplatEntrance.fall, SplatEntrance.order, SplatEntrance.smallest)
        }

        if let enc = commandBuffer.makeComputeCommandEncoder() {
            enc.setComputePipelineState(preprocess)
            enc.setBuffer(core, offset: 0, index: 0)
            enc.setBuffer(rest, offset: 0, index: 5)
            enc.setBytes(&uniforms, length: MemoryLayout<Uniforms>.stride, index: 6)
            enc.setBuffer(records, offset: 0, index: 7)
            enc.setBuffer(keys[0], offset: 0, index: 8)
            enc.setBuffer(values[0], offset: 0, index: 9)
            var rangeCount = UInt32(table.count / 2)
            if let rangeBuffer {
                enc.setBuffer(rangeBuffer, offset: 0, index: 10)
            } else if table.isEmpty {
                enc.setBuffer(values[0], offset: 0, index: 10) // not read when rangeCount is 0
            } else {
                enc.setBytes(table, length: table.count * 4, index: 10)
            }
            enc.setBytes(&rangeCount, length: 4, index: 11)
            let w = preprocess.threadExecutionWidth
            enc.dispatchThreadgroups(MTLSize(width: (n + w - 1) / w, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: w, height: 1, depth: 1))

            let blocks = (n + RadixSort.blockSize - 1) / RadixSort.blockSize
            let groups = MTLSize(width: blocks, height: 1, depth: 1)
            let blockThreads = MTLSize(width: RadixSort.blockSize, height: 1, depth: 1)
            var total = UInt32(RadixSort.buckets * blocks)
            let scanThreads = min(1024, scan.maxTotalThreadsPerThreadgroup)
            var source = 0
            for pass in 0..<4 {
                var params = SortParams(count: UInt32(n), shift: UInt32(pass * RadixSort.radixBits), blockCount: UInt32(blocks))
                enc.setComputePipelineState(histogram)
                enc.setBuffer(keys[source], offset: 0, index: 0)
                enc.setBuffer(counters, offset: 0, index: 1)
                enc.setBytes(&params, length: MemoryLayout<SortParams>.stride, index: 2)
                enc.dispatchThreadgroups(groups, threadsPerThreadgroup: blockThreads)

                enc.setComputePipelineState(scan)
                enc.setBuffer(counters, offset: 0, index: 0)
                enc.setBytes(&total, length: 4, index: 1)
                enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: scanThreads, height: 1, depth: 1))

                enc.setComputePipelineState(scatter)
                enc.setBuffer(keys[source], offset: 0, index: 0)
                enc.setBuffer(values[source], offset: 0, index: 1)
                enc.setBuffer(keys[1 - source], offset: 0, index: 2)
                enc.setBuffer(values[1 - source], offset: 0, index: 3)
                enc.setBuffer(counters, offset: 0, index: 4)
                enc.setBytes(&params, length: MemoryLayout<SortParams>.stride, index: 5)
                enc.dispatchThreadgroups(groups, threadsPerThreadgroup: blockThreads)
                source = 1 - source
            }
            enc.endEncoding()
        }

        if depth { return drawQuads(into: commandBuffer, pass: pass, pipeline: surface, count: n, intrinsics: k) }
        guard overdraw, let layers = layerTexture(width: k.width, height: k.height) else {
            return drawQuads(into: commandBuffer, pass: pass, pipeline: draw, count: n, intrinsics: k)
        }
        let counting = MTLRenderPassDescriptor()
        counting.colorAttachments[0].texture = layers
        counting.colorAttachments[0].loadAction = .clear
        counting.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
        counting.colorAttachments[0].storeAction = .store
        drawQuads(into: commandBuffer, pass: counting, pipeline: count, count: n, intrinsics: k)
        guard let enc = commandBuffer.makeRenderCommandEncoder(descriptor: pass) else { return }
        enc.setRenderPipelineState(heat)
        enc.setFragmentTexture(layers, index: 0)
        enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        enc.endEncoding()
    }

    private func drawQuads(into commandBuffer: any MTLCommandBuffer, pass: MTLRenderPassDescriptor, pipeline: any MTLRenderPipelineState,
                           count n: Int, intrinsics k: CameraIntrinsics) {
        guard let enc = commandBuffer.makeRenderCommandEncoder(descriptor: pass) else { return }
        enc.setRenderPipelineState(pipeline)
        var viewport = SIMD2<Float>(Float(k.width), Float(k.height))
        enc.setVertexBuffer(records, offset: 0, index: 0)
        enc.setVertexBuffer(values[0], offset: 0, index: 1) // 4 passes end in buffer 0
        enc.setVertexBytes(&viewport, length: MemoryLayout<SIMD2<Float>>.stride, index: 2)
        enc.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4, instanceCount: n)
        enc.endEncoding()
    }

    private func layerTexture(width: Int, height: Int) -> (any MTLTexture)? {
        if let layers, layers.width == width, layers.height == height { return layers }
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: Self.layerFormat, width: width, height: height, mipmapped: false)
        d.usage = [.renderTarget, .shaderRead]
        d.storageMode = .private
        layers = device.makeTexture(descriptor: d)
        return layers
    }
}

/// Draws single pictures from given cameras, away from the screen (E72). Has
/// its own renderer, so the viewer keeps its content and frame times.
public final class SplatSnapshots {
    private let renderer: MetalSplatRenderer
    private let queue: any MTLCommandQueue
    private var target: (any MTLTexture)?

    public init(_ cloud: GaussianCloud, device: (any MTLDevice)? = MTLCreateSystemDefaultDevice()) throws {
        renderer = try MetalSplatRenderer(device: device)
        guard let queue = renderer.device.makeCommandQueue() else { throw MetalRendererError.allocationFailed }
        self.queue = queue
        try renderer.load(cloud)
    }

    /// Waits for the GPU: not for the main thread.
    public func image(_ camera: RenderCamera) throws -> ColorImage {
        let w = camera.intrinsics.width, h = camera.intrinsics.height
        let picture = try draw(camera, depth: false)
        var bytes = [UInt8](repeating: 0, count: w * h * 4)
        picture.getBytes(&bytes, bytesPerRow: w * 4, from: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0)
        var rgb = [Float](repeating: 0, count: w * h * 3)
        for p in 0..<(w * h) { // BGRA
            for c in 0..<3 { rgb[p * 3 + c] = Float(bytes[p * 4 + 2 - c]) / 255 }
        }
        return ColorImage(width: w, height: h, rgb: rgb)
    }

    /// Distance along the viewing axis to the surface the splats form, 0
    /// where they cover less than half (E75); as `CPURasterizer.depth`.
    public func depth(_ camera: RenderCamera) throws -> DepthMap {
        let w = camera.intrinsics.width, h = camera.intrinsics.height
        let picture = try draw(camera, depth: true)
        var values = [UInt16](repeating: 0, count: w * h * 4) // fp16
        picture.getBytes(&values, bytesPerRow: w * 8, from: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0)
        return DepthMap(width: w, height: h, meters: (0..<(w * h)).map { i in
            let inverse = floatFromHalf(values[i * 4]), opacity = floatFromHalf(values[i * 4 + 3])
            return opacity > 0.5 && inverse > 0 ? opacity / inverse : 0
        })
    }

    private func draw(_ camera: RenderCamera, depth: Bool) throws -> any MTLTexture {
        let w = camera.intrinsics.width, h = camera.intrinsics.height
        let format = depth ? MetalSplatRenderer.depthFormat : MetalSplatRenderer.colorPixelFormat
        if target?.width != w || target?.height != h || target?.pixelFormat != format {
            let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: w, height: h, mipmapped: false)
            d.usage = .renderTarget
            d.storageMode = .shared
            target = renderer.device.makeTexture(descriptor: d)
        }
        guard let target, let commands = queue.makeCommandBuffer() else { throw MetalRendererError.allocationFailed }
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = target
        pass.colorAttachments[0].loadAction = .clear
        pass.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: depth ? 0 : 1)
        pass.colorAttachments[0].storeAction = .store
        renderer.encode(into: commands, pass: pass, camera: camera, depth: depth)
        commands.commit()
        commands.waitUntilCompleted()
        if let error = commands.error { throw error }
        return target
    }
}
#endif
