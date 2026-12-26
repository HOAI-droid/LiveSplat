// Metal renderer for Gaussian splats (M2 baseline, R3 chunk culling).
// Compiles only where Metal exists; runs on the iPhone since 22 Dec 2026. The
// CPU code in Projection.swift, RadixSort.swift and CPURasterizer.swift is
// the oracle for its results.

#if canImport(Metal)
import Foundation
import CoreGraphics
import Metal

/// GPU frame time from the command buffer timestamps, thread-safe.
public final class FrameTimer: @unchecked Sendable {
    private let lock = NSLock()
    private var samples: [Double] = []
    private var perPixel = 0.0
    private var count = 0
    private var moving: [Double] = []
    private let window: Int

    public init(window: Int = 60) { self.window = window }

    /// `moving`: drawn while the camera moved.
    public func record(seconds: Double, pixels: Int = 0, moving isMoving: Bool = false) {
        lock.lock()
        defer { lock.unlock() }
        if pixels > 0 { perPixel = seconds / Double(pixels) }
        if isMoving {
            moving.append(seconds)
            if moving.count > window { moving.removeFirst(moving.count - window) }
        }
        samples.append(seconds)
        count += 1
        if samples.count > window { samples.removeFirst(samples.count - window) }
    }

    /// GPU time of the latest frame per rendered pixel, 0 before the first.
    public var secondsPerPixel: Double {
        lock.lock()
        defer { lock.unlock() }
        return perPixel
    }

    /// GPU time of the latest frame.
    public var last: (seconds: Double, frame: Int) { lock.withLock { (samples.last ?? 0, count) } }

    /// Mean GPU time (ms) of the latest pictures drawn during a movement: they
    /// decide whether it looks smooth, a sharp picture at rest may take longer.
    public var movingMilliseconds: Double? {
        lock.withLock { moving.isEmpty ? nil : moving.reduce(0, +) / Double(moving.count) * 1000 }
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
    /// Set while the camera moves, for the time measurement only.
    public var isMoving = false
    /// What the photos show beyond the splats (E92); nil: only the splats.
    public var details: MetalPhotoDetails?
    /// Draws the splats of another renderer, with the photos on the screen, whatever its own camera is.
    private var isSharing = false
    var sharedPhotos: [PhotoDetailView] = []
    /// Shows the photos chosen for a camera at once instead of fading them in (single pictures, tests).
    var detailsAtOnce = false

    private let preprocess: any MTLComputePipelineState
    private let histogram: any MTLComputePipelineState
    private let scan: any MTLComputePipelineState
    private let scatter: any MTLComputePipelineState
    private let draw: any MTLRenderPipelineState
    private let count: any MTLRenderPipelineState
    private let heat: any MTLRenderPipelineState
    private let surface: any MTLRenderPipelineState
    private let drawWithSurface: (any MTLRenderPipelineState)?
    private let addDetail: (any MTLRenderPipelineState)?
    private var planes: (any MTLBuffer)?       // slope of every drawn splat, only with `details`
    private var surfaceTarget: (any MTLTexture)?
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

        // Photo detail reads the picture in the tile memory: Apple's GPUs only.
        guard device.supportsFamily(.apple4) else {
            drawWithSurface = nil
            addDetail = nil
            return
        }
        let both = MTLRenderPipelineDescriptor()
        both.vertexFunction = library.makeFunction(name: "splat_surface_vertex")
        both.fragmentFunction = library.makeFunction(name: "splat_surface_fragment")
        for (i, format) in [Self.colorPixelFormat, Self.depthFormat].enumerated() {
            let a = both.colorAttachments[i]!
            a.pixelFormat = format
            a.isBlendingEnabled = true
            a.rgbBlendOperation = .add
            a.alphaBlendOperation = .add
            a.sourceRGBBlendFactor = .one
            a.sourceAlphaBlendFactor = .one
            a.destinationRGBBlendFactor = .oneMinusSourceAlpha
            a.destinationAlphaBlendFactor = .oneMinusSourceAlpha
        }
        drawWithSurface = try device.makeRenderPipelineState(descriptor: both)
        let detail = MTLRenderPipelineDescriptor()
        detail.vertexFunction = library.makeFunction(name: "fullscreen_vertex")
        detail.fragmentFunction = library.makeFunction(name: "photo_detail")
        detail.colorAttachments[0]!.pixelFormat = Self.colorPixelFormat
        detail.colorAttachments[1]!.pixelFormat = Self.depthFormat
        detail.colorAttachments[1]!.writeMask = []
        addDetail = try device.makeRenderPipelineState(descriptor: detail)
    }

    /// Another renderer for the same splats and photos, to draw small pictures
    /// of them away from the main thread. It keeps what `other` holds now, and
    /// needs working memory only for the splats in its pictures.
    init(sharing other: MetalSplatRenderer) {
        device = other.device
        (preprocess, histogram, scan, scatter) = (other.preprocess, other.histogram, other.scan, other.scatter)
        (draw, count, heat, surface) = (other.draw, other.count, other.heat, other.surface)
        (drawWithSurface, addDetail) = (other.drawWithSurface, other.addDetail)
        (core, rest) = (other.core, other.rest)
        (shDegree, chunks, entrance, splatCount) = (other.shDegree, other.chunks, other.entrance, other.splatCount)
        isSharing = true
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
        let packed = prepared.packed
        core = try buffer(packed.core)
        rest = try buffer(packed.rest)
        splatBytes = packed.bytes
        let n = packed.count
        // A running training sends new splats every few seconds (E89): the
        // working memory stays while it fits.
        let room = (records?.length ?? 0) / 48
        if n > room || n < room / 2 {
            try makeWorkingMemory(records == nil || n < room ? n : n + n / 8)
        }
        shDegree = packed.shDegree
        splatCount = n
    }

    /// Gives back all memory of the splats and photos; draws nothing until the
    /// next `load`. For a view that closes: SwiftUI may hold on to it for a while.
    public func unload() {
        (core, rest, records, counters, planes, surfaceTarget, layers) = (nil, nil, nil, nil, nil, nil, nil)
        (keys, values) = ([], [])
        details = nil
        chunks = SplatChunks(chunks: [], count: 0)
        (splatCount, splatBytes, visibleCount) = (0, 0, 0)
    }

    private func makeWorkingMemory(_ size: Int) throws {
        func empty(_ length: Int) throws -> any MTLBuffer {
            guard let b = device.makeBuffer(length: max(16, length), options: .storageModePrivate) else {
                throw MetalRendererError.allocationFailed
            }
            return b
        }
        records = try empty(size * 48)
        keys = try [empty(size * 4), empty(size * 4)]
        values = try [empty(size * 4), empty(size * 4)]
        let blocks = (size + RadixSort.blockSize - 1) / RadixSort.blockSize
        counters = try empty(RadixSort.buckets * blocks * 4)
    }

    /// Encodes preprocessing, sorting and drawing. The caller presents and commits.
    public func encode(into commandBuffer: any MTLCommandBuffer, pass: MTLRenderPassDescriptor, camera: RenderCamera) {
        encode(into: commandBuffer, pass: pass, camera: camera, depth: false)
    }

    /// `depth` draws the surface instead of the colors, into a target of `depthFormat`.
    func encode(into commandBuffer: any MTLCommandBuffer, pass: MTLRenderPassDescriptor, camera: RenderCamera, depth: Bool) {
        let timer = self.timer, moving = isMoving, pixels = camera.intrinsics.width * camera.intrinsics.height
        commandBuffer.addCompletedHandler { cb in
            let t = cb.gpuEndTime - cb.gpuStartTime
            if t > 0 { timer.record(seconds: t, pixels: pixels, moving: moving) }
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
        if isSharing, n > (records?.length ?? 0) / 48 { try? makeWorkingMemory(n + n / 4) }
        guard n <= (records?.length ?? 0) / 48, n > 0, let records, let counters else {
            commandBuffer.makeRenderCommandEncoder(descriptor: pass)?.endEncoding()
            return
        }
        let v = camera.view
        let k = camera.intrinsics
        let photos = depth || overdraw || entranceTime != nil ? []
            : isSharing ? sharedPhotos : details?.views(for: camera, now: detailsAtOnce ? nil : ProcessInfo.processInfo.systemUptime) ?? []
        let detailed = !photos.isEmpty && makeDetailTargets(width: k.width, height: k.height)
        var uniforms = Uniforms(
            view: (v.c0, v.c1, v.c2, v.c3),
            intrinsics: SIMD4(k.fx, k.fy, k.cx, k.cy),
            cameraNear: SIMD4(camera.position, camera.near),
            sizes: SIMD4(UInt32(k.width), UInt32(k.height), UInt32(n), UInt32(shDegree) | (depth ? 256 : 0) | (detailed ? 512 : 0)))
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
            enc.setBuffer(detailed ? planes : values[0], offset: 0, index: 12) // not written without photo detail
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

        if detailed { return drawDetailed(into: commandBuffer, pass: pass, camera: camera, count: n, photos: photos) }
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

    /// Splats and their surface, then the detail of the photos over the whole picture.
    private func drawDetailed(into commandBuffer: any MTLCommandBuffer, pass: MTLRenderPassDescriptor, camera: RenderCamera, count n: Int,
                              photos: [PhotoDetailView]) {
        guard let details, let drawWithSurface, let addDetail else { return }
        pass.colorAttachments[1].texture = surfaceTarget
        pass.colorAttachments[1].loadAction = .clear
        pass.colorAttachments[1].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
        pass.colorAttachments[1].storeAction = .dontCare
        defer { pass.colorAttachments[1].texture = nil } // the pass belongs to the caller
        guard let enc = commandBuffer.makeRenderCommandEncoder(descriptor: pass) else { return }
        enc.setVertexBuffer(planes, offset: 0, index: 3)
        drawQuads(enc, pipeline: drawWithSurface, count: n, intrinsics: camera.intrinsics)
        enc.setRenderPipelineState(addDetail)
        var uniforms = PhotoDetailUniforms(camera: camera, photos: photos.count)
        enc.setFragmentBytes(&uniforms, length: MemoryLayout<PhotoDetailUniforms>.stride, index: 0)
        enc.setFragmentBytes(photos, length: MemoryLayout<PhotoDetailView>.stride * photos.count, index: 1)
        enc.setFragmentTexture(details.luma, index: 0)
        enc.setFragmentTexture(details.chroma, index: 1)
        enc.setFragmentTexture(details.depth, index: 2)
        enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        enc.endEncoding()
    }

    /// The memory photo detail needs besides the photos; false if there is none.
    private func makeDetailTargets(width: Int, height: Int) -> Bool {
        guard drawWithSurface != nil, let records else { return false }
        let bytes = records.length / 48 * 16
        if (planes?.length ?? 0) < bytes || (planes?.length ?? 0) > 2 * bytes { planes = device.makeBuffer(length: max(16, bytes), options: .storageModePrivate) }
        if surfaceTarget?.width != width || surfaceTarget?.height != height {
            let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: Self.depthFormat, width: width, height: height, mipmapped: false)
            d.usage = .renderTarget
            d.storageMode = .memoryless // lives in the tile memory only
            surfaceTarget = device.makeTexture(descriptor: d)
        }
        return planes != nil && surfaceTarget != nil
    }

    private func drawQuads(into commandBuffer: any MTLCommandBuffer, pass: MTLRenderPassDescriptor, pipeline: any MTLRenderPipelineState,
                           count n: Int, intrinsics k: CameraIntrinsics) {
        guard let enc = commandBuffer.makeRenderCommandEncoder(descriptor: pass) else { return }
        drawQuads(enc, pipeline: pipeline, count: n, intrinsics: k)
        enc.endEncoding()
    }

    private func drawQuads(_ enc: any MTLRenderCommandEncoder, pipeline: any MTLRenderPipelineState, count n: Int, intrinsics k: CameraIntrinsics) {
        enc.setRenderPipelineState(pipeline)
        var viewport = SIMD2<Float>(Float(k.width), Float(k.height))
        enc.setVertexBuffer(records, offset: 0, index: 0)
        enc.setVertexBuffer(values[0], offset: 0, index: 1) // 4 passes end in buffer 0
        enc.setVertexBytes(&viewport, length: MemoryLayout<SIMD2<Float>>.stride, index: 2)
        enc.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4, instanceCount: n)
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

/// What lies under a finger, for the magnifier and for points that catch on
/// the geometry (E95). Draws the splats the viewer shows, on its own queue.
public final class SplatProbe: Sendable {
    public struct Look: @unchecked Sendable { // the picture never changes
        /// nil where there is nothing.
        public var hit: GeometrySnap.Hit?
        /// The place enlarged, `hit` (or the finger) in the middle.
        public var picture: CGImage?
        /// Camera of `picture`, to draw lines over it.
        public var camera: RenderCamera
    }

    private let snapshots: SplatSnapshots

    /// Takes over what `renderer` shows at this moment.
    public init(_ renderer: MetalSplatRenderer) throws {
        snapshots = try SplatSnapshots(sharing: renderer, withPhotos: true)
    }

    /// Waits for the GPU: not for the main thread.
    /// - Parameters:
    ///   - camera: of the view, in screen points.
    ///   - magnifier: side in screen points, enlargement and pixels per point of the picture; nil without.
    public func look(at finger: SIMD2<Float>, camera: RenderCamera, previous: GeometrySnap.Hit? = nil, parameters: GeometrySnap.Parameters = .init(),
                     magnifier: (side: Float, zoom: Float, scale: Float)? = nil) throws -> Look {
        let close = GeometrySnap.closeUp(camera, around: finger), n = GeometrySnap.pixels
        let depth = try snapshots.depth(close.camera), color = try snapshots.image(close.camera)
        let brightness = (0..<(n * n)).map { GeometrySnap.brightness(SIMD3(color.rgb[3 * $0], color.rgb[3 * $0 + 1], color.rgb[3 * $0 + 2])) }
        let hit = GeometrySnap.find(depth: depth, picture: brightness, camera: close.camera, finger: close.finger,
                                    scale: GeometrySnap.side / Float(n), previous: previous, parameters: parameters)
        guard let magnifier else { return Look(hit: hit, picture: nil, camera: camera) }
        let middle = hit.flatMap { SplatPicker.screen($0.point, camera: camera) } ?? finger
        let part = GeometrySnap.closeUp(camera, around: middle, side: magnifier.side / magnifier.zoom, pixels: Int(magnifier.side * magnifier.scale))
        return Look(hit: hit, picture: try snapshots.picture(part.camera), camera: part.camera)
    }
}

/// Draws single pictures from given cameras, away from the screen (E72). Has
/// its own renderer, so the viewer keeps its content and frame times.
/// One picture at a time, from any thread.
public final class SplatSnapshots: @unchecked Sendable {
    // Renderer and target only with the lock.
    private let lock = NSLock()
    private let renderer: MetalSplatRenderer
    private let queue: any MTLCommandQueue
    private var target: (any MTLTexture)?

    public convenience init(_ cloud: GaussianCloud, device: (any MTLDevice)? = MTLCreateSystemDefaultDevice()) throws {
        try self.init(PreparedSplats(cloud), device: device)
    }

    public init(_ prepared: PreparedSplats, device: (any MTLDevice)? = MTLCreateSystemDefaultDevice()) throws {
        renderer = try MetalSplatRenderer(device: device)
        guard let queue = renderer.device.makeCommandQueue() else { throw MetalRendererError.allocationFailed }
        self.queue = queue
        try renderer.load(prepared)
    }

    /// Draws the splats `other` holds at this moment, with its memory;
    /// `withPhotos` with the photo detail on the screen as well.
    public init(sharing other: MetalSplatRenderer, withPhotos: Bool = false) throws {
        renderer = MetalSplatRenderer(sharing: other)
        if withPhotos, let details = other.details {
            renderer.details = details
            renderer.sharedPhotos = details.shown
        }
        guard let queue = renderer.device.makeCommandQueue() else { throw MetalRendererError.allocationFailed }
        self.queue = queue
    }

    /// Waits for the GPU: not for the main thread.
    public func picture(_ camera: RenderCamera) throws -> CGImage? {
        lock.lock()
        defer { lock.unlock() }
        let w = camera.intrinsics.width, h = camera.intrinsics.height, target = try draw(camera, depth: false)
        var bytes = [UInt8](repeating: 0, count: w * h * 4)
        target.getBytes(&bytes, bytesPerRow: w * 4, from: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0)
        guard let data = CGDataProvider(data: Data(bytes) as CFData), let space = CGColorSpace(name: CGColorSpace.sRGB) else { return nil }
        return CGImage(width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: w * 4, space: space,
                       bitmapInfo: CGBitmapInfo(rawValue: CGBitmapInfo.byteOrder32Little.rawValue | CGImageAlphaInfo.noneSkipFirst.rawValue),
                       provider: data, decode: nil, shouldInterpolate: true, intent: .defaultIntent)
    }

    /// Waits for the GPU: not for the main thread.
    public func image(_ camera: RenderCamera) throws -> ColorImage {
        lock.lock()
        defer { lock.unlock() }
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
        lock.lock()
        defer { lock.unlock() }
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
