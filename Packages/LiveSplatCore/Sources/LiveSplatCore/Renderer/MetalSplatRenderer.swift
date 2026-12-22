// Metal renderer for Gaussian splats (M2 baseline, R3 chunk culling).
// STATUS: written without access to a Mac; compiles only where Metal exists
// and has not run on a device yet. The CPU code in Projection.swift,
// RadixSort.swift and CPURasterizer.swift is the oracle for its results.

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

    private let preprocess: any MTLComputePipelineState
    private let histogram: any MTLComputePipelineState
    private let scan: any MTLComputePipelineState
    private let scatter: any MTLComputePipelineState
    private let draw: any MTLRenderPipelineState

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

    private struct Uniforms {
        var view: (SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>)
        var intrinsics: SIMD4<Float>
        var cameraNear: SIMD4<Float>
        var sizes: SIMD4<UInt32>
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
        guard let url = Bundle.module.url(forResource: "GaussianSplat", withExtension: "metal") else {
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
    }

    /// Chunks and packs the cloud, then uploads it (convenience; prepare
    /// large clouds off the main thread with `PreparedSplats`).
    public func load(_ cloud: GaussianCloud) throws {
        try load(PreparedSplats(cloud))
    }

    /// Uploads prepared splats (shared storage). Replaces the previous ones.
    public func load(_ prepared: PreparedSplats) throws {
        chunks = prepared.chunks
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
        records = try empty(n * 48)
        keys = try [empty(n * 4), empty(n * 4)]
        values = try [empty(n * 4), empty(n * 4)]
        let blocks = (n + RadixSort.blockSize - 1) / RadixSort.blockSize
        counters = try empty(RadixSort.buckets * blocks * 4)
        shDegree = packed.shDegree
        splatCount = n
    }

    /// Encodes preprocessing, sorting and drawing. The caller presents and commits.
    public func encode(into commandBuffer: any MTLCommandBuffer, pass: MTLRenderPassDescriptor, camera: RenderCamera) {
        let timer = self.timer, pixels = camera.intrinsics.width * camera.intrinsics.height
        commandBuffer.addCompletedHandler { cb in
            let t = cb.gpuEndTime - cb.gpuStartTime
            if t > 0 { timer.record(seconds: t, pixels: pixels) }
        }
        var table: [UInt32] = []
        var n = splatCount
        if cullChunks && chunks.chunks.count > 1 {
            (table, n) = chunks.visibleRanges(camera: camera)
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
            sizes: SIMD4(UInt32(k.width), UInt32(k.height), UInt32(n), UInt32(shDegree)))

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

        guard let enc = commandBuffer.makeRenderCommandEncoder(descriptor: pass) else { return }
        enc.setRenderPipelineState(draw)
        var viewport = SIMD2<Float>(Float(k.width), Float(k.height))
        enc.setVertexBuffer(records, offset: 0, index: 0)
        enc.setVertexBuffer(values[0], offset: 0, index: 1) // 4 passes end in buffer 0
        enc.setVertexBytes(&viewport, length: MemoryLayout<SIMD2<Float>>.stride, index: 2)
        enc.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4, instanceCount: n)
        enc.endEncoding()
    }
}
#endif
