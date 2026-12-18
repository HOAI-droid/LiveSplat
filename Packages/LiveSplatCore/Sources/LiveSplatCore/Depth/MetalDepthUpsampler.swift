// GPU version of DepthUpsampler (M3).
// STATUS: written without access to a Mac. The macOS test
// MetalDepthUpsamplerTests compares it with the CPU reference; it has not
// run yet.
#if canImport(Metal)
import Foundation
import Metal

public final class MetalDepthUpsampler {
    public let device: any MTLDevice
    public var parameters: DepthUpsampler.Parameters
    private let pipeline: any MTLComputePipelineState
    private let queue: any MTLCommandQueue

    private struct Params {
        var lowSize: SIMD2<UInt32>
        var outSize: SIMD2<UInt32>
        var radius: Int32
        var invSpatial: Float
        var invRange: Float
        var edgeRelative: Float
        var edgeAbsolute: Float
        var minWeight: Float
        var maxDepth: Float
        var hasConfidence: UInt32
        var confidenceWeights: SIMD4<Float>
    }

    public init(device: (any MTLDevice)? = MTLCreateSystemDefaultDevice(), parameters: DepthUpsampler.Parameters = .init()) throws {
        guard let device, let queue = device.makeCommandQueue() else { throw MetalRendererError.noDevice }
        precondition(parameters.radius <= 4, "the kernel holds at most 8 x 8 samples")
        guard let url = Bundle.module.url(forResource: "DepthUpsample", withExtension: "metal") else {
            throw MetalRendererError.shaderMissing
        }
        // Same math mode as the CPU reference: fast math changes exp() enough to
        // flip the choice between nearly equal samples.
        let options = MTLCompileOptions()
        options.mathMode = .safe
        let library = try device.makeLibrary(source: String(contentsOf: url, encoding: .utf8), options: options)
        guard let function = library.makeFunction(name: "depth_upsample") else {
            throw MetalRendererError.functionMissing("depth_upsample")
        }
        self.device = device
        self.queue = queue
        self.parameters = parameters
        pipeline = try device.makeComputePipelineState(function: function)
    }

    /// Synchronous convenience for tests and the benchmark. The live path
    /// encodes into its own command buffer with `encode`.
    public func upsample(depth: DepthMap, confidence: ConfidenceMap?, guide: GrayImage) throws -> DenseDepth {
        func shared(_ bytes: UnsafeRawBufferPointer) throws -> any MTLBuffer {
            guard let b = device.makeBuffer(bytes: bytes.baseAddress!, length: max(bytes.count, 4), options: .storageModeShared) else {
                throw MetalRendererError.allocationFailed
            }
            return b
        }
        let low = try depth.meters.withUnsafeBytes(shared)
        let conf = try (confidence?.values ?? [0]).withUnsafeBytes(shared)
        let guideBuffer = try guide.values.withUnsafeBytes(shared)
        guard let out = device.makeBuffer(length: guide.width * guide.height * 4, options: .storageModeShared),
              let commandBuffer = queue.makeCommandBuffer() else { throw MetalRendererError.allocationFailed }
        encode(into: commandBuffer, lowDepth: low, confidence: confidence == nil ? nil : conf, guide: guideBuffer,
               lowSize: (depth.width, depth.height), outSize: (guide.width, guide.height), output: out)
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        let pointer = out.contents().bindMemory(to: Float.self, capacity: guide.width * guide.height)
        return DenseDepth(width: guide.width, height: guide.height,
                          meters: Array(UnsafeBufferPointer(start: pointer, count: guide.width * guide.height)),
                          sourceScale: Float(guide.width) / Float(depth.width))
    }

    public func encode(into commandBuffer: any MTLCommandBuffer, lowDepth: any MTLBuffer, confidence: (any MTLBuffer)?, guide: any MTLBuffer,
                       lowSize: (Int, Int), outSize: (Int, Int), output: any MTLBuffer) {
        let p = parameters
        var params = Params(
            lowSize: SIMD2(UInt32(lowSize.0), UInt32(lowSize.1)),
            outSize: SIMD2(UInt32(outSize.0), UInt32(outSize.1)),
            radius: Int32(p.radius),
            invSpatial: 1 / (2 * p.sigmaSpatial * p.sigmaSpatial),
            invRange: 1 / (2 * p.sigmaRange * p.sigmaRange),
            edgeRelative: p.edgeRelative,
            edgeAbsolute: p.edgeAbsolute,
            minWeight: p.minWeight,
            maxDepth: p.maxDepth.isFinite ? p.maxDepth : .greatestFiniteMagnitude,
            hasConfidence: confidence == nil ? 0 : 1,
            confidenceWeights: SIMD4(p.confidenceWeights, 0))
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return }
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(lowDepth, offset: 0, index: 0)
        encoder.setBuffer(confidence ?? lowDepth, offset: 0, index: 1)
        encoder.setBuffer(guide, offset: 0, index: 2)
        encoder.setBytes(&params, length: MemoryLayout<Params>.stride, index: 3)
        encoder.setBuffer(output, offset: 0, index: 4)
        let threads = MTLSize(width: 16, height: 16, depth: 1)
        encoder.dispatchThreadgroups(
            MTLSize(width: (outSize.0 + 15) / 16, height: (outSize.1 + 15) / 16, depth: 1),
            threadsPerThreadgroup: threads)
        encoder.endEncoding()
    }
}
#endif
