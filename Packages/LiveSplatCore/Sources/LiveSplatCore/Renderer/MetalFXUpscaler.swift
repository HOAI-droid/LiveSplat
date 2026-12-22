// R4: render the splats at a lower resolution and let MetalFX's spatial
// scaler bring them to the drawable size. A static scene would allow the
// temporal scaler with motion vectors from the camera alone; the spatial
// one needs no motion vectors or depth and is the first step to measure.
// STATUS: written without a Mac; off by default in the viewer until
// measured on the iPhone (GPU time with and without, image quality).

#if canImport(MetalFX) && canImport(Metal)
import Foundation
import Metal
import MetalFX

public final class MetalFXUpscaler {
    public let device: any MTLDevice
    public let inputSize: (width: Int, height: Int)
    public let outputSize: (width: Int, height: Int)
    public let factor: Float
    private let scaler: any MTLFXSpatialScaler
    private let input: any MTLTexture
    private let output: any MTLTexture

    /// Share of the output resolution that is rendered (concept: two thirds).
    public static let defaultFactor: Float = 2.0 / 3.0

    public init?(device: any MTLDevice, output: (width: Int, height: Int), factor: Float = defaultFactor,
                 format: MTLPixelFormat = MetalSplatRenderer.colorPixelFormat) {
        guard MTLFXSpatialScalerDescriptor.supportsDevice(device), output.width > 0, output.height > 0 else { return nil }
        let inputSize = (width: max(1, Int(Float(output.width) * factor)), height: max(1, Int(Float(output.height) * factor)))
        let d = MTLFXSpatialScalerDescriptor()
        d.inputWidth = inputSize.width
        d.inputHeight = inputSize.height
        d.outputWidth = output.width
        d.outputHeight = output.height
        d.colorTextureFormat = format
        d.outputTextureFormat = format
        d.colorProcessingMode = .perceptual // the renderer writes sRGB-encoded values into a unorm target
        guard let scaler = d.makeSpatialScaler(device: device) else { return nil }

        let inputDescriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: inputSize.width,
                                                                       height: inputSize.height, mipmapped: false)
        inputDescriptor.usage = scaler.colorTextureUsage.union(.renderTarget)
        inputDescriptor.storageMode = .private
        let outputDescriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: output.width,
                                                                        height: output.height, mipmapped: false)
        outputDescriptor.usage = scaler.outputTextureUsage
        outputDescriptor.storageMode = .private
        guard let input = device.makeTexture(descriptor: inputDescriptor),
              let outputTexture = device.makeTexture(descriptor: outputDescriptor) else { return nil }
        self.device = device
        self.inputSize = inputSize
        self.outputSize = output
        self.factor = factor
        self.scaler = scaler
        self.input = input
        self.output = outputTexture
    }

    /// Renders at the input size, upscales and copies into `target` (the
    /// drawable texture; its view must not be framebuffer-only).
    public func encode(into commandBuffer: any MTLCommandBuffer, renderer: MetalSplatRenderer, orbit: OrbitCamera,
                       clearColor: MTLClearColor, target: any MTLTexture) {
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = input
        pass.colorAttachments[0].loadAction = .clear
        pass.colorAttachments[0].clearColor = clearColor
        pass.colorAttachments[0].storeAction = .store
        renderer.encode(into: commandBuffer, pass: pass, camera: orbit.renderCamera(width: inputSize.width, height: inputSize.height))
        scaler.colorTexture = input
        scaler.outputTexture = output
        scaler.encode(commandBuffer: commandBuffer)
        guard let blit = commandBuffer.makeBlitCommandEncoder() else { return }
        blit.copy(from: output, sourceSlice: 0, sourceLevel: 0, sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
                  sourceSize: MTLSize(width: min(outputSize.width, target.width), height: min(outputSize.height, target.height), depth: 1),
                  to: target, destinationSlice: 0, destinationLevel: 0, destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0))
        blit.endEncoding()
    }
}
#endif
