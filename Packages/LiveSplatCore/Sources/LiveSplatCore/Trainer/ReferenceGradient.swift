// CPU reference for the GPU trainer (E64): loss and gradient of one full
// image at SH degree 0, from DifferentiableRasterizer and PhotometricLoss.
// Tests hold SceneTrainer against it; nothing trains with it.

import Foundation

enum ReferenceGradient {
    static func evaluate(_ cloud: GaussianCloud, camera: RenderCamera, photo: ColorImage, ssimWeight: Float) -> (loss: Float, gradients: CloudGradients) {
        let projected = DifferentiableRasterizer.project(cloud, camera: camera)
        let f = DifferentiableRasterizer.forward(projected, camera: camera, patch: .full(camera.intrinsics))
        let r = PhotometricLoss.evaluate(rendered: f.image, target: photo.rgb, width: photo.width, height: photo.height, ssimWeight: ssimWeight)
        var screen = DifferentiableRasterizer.ScreenGradients(count: cloud.count)
        DifferentiableRasterizer.backwardPixels(projected, forward: f, dLdImage: r.gradient, into: &screen)
        var gradients = CloudGradients(count: cloud.count)
        _ = DifferentiableRasterizer.backwardProjection(cloud, camera: camera, projected: projected, screen: screen, into: &gradients)
        return (r.loss, gradients)
    }
}

/// Deterministic generator for the order of the keyframes and new splats.
struct SplitMix64: RandomNumberGenerator, Sendable {
    var state: UInt64
    init(seed: UInt64) { state = seed }
    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
}
