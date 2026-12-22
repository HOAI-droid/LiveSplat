// Resolution while the camera moves (E70): the viewer draws coarser and
// upscales (MetalFX) as long as the finger moves, and once at full size when
// it rests. Fill rate dominates inside a room, so the time follows the pixels.
// Platform independent, tested under Linux.

import Foundation

public struct MotionResolution: Hashable, Sendable {
    /// Shares of the full width and height, finest first.
    public static let steps: [Float] = [1, 0.75, 0.6, 0.5]
    /// GPU time per frame to stay below while moving (60 Hz with some room).
    public var target = 0.013
    public private(set) var factor: Float = 1

    public init() {}

    /// Chooses the share for the next frame. Finer steps need some reserve,
    /// so the picture does not flip between two of them.
    public mutating func update(secondsPerPixel: Double, fullPixels: Int) {
        guard secondsPerPixel > 0, fullPixels > 0 else { return }
        let full = secondsPerPixel * Double(fullPixels)
        func fits(_ step: Float) -> Bool {
            let time = full * Double(step * step)
            return time <= (step > factor ? 0.8 : 1) * target
        }
        factor = Self.steps.first(where: fits) ?? Self.steps.last!
    }
}
