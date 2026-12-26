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
    /// Photos whose detail is drawn while the camera moves (E98). Starts with
    /// half of them; where even the coarsest picture is too slow, with none.
    public private(set) var photos = PhotoDetails.chosen / 2
    private var slow = 0
    private var lastFrame = 0
    /// Seconds a movement has to last before its pictures count: the first
    /// ones still tell the time of the sharp picture before, or of a training
    /// step that is just ending.
    static let settled = 0.5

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

    /// Takes in how long the latest picture took. `frame` counts the pictures,
    /// so none is taken twice; `since` is how long the camera has been moving.
    /// Never goes up again: photos coming and going would be more disturbing
    /// than none.
    public mutating func moved(seconds: Double, frame: Int, since: Double) {
        guard frame != lastFrame else { return }
        lastFrame = frame
        guard photos > 0, seconds > 0, since >= Self.settled else { return }
        slow = factor <= Self.steps.last! && seconds > 1.15 * target ? slow + 1 : 0
        if slow >= 3 { photos = 0 }
    }
}
