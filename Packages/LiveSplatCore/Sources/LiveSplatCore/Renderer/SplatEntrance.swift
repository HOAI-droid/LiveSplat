// The splats of a model fall from the sky onto their places when it opens
// (E90): the lowest first, each a little later than its neighbors, small on
// the way and spreading where they land.
//
// Platform independent; `state` is the CPU mirror of splat_preprocess.

import Foundation

public struct SplatEntrance: Sendable, Equatable {
    /// Seconds until the last splat lies in its place, and one splat's fall.
    public static let duration: Float = 1.8
    static let fall: Float = 0.6
    /// Size on the way, as a share of the final one.
    static let smallest: Float = 0.3
    /// Share of the delay that depends on the height; the rest is chance.
    static let order: Float = 0.7

    /// Lower and upper end of the scene (without outliers).
    public var floor: Float
    public var height: Float
    /// How far a splat falls.
    public var drop: Float

    public init(floor: Float, height: Float) {
        self.floor = floor
        self.height = max(0.01, height)
        drop = min(3, max(0.3, height))
    }

    /// From the central 96 % of the heights.
    init(count: Int, height: (Int) -> Float) {
        let every = max(1, count / 4096)
        let y = stride(from: 0, to: count, by: every).map(height).filter(\.isFinite).sorted()
        guard let first = y.first, let last = y.last else { self.init(floor: 0, height: 1); return }
        let low = y.count > 50 ? y[y.count / 50] : first, high = y.count > 50 ? y[y.count - 1 - y.count / 50] : last
        self.init(floor: low, height: high - low)
    }

    /// 0..<1, different for neighboring splats.
    static func chance(_ index: Int) -> Float {
        var h = UInt32(truncatingIfNeeded: index) &* 2_654_435_761
        h ^= h >> 15
        h = h &* 2_246_822_519
        h ^= h >> 13
        return Float(h >> 8) / 16_777_216
    }

    /// How far above its place splat `index` is after `time` seconds, and the
    /// shares of its size and opacity.
    func state(y: Float, index: Int, time: Float) -> (lift: Float, size: Float, opacity: Float) {
        let share = min(1, max(0, (y - floor) / height))
        let delay = (Self.duration - Self.fall) * (Self.order * share + (1 - Self.order) * Self.chance(index))
        let t = min(1, max(0, (time - delay) / Self.fall))
        return (drop * (1 - t * t), Self.smallest + (1 - Self.smallest) * t * t * t, min(1, 5 * t))
    }
}
