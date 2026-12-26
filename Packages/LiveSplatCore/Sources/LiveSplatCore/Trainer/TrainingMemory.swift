// What the training needs in memory, so that it is known before the photos
// are loaded and not when iOS ends the app (E97, E99).
//
// Splats and working buffers come first, the photos get the rest: training on
// every other photo costs little, narrower photos would cost sharpness. What
// the plan cannot know is caught while the photos load (`isShort`).

import Foundation

enum TrainingMemory {
    /// Value and two moments (SH degree 2), statistics, screen record.
    static let held = 38 * 12 + 56
    /// Lists for sorting with their headroom. The second copy of a buffer while
    /// splats are added is smaller than what is given back for it.
    static let worked = 110
    /// Everything a splat costs while training.
    static let perSplat = held + worked
    /// Image, loss and gradient buffers.
    static let perPixel = 340
    /// LiDAR depth of one photo.
    static let perPhoto = 256 * 192 * 2
    /// Lists of the splats per tile (20 bytes each, up to a million were
    /// measured in a room), pipelines, a photo being decoded.
    static let fixed = 80 << 20
    /// Never planned for: the app ends without a warning when it is reached.
    static let reserve = 250 << 20

    /// Memory (bytes) that may still be used.
    static func free(available: UInt64 = SplatBudget.availableMemory(), used: UInt64 = MemoryFootprint.sample()?.currentBytes ?? 0) -> Int {
        min(Int(clamping: available) - reserve, Int(SplatBudget.peakCeilingBytes) - Int(clamping: used))
    }

    /// Bytes left for photos. `loaded`: what is in use now and given back
    /// before they are loaded.
    static func photos(splats: Int, pixels: Int, free: Int, loaded: Int = 0) -> Int {
        max(0, free + loaded - splats * perSplat - pixels * perPixel - fixed)
    }

    /// While the photos load: too little left for what the training adds later.
    static func isShort(splats: Int, pixels: Int, available: UInt64) -> Bool {
        Int(clamping: available) < splats * worked + pixels * perPixel + fixed + reserve / 2
    }

    /// `count` of `all` indices, evenly spread.
    static func spread(_ count: Int, of all: Int) -> [Int] {
        guard count < all else { return Array(0..<all) }
        return (0..<max(0, count)).map { ($0 * all + all / 2) / count }
    }
}

extension GaussianCloud {
    /// Memory of the arrays.
    var bytes: Int { (positions.count + logScales.count + rotations.count + logitOpacities.count + shDC.count + shRest.count) * 4 }
}
