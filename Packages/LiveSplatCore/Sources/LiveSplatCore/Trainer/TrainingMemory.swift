// What the training needs in memory, so that it is known before the photos
// are loaded and not when iOS ends the app (E97).
//
// Splats and working buffers come first, the photos get the rest: training on
// every other photo costs little, narrower photos would cost sharpness.

import Foundation

enum TrainingMemory {
    /// Value and two moments (SH degree 2), statistics, screen record, lists
    /// for sorting, and one buffer twice while splats are added.
    static let perSplat = 38 * 12 + 56 + 130 + 38 * 4
    /// Image, loss and gradient buffers.
    static let perPixel = 340
    /// Lists of the splats per tile, whatever else runs in the app.
    static let fixed = 200 << 20
    /// Never planned for: the app ends without a warning when it is reached.
    static let reserve = 250 << 20

    /// Memory (bytes) that may still be used.
    static func free(available: UInt64 = SplatBudget.availableMemory(), used: UInt64 = MemoryFootprint.sample()?.currentBytes ?? 0) -> Int {
        min(Int(clamping: available) - reserve, Int(SplatBudget.peakCeilingBytes) - Int(clamping: used))
    }

    /// Bytes left for photos.
    static func photos(splats: Int, pixels: Int, free: Int) -> Int {
        max(0, free - splats * perSplat - pixels * perPixel - fixed)
    }

    /// `count` of `all` indices, evenly spread.
    static func spread(_ count: Int, of all: Int) -> [Int] {
        guard count < all else { return Array(0..<all) }
        return (0..<max(0, count)).map { ($0 * all + all / 2) / count }
    }
}
