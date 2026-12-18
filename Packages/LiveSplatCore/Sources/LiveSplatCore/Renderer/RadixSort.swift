// Least-significant-digit radix sort of 32-bit keys with 32-bit payloads,
// organized exactly like the GPU version in Shaders/GaussianSplat.metal:
// per pass (8 bits) a histogram per block of 256 keys, one exclusive prefix
// sum over [digit][block], then a stable scatter in which every element
// counts the earlier elements of its block with the same digit.
// The intermediate buffers are exposed so GPU results can be compared pass
// by pass.

import Foundation

public enum RadixSort {
    public static let blockSize = 256
    public static let radixBits = 8
    public static let buckets = 1 << radixBits

    /// Histogram laid out digit-major: index = digit * blockCount + block.
    public static func histogram(_ keys: [UInt32], shift: UInt32) -> [UInt32] {
        let blocks = (keys.count + blockSize - 1) / blockSize
        var h = [UInt32](repeating: 0, count: buckets * blocks)
        for (i, key) in keys.enumerated() {
            let digit = Int((key >> shift) & UInt32(buckets - 1))
            h[digit * blocks + i / blockSize] += 1
        }
        return h
    }

    public static func exclusiveScan(_ values: [UInt32]) -> [UInt32] {
        var out = [UInt32](repeating: 0, count: values.count)
        var sum: UInt32 = 0
        for (i, v) in values.enumerated() {
            out[i] = sum
            sum += v
        }
        return out
    }

    /// One stable pass.
    public static func pass(keys: [UInt32], values: [UInt32], shift: UInt32) -> ([UInt32], [UInt32]) {
        let blocks = (keys.count + blockSize - 1) / blockSize
        let offsets = exclusiveScan(histogram(keys, shift: shift))
        var outKeys = keys, outValues = values
        var seen = [UInt32](repeating: 0, count: buckets)
        for block in 0..<blocks {
            for d in 0..<buckets { seen[d] = 0 }
            for i in (block * blockSize)..<min(keys.count, (block + 1) * blockSize) {
                let digit = Int((keys[i] >> shift) & UInt32(buckets - 1))
                let destination = Int(offsets[digit * blocks + block] + seen[digit])
                seen[digit] += 1
                outKeys[destination] = keys[i]
                outValues[destination] = values[i]
            }
        }
        return (outKeys, outValues)
    }

    /// Sorts ascending by key; equal keys keep their order.
    public static func sort(keys: [UInt32], values: [UInt32], keyBits: Int = 32) -> ([UInt32], [UInt32]) {
        precondition(keys.count == values.count)
        var k = keys, v = values
        var shift: UInt32 = 0
        while shift < UInt32(keyBits) {
            (k, v) = pass(keys: k, values: v, shift: shift)
            shift += UInt32(radixBits)
        }
        return (k, v)
    }

    /// Sort key for back-to-front drawing: larger depth -> smaller key.
    /// Positive floats order like their bit patterns.
    public static func backToFrontKey(depth: Float) -> UInt32 {
        ~max(depth, 0).bitPattern
    }

    /// Indices of the splats in back-to-front order (far first).
    public static func backToFrontOrder(depths: [Float]) -> [UInt32] {
        let keys = depths.map(backToFrontKey)
        return sort(keys: keys, values: (0..<UInt32(depths.count)).map { $0 }).1
    }
}

/// Assignment of splats to 16 x 16 pixel tiles (3DGS duplicateWithKeys and
/// identifyTileRanges): each (tile, splat) pair gets the key
/// tile << 32 | depth bits; sorted, the pairs of one tile are contiguous and
/// ordered front to back.
public struct TileBins: Sendable {
    public var tilesX: Int
    public var tilesY: Int
    /// Splat indices, grouped by tile, front to back within a tile.
    public var splats: [UInt32]
    /// Range into `splats` per tile, row-major.
    public var ranges: [Range<Int>]

    public static func build(_ projected: [ProjectedSplat?], width: Int, height: Int) -> TileBins {
        let tilesX = (width + Projection.tileSize - 1) / Projection.tileSize
        let tilesY = (height + Projection.tileSize - 1) / Projection.tileSize
        var pairs: [(key: UInt64, splat: UInt32)] = []
        for (i, p) in projected.enumerated() {
            guard let p else { continue }
            let rect = Projection.tileRect(center: p.center, radius: p.radius, tilesX: tilesX, tilesY: tilesY)
            guard rect.min.x < rect.max.x, rect.min.y < rect.max.y else { continue }
            for ty in rect.min.y..<rect.max.y {
                for tx in rect.min.x..<rect.max.x {
                    let tile = UInt64(ty * tilesX + tx)
                    pairs.append((tile << 32 | UInt64(p.depth.bitPattern), UInt32(i)))
                }
            }
        }
        // Stable sort by the 64-bit key (the GPU uses radix passes over both halves).
        pairs = pairs.enumerated().sorted { a, b in
            a.element.key != b.element.key ? a.element.key < b.element.key : a.offset < b.offset
        }.map(\.element)
        var ranges = [Range<Int>](repeating: 0..<0, count: tilesX * tilesY)
        var start = 0
        while start < pairs.count {
            let tile = Int(pairs[start].key >> 32)
            var end = start
            while end < pairs.count, Int(pairs[end].key >> 32) == tile { end += 1 }
            ranges[tile] = start..<end
            start = end
        }
        return TileBins(tilesX: tilesX, tilesY: tilesY, splats: pairs.map(\.splat), ranges: ranges)
    }
}
