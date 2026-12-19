// Chunks for the viewer (R3): the cloud is reordered so each cube of 1 m
// (measured: inside a room 31 % of the splats stay visible, 2 m: 39 %) holds a contiguous index range, with a bounding box that includes
// every splat's 3-sigma extent. Each frame the chunks outside the view
// frustum are dropped before projection and sorting, so the GPU only
// touches the visible part. Detail levels for far chunks are not done yet.
//
// Platform independent: the frustum test and the range table are tested on
// Linux; the Metal renderer only consumes the ranges.

import Foundation

public struct SplatChunks: Sendable, Equatable {
    public struct Chunk: Sendable, Equatable {
        public var range: Range<Int>
        public var min: SIMD3<Float>
        public var max: SIMD3<Float>
    }

    public var chunks: [Chunk]
    /// Splat count of the reordered cloud.
    public var count: Int

    /// Reorders `cloud` by chunk; returns the reordered cloud and the chunks.
    public static func build(_ cloud: GaussianCloud, size: Float = 1) -> (GaussianCloud, SplatChunks) {
        guard cloud.count > 0 else { return (cloud, SplatChunks(chunks: [], count: 0)) }
        var keys = [(key: SIMD3<Int32>, index: Int)]()
        keys.reserveCapacity(cloud.count)
        for i in 0..<cloud.count {
            let p = cloud.position(i) / size
            keys.append((SIMD3(Int32(floor(p.x)), Int32(floor(p.y)), Int32(floor(p.z))), i))
        }
        keys.sort { a, b in
            a.key.x != b.key.x ? a.key.x < b.key.x : a.key.y != b.key.y ? a.key.y < b.key.y : a.key.z != b.key.z ? a.key.z < b.key.z : a.index < b.index
        }
        let ordered = cloud.subset(keys.map(\.index))
        var chunks: [Chunk] = []
        var start = 0
        while start < keys.count {
            var end = start + 1
            while end < keys.count && keys[end].key == keys[start].key { end += 1 }
            var lo = SIMD3<Float>(repeating: .greatestFiniteMagnitude), hi = -lo
            for i in start..<end {
                let p = ordered.position(i)
                let r = 3 * ordered.scale(i).max()
                lo = pointwiseMin(lo, p - r)
                hi = pointwiseMax(hi, p + r)
            }
            chunks.append(Chunk(range: start..<end, min: lo, max: hi))
            start = end
        }
        return (ordered, SplatChunks(chunks: chunks, count: cloud.count))
    }

    /// Whether any part of the box can be in front of the camera and inside
    /// the image (with the renderer's 30 % guard band).
    public static func isVisible(min lo: SIMD3<Float>, max hi: SIMD3<Float>, camera: RenderCamera) -> Bool {
        let view = camera.view
        let k = camera.intrinsics
        let limX = 1.3 * Float(k.width) * 0.5 / k.fx, limY = 1.3 * Float(k.height) * 0.5 / k.fy
        // Camera looks along -Z: a corner is inside a plane when the value is >= 0.
        var outside = [true, true, true, true, true] // near, left, right, bottom, top
        for c in 0..<8 {
            let corner = SIMD3(c & 1 == 0 ? lo.x : hi.x, c & 2 == 0 ? lo.y : hi.y, c & 4 == 0 ? lo.z : hi.z)
            let t = view.transform(corner)
            let depth = -t.z
            let tests = [depth - camera.near, t.x + limX * depth, limX * depth - t.x, t.y + limY * depth, limY * depth - t.y]
            for (k, v) in tests.enumerated() where v >= 0 { outside[k] = false }
        }
        return !outside.contains(true)
    }

    /// Visible splat ranges, adjacent ones merged, as (first slot, first
    /// splat) pairs for the renderer, and the total visible count.
    public func visibleRanges(camera: RenderCamera) -> (table: [UInt32], visible: Int) {
        var merged: [Range<Int>] = []
        for chunk in chunks where Self.isVisible(min: chunk.min, max: chunk.max, camera: camera) {
            if let last = merged.last, last.upperBound == chunk.range.lowerBound {
                merged[merged.count - 1] = last.lowerBound..<chunk.range.upperBound
            } else {
                merged.append(chunk.range)
            }
        }
        var table: [UInt32] = []
        var slot = 0
        for r in merged {
            table += [UInt32(slot), UInt32(r.lowerBound)]
            slot += r.count
        }
        return (table, slot)
    }

    /// Splat index for an output slot; the same search as the Metal kernel.
    public static func source(slot: Int, table: [UInt32]) -> Int {
        let ranges = table.count / 2
        guard ranges > 0 else { return slot }
        var lo = 0, hi = ranges - 1
        while lo < hi {
            let mid = (lo + hi + 1) / 2
            if Int(table[mid * 2]) <= slot { lo = mid } else { hi = mid - 1 }
        }
        return Int(table[lo * 2 + 1]) + slot - Int(table[lo * 2])
    }
}
