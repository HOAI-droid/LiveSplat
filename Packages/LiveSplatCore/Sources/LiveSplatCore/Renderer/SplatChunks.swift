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
        let (order, ranges) = order(count: cloud.count, size: size, position: cloud.position)
        let ordered = cloud.subset(order.map(Int.init))
        return (ordered, SplatChunks(ranges: ranges, position: ordered.position, reach: { 3 * ordered.scale($0).max() }))
    }

    /// Bounding boxes around the splats of each range with their reach.
    init(ranges: [Range<Int>], position: (Int) -> SIMD3<Float>, reach: (Int) -> Float) {
        chunks = ranges.map { range in
            var lo = SIMD3<Float>(repeating: .greatestFiniteMagnitude), hi = -lo
            for i in range {
                let p = position(i), r = reach(i)
                lo = pointwiseMin(lo, p - r)
                hi = pointwiseMax(hi, p + r)
            }
            return Chunk(range: range, min: lo, max: hi)
        }
        count = ranges.last?.upperBound ?? 0
    }

    init(chunks: [Chunk], count: Int) {
        self.chunks = chunks
        self.count = count
    }

    /// Splats cube by cube (by x, y, z), in their old order inside a cube,
    /// and the range of each cube. A counting sort: a running training packs
    /// its splats every few seconds (E89).
    static func order(count n: Int, size: Float = 1, position: (Int) -> SIMD3<Float>) -> (order: [UInt32], ranges: [Range<Int>]) {
        guard n > 0 else { return ([], []) }
        var ids: [SIMD3<Int32>: Int32] = [:], cells: [SIMD3<Int32>] = [], counts: [Int] = []
        var last: (cell: SIMD3<Int32>, id: Int32)?
        var of = [Int32](repeating: 0, count: n)
        for i in 0..<n {
            let p = position(i) / size
            // Far outside (or not a number): the outermost cube instead of a crash.
            func whole(_ v: Float) -> Int32 { v.isNaN ? 0 : Int32(min(1e6, max(-1e6, floor(v)))) }
            let cell = SIMD3(whole(p.x), whole(p.y), whole(p.z))
            if last?.cell != cell {
                if let id = ids[cell] { last = (cell, id) } else {
                    last = (cell, Int32(cells.count))
                    ids[cell] = last!.id
                    cells.append(cell)
                    counts.append(0)
                }
            }
            of[i] = last!.id
            counts[Int(last!.id)] += 1
        }
        let sorted = cells.indices.sorted { i, j in
            let a = cells[i], b = cells[j]
            return a.x != b.x ? a.x < b.x : a.y != b.y ? a.y < b.y : a.z < b.z
        }
        var next = [Int](repeating: 0, count: cells.count), ranges: [Range<Int>] = [], start = 0
        for c in sorted {
            next[c] = start
            ranges.append(start..<start + counts[c])
            start += counts[c]
        }
        var order = [UInt32](repeating: 0, count: n)
        for i in 0..<n {
            order[next[Int(of[i])]] = UInt32(i)
            next[Int(of[i])] += 1
        }
        return (order, ranges)
    }

    /// Whether any part of the box can be in front of the camera and inside
    /// the image (with the renderer's 30 % guard band).
    public static func isVisible(min lo: SIMD3<Float>, max hi: SIMD3<Float>, camera: RenderCamera) -> Bool {
        let view = camera.view
        let k = camera.intrinsics
        let limX = k.guardSlope.x, limY = k.guardSlope.y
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
    /// splat) pairs for the renderer, and the total visible count. Splats may
    /// be up to `lift` above their places.
    public func visibleRanges(camera: RenderCamera, lift: Float = 0) -> (table: [UInt32], visible: Int) {
        var merged: [Range<Int>] = []
        for chunk in chunks where Self.isVisible(min: chunk.min, max: chunk.max + SIMD3(0, lift, 0), camera: camera) {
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
