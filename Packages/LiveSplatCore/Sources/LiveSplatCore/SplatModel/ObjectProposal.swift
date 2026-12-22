// Proposal for cutting out a scanned object (E74): what almost every photo
// shows, minus the surface it stands on, connected to the middle. The result
// is an ordinary clip box, so it can be adjusted and taken back.
//
// Platform independent.

import Foundation

public struct ObjectProposal: Equatable, Sendable {
    public struct Parameters: Sendable {
        /// Share of the photos a place must be in, relative to the best seen place.
        public var share: Float = 0.7
        /// Cells per edge of the region for the connection test.
        public var cells: Float = 48
        /// Parts this many cells apart still belong together.
        public var gap = 2
        /// Loose parts this close to the middle count (share of the region's radius).
        public var core: Float = 0.45
        /// Space left around the object, relative to its size.
        public var margin: Float = 0.03
        public var minOpacity: Float = 0.3
        public init() {}
    }

    public var box: ClipBox
    /// Height of the surface the object stands on, if one was found.
    public var support: Float?

    /// nil if the photos do not circle a common place.
    public static func find(in cloud: GaussianCloud, cameras: [RenderCamera], parameters p: Parameters = .init()) -> ObjectProposal? {
        guard cameras.count >= 8, let focus = focus(of: cameras) else { return nil }
        let step = max(1, cameras.count / 120), used = stride(from: 0, to: cameras.count, by: step).map { cameras[$0] }
        let views = used.map { ($0.view, $0.intrinsics) }
        @Sendable func share(_ point: SIMD3<Float>) -> Float {
            var n = 0
            for (view, k) in views {
                let q = view.transform(point), d = -q.z
                guard d > 0.05 else { continue }
                // A little inside the frame: the object is never at the very edge.
                if abs(k.fx * q.x / d + k.cx - Float(k.width) / 2) < 0.45 * Float(k.width),
                   abs(k.cy - k.fy * q.y / d - Float(k.height) / 2) < 0.45 * Float(k.height) { n += 1 }
            }
            return Float(n) / Float(views.count)
        }
        let limit = p.share * share(focus)
        guard limit > 0.3 else { return nil }
        let part = 16_384
        let region = parallelMap((cloud.count + part - 1) / part) { chunk in
            (chunk * part..<min(cloud.count, (chunk + 1) * part)).filter { cloud.opacity($0) >= p.minOpacity && share(cloud.position($0)) >= limit }
        }.flatMap { $0 }
        guard region.count >= 50 else { return nil }

        let reach = percentile(region.map { flat(cloud.position($0) - focus) }, 0.95)
        guard reach > 0.01 else { return nil }
        let support = supportHeight(cloud, region, focus: focus, reach: reach)
        let clearance = max(0.004, 0.02 * reach)

        // Connected cells. The layer just above the support is noisy and would
        // connect the object with everything else, so it does not count.
        let layer = max(0.008, 0.06 * reach)
        let size = 2 * reach / p.cells
        var cells: [SIMD3<Int32>: [Int]] = [:]
        for i in region {
            let q = cloud.position(i)
            if let support, q.y < support + layer { continue }
            cells[SIMD3<Int32>((q / size).rounded(.down)), default: []].append(i)
        }
        // Lone splats do not bridge gaps.
        cells = cells.filter { $0.value.count >= 2 }
        let reachable = Int32(p.gap)
        var groups: [[SIMD3<Int32>]] = [], open = Set(cells.keys)
        while let seed = open.popFirst() {
            var group = [seed], next = 0
            while next < group.count {
                let c = group[next]
                next += 1
                for z in -reachable...reachable { for y in -reachable...reachable { for x in -reachable...reachable {
                    let n = c &+ SIMD3(x, y, z)
                    if open.remove(n) != nil { group.append(n) }
                } } }
            }
            groups.append(group)
        }
        // Big and close to the middle wins.
        func weight(_ group: [SIMD3<Int32>]) -> Float {
            let near = group.map { length((SIMD3<Float>($0) + 0.5) * size - focus) }.min() ?? reach
            return Float(group.count) / (1 + 25 * (near / reach) * (near / reach))
        }
        guard let main = groups.max(by: { weight($0) < weight($1) }) else { return nil }
        // Loose parts in the middle belong to it as well (thin or shiny objects
        // are seldom in one piece); a few stray cells do not.
        let parts = groups.filter { group in
            if group == main { return true }
            guard group.count >= 6 else { return false }
            let mean = group.reduce(SIMD3<Float>.zero) { $0 + (SIMD3<Float>($1) + 0.5) * size } / Float(group.count)
            return flat(mean - focus) < p.core * reach
        }
        let own = parts.joined().flatMap { cells[$0]! }
        var lo = SIMD3<Float>(), hi = lo
        for a in 0..<3 {
            let values = own.map { cloud.positions[$0 * 3 + a] }
            lo[a] = percentile(values, 0.004)
            hi[a] = percentile(values, 0.996)
        }
        let margin = p.margin * length(hi - lo) + 0.5 * size
        lo -= margin
        hi += margin
        // Down to the support, so that feet stay complete.
        if let support { lo.y = support + clearance }
        return ObjectProposal(box: ClipBox(min: lo, max: hi), support: support)
    }

    /// The point closest to all optical axes; axes that miss it by far count less.
    static func focus(of cameras: [RenderCamera]) -> SIMD3<Float>? {
        var point: SIMD3<Float>?
        for _ in 0..<6 {
            var a = [SIMD3<Double>](repeating: .zero, count: 3), b = SIMD3<Double>.zero
            for camera in cameras {
                let o = camera.position, d = normalize(camera.pose.rotate(SIMD3(0, 0, -1)))
                var w = 1.0
                if let point {
                    let r = point - o, miss = length(r - d * dot(r, d))
                    w = 1 / (0.05 + Double(miss))
                }
                for i in 0..<3 {
                    for j in 0..<3 {
                        let m = (i == j ? 1 : 0) - Double(d[i] * d[j])
                        a[i][j] += w * m
                        b[i] += w * m * Double(o[j])
                    }
                }
            }
            func det(_ x: SIMD3<Double>, _ y: SIMD3<Double>, _ z: SIMD3<Double>) -> Double {
                x.x * (y.y * z.z - y.z * z.y) - x.y * (y.x * z.z - y.z * z.x) + x.z * (y.x * z.y - y.y * z.x)
            }
            let trace = a[0].x + a[1].y + a[2].z, whole = det(a[0], a[1], a[2])
            // Nearly parallel axes: no common place.
            guard whole > 1e-4 * trace * trace * trace else { return nil }
            var solved = SIMD3<Double>.zero
            for c in 0..<3 { // Cramer; the matrix is symmetric
                var m = a
                m[c] = b
                solved[c] = det(m[0], m[1], m[2]) / whole
            }
            point = SIMD3<Float>(solved)
        }
        guard let point else { return nil }
        let ahead = cameras.filter { dot(point - $0.position, $0.pose.rotate(SIMD3(0, 0, -1))) > 0 }.count
        return ahead * 10 >= cameras.count * 7 ? point : nil
    }

    /// The level surface that also continues around the object.
    private static func supportHeight(_ cloud: GaussianCloud, _ region: [Int], focus: SIMD3<Float>, reach: Float) -> Float? {
        let bin = max(0.004, 0.015 * reach)
        var around: [Int32: Float] = [:], sectors: [Int32: Set<Int>] = [:], total: Float = 0
        for i in region {
            let q = cloud.position(i), far = flat(q - focus)
            guard far > 0.5 * reach else { continue }
            let (normal, area) = SceneAlignment.normalAndArea(cloud, i)
            total += area
            guard abs(normal.y) > 0.85, q.y < focus.y + 0.3 * reach else { continue }
            let k = Int32((q.y / bin).rounded(.down))
            around[k, default: 0] += area
            sectors[k, default: []].insert(Int((atan2(q.z - focus.z, q.x - focus.x) / .pi + 1) * 5.999))
        }
        func pair(_ k: Int32) -> Float { (around[k] ?? 0) + (around[k + 1] ?? 0) + (around[k - 1] ?? 0) }
        guard let best = around.keys.max(by: { pair($0) < pair($1) }), pair(best) > 0.08 * total,
              (sectors[best] ?? []).count >= 4 else { return nil }
        var sum: Float = 0, weight: Float = 0
        for k in (best - 1)...(best + 1) {
            let a = around[k] ?? 0
            sum += a * (Float(k) + 0.5) * bin
            weight += a
        }
        return sum / weight
    }

    private static func flat(_ v: SIMD3<Float>) -> Float { (v.x * v.x + v.z * v.z).squareRoot() }

    private static func percentile(_ values: [Float], _ share: Float) -> Float {
        guard !values.isEmpty else { return 0 }
        return values.sorted()[min(values.count - 1, Int(share * Float(values.count)))]
    }
}
