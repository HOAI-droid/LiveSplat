// Makes large flat surfaces of a mesh flat (E76): walls, floors, table tops.
// Their dents are noise of LiDAR and splats, a few millimeters high.
//
//   1. small patches of the surface with their own plane
//   2. patches that continue each other grow into regions; only large, wide
//      ones without a bend count
//   3. space around such a region is pressed towards it: what is closer than its
//      noise lies flat afterwards, what stands out further stays. A wall that
//      really sags or leans keeps its long, soft course.
//   4. small low islands of noise that are left on it go as well
//
// Only positions change, the triangles stay as they are.

import Foundation

public struct PlaneFlattener: Sendable {
    public struct Parameters: Sendable {
        /// Smallest region (m²) and its smallest width (m).
        public var area: Float = 0.12
        public var width: Float = 0.22
        /// Edge of a patch; its plane is fitted over the patch and its neighbors.
        public var patch: Float = 0.04
        /// Roughness (m, rms) up to which a patch can be part of something flat.
        public var rough: Float = 0.006
        /// Dents up to `sigmas` times the roughness of the surface vanish, at least and at
        /// most this height (m); fades out up to twice of it. A clean scan keeps finer steps.
        public var sigmas: Float = 3
        public var noise: (Float, Float) = (0.0015, 0.007)
        /// Leftovers up to this size (m) and three times the noise in height vanish too.
        public var island: Float = 0.12
        /// Wider ones only if they are low on average (times the noise): dents, not a book.
        public var dent: (size: Float, height: Float) = (0.4, 1.6)
        /// Turn (degrees) and step (m) between neighboring patches of a region, and its largest turn.
        public var turn: Float = 9
        public var step: Float = 0.006
        public var spread: Float = 9
        public init() {}
    }

    public struct Report: Sendable {
        public var regions = 0
        /// Flattened surface (m²).
        public var area: Float = 0
        /// Height (m) below which dents vanished, mean over the surface.
        public var noise: Float = 0
        /// Mean tilt (degrees) of the triangles against their surface.
        public var tiltBefore: Float = 0, tiltAfter: Float = 0
        public var islands = 0
        /// Triangles that face the wrong way now and did not before.
        public var flipped = 0
    }

    public var parameters: Parameters
    public init(parameters: Parameters = .init()) { self.parameters = parameters }

    /// A flat region with the grid of its own soft course.
    struct Region: Sendable {
        var normal: SIMD3<Float>, u: SIMD3<Float>, v: SIMD3<Float>, origin: SIMD3<Float>
        var area: Float, noise: Float
        var cell: Float, columns: Int, rows: Int
        /// Height of the soft course, and how much the region reaches here (0...1).
        var height: [Float], reach: [Float]

        /// Height of the course below a point and the region's say there.
        func at(_ p: SIMD3<Float>) -> (height: Float, reach: Float) {
            let d = p - origin, x = dot(d, u) / cell - 0.5, y = dot(d, v) / cell - 0.5
            let x0 = Int(x.rounded(.down)), y0 = Int(y.rounded(.down)), fx = x - Float(x0), fy = y - Float(y0)
            guard x0 >= 0, y0 >= 0, x0 + 1 < columns, y0 + 1 < rows else { return (0, 0) }
            let i = y0 * columns + x0, w = SIMD4((1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy)
            return ((w * SIMD4(height[i], height[i + 1], height[i + columns], height[i + columns + 1])).sum(),
                    (w * SIMD4(reach[i], reach[i + 1], reach[i + columns], reach[i + columns + 1])).sum())
        }
    }

    /// Sums of a patch: weight, first and second moments, normal.
    private struct Patch {
        var weight: Double = 0
        var sum = SIMD3<Double>.zero, normal = SIMD3<Double>.zero
        var square = SIMD3<Double>.zero, mixed = SIMD3<Double>.zero // xx yy zz, xy yz zx
        static func += (a: inout Patch, b: Patch) {
            a.weight += b.weight
            a.sum += b.sum
            a.normal += b.normal
            a.square += b.square
            a.mixed += b.mixed
        }
        var middle: SIMD3<Double> { sum / weight }
        /// Mean square distance to the plane through the middle.
        func spread(_ n: SIMD3<Double>) -> Double {
            let m = middle, s = square / weight - m * m, x = mixed / weight - SIMD3(m.x * m.y, m.y * m.z, m.z * m.x)
            return max(0, (s * n * n).sum() + 2 * (x.x * n.x * n.y + x.y * n.y * n.z + x.z * n.z * n.x))
        }
        /// Normal with the smallest spread, starting from the mean normal.
        var flattest: SIMD3<Double> {
            let m = middle, s = square / weight - m * m, x = mixed / weight - SIMD3(m.x * m.y, m.y * m.z, m.z * m.x)
            // Inverse iteration on the covariance.
            let e = 1e-3 * (s.x + s.y + s.z) + 1e-12, a = s + e
            let c0 = SIMD3(a.y * a.z - x.y * x.y, x.z * x.y - x.x * a.z, x.x * x.y - a.y * x.z)
            let c1 = SIMD3(c0.y, a.x * a.z - x.z * x.z, x.x * x.z - a.x * x.y), c2 = SIMD3(c0.z, c1.z, a.x * a.y - x.x * x.x)
            var n = normal
            for _ in 0..<6 {
                n = SIMD3((c0 * n).sum(), (c1 * n).sum(), (c2 * n).sum())
                n /= max(1e-300, (n * n).sum().squareRoot())
            }
            return (n * normal).sum() < 0 ? -n : n
        }
    }

    /// Place and side, so that the two faces of a thin board stay apart.
    private static func key(_ p: SIMD3<Float>, _ n: SIMD3<Float>, _ size: Float) -> SIMD4<Int32> {
        let c = SIMD3<Int32>((p / size).rounded(.down)), a = SIMD3(abs(n.x), abs(n.y), abs(n.z))
        let axis = a.x >= a.y && a.x >= a.z ? 0 : a.y >= a.z ? 1 : 2
        return SIMD4(c, Int32(axis * 2 + (n[axis] > 0 ? 1 : 0)))
    }

    /// What the regions do to one vertex.
    private struct Move: Sendable {
        var position: SIMD3<Float>
        /// Closest region that fully reaches here, and the distance to it before.
        var region: Int32 = -1, distance: Float = .infinity
        /// Near a second surface with another direction.
        var edge = false
    }

    public func flatten(_ mesh: TriangleMesh) -> (TriangleMesh, Report) {
        let regions = regions(mesh)
        var out = mesh, report = Report()
        report.regions = regions.count
        report.area = regions.reduce(0) { $0 + $1.area }
        guard !regions.isEmpty else { return (mesh, report) }
        report.noise = regions.reduce(0) { $0 + $1.area * $1.noise } / report.area
        let normals = mesh.smoothNormals(rounds: 2), old = mesh.positions
        // Regions near a place, so that a point does not ask them all.
        let block: Float = 0.25
        var near: [SIMD3<Int32>: [Int32]] = [:]
        for (r, region) in regions.enumerated() {
            for y in 0..<region.rows { for x in 0..<region.columns where region.reach[y * region.columns + x] > 0 {
                let p = region.origin + region.u * ((Float(x) + 0.5) * region.cell) + region.v * ((Float(y) + 0.5) * region.cell)
                    + region.normal * region.height[y * region.columns + x]
                let lo = SIMD3<Int32>(((p - 0.05) / block).rounded(.down)), hi = SIMD3<Int32>(((p + 0.05) / block).rounded(.down))
                for k in lo.z...hi.z { for j in lo.y...hi.y { for i in lo.x...hi.x {
                    if near[SIMD3(i, j, k)]?.last != Int32(r) { near[SIMD3(i, j, k), default: []].append(Int32(r)) }
                }}}
            }}
        }
        let table = near, parts = chunks(old.count, parts: 64)
        let moves = parallelMap(parts.count) { part -> [Move] in
            parts[part].map { i in
                var move = Move(position: old[i])
                let p = old[i]
                guard let candidates = table[SIMD3<Int32>((p / block).rounded(.down))] else { return move }
                // Of parallel surfaces (panel and frame of a door) only the closest one counts.
                var chosen: [(index: Int32, distance: Float, reach: Float)] = []
                for r in candidates {
                    let region = regions[Int(r)]
                    guard dot(region.normal, normals[i]) > -0.3 else { continue } // the other side of a board
                    let (h, reach) = region.at(p), d = abs(dot(p - region.origin, region.normal) - h)
                    guard reach > 0, d < 3 * region.noise else { continue }
                    if let same = chosen.firstIndex(where: { dot(regions[Int($0.index)].normal, region.normal) > 0.9 }) {
                        if d < chosen[same].distance { chosen[same] = (r, d, reach) }
                    } else {
                        chosen.append((r, d, reach))
                    }
                }
                guard let first = chosen.min(by: { $0.distance < $1.distance }) else { return move }
                if first.reach > 0.99 { (move.region, move.distance) = (first.index, first.distance) }
                move.edge = chosen.count > 1
                // Several rounds, so that an edge between two surfaces ends on both.
                for _ in 0..<(chosen.count > 1 ? 3 : 1) {
                    for c in chosen {
                        let region = regions[Int(c.index)], (h, reach) = region.at(move.position)
                        let d = dot(move.position - region.origin, region.normal) - h
                        move.position -= region.normal * (reach * (d - Self.pressed(d, region.noise)))
                    }
                }
                return move
            }
        }.flatMap { $0 }
        out.positions = moves.map(\.position)

        // Islands: what still stands out, in connected pieces.
        var sets = DisjointSets(old.count)
        let free = moves.map { $0.region < 0 || $0.distance > regions[Int($0.region)].noise }
        for f in mesh.triangles {
            for (a, b) in [(f.x, f.y), (f.y, f.z)] where free[Int(a)] && free[Int(b)] { sets.join(a, b) }
            if free[Int(f.z)], free[Int(f.x)] { sets.join(f.z, f.x) }
        }
        struct Island { var region: Int32, lo: SIMD3<Float>, hi: SIMD3<Float>, height: Float = 0, count: Float = 0 }
        var islands: [Int32: Island] = [:], root = [Int32](repeating: -1, count: old.count)
        for i in old.indices where free[i] {
            root[i] = sets.root(Int32(i))
            var s = islands[root[i]] ?? Island(region: moves[i].region, lo: old[i], hi: old[i])
            if s.region != moves[i].region { s.region = -1 }
            s.lo = pointwiseMin(s.lo, old[i])
            s.hi = pointwiseMax(s.hi, old[i])
            if s.region >= 0 {
                s.height += moves[i].distance / regions[Int(s.region)].noise
                s.count += 1
            }
            islands[root[i]] = s
        }
        islands = islands.filter { _, s in
            let size = length(s.hi - s.lo)
            return s.region >= 0 && (size <= parameters.island || size <= parameters.dent.size && s.height <= parameters.dent.height * s.count)
        }
        report.islands = islands.count
        var flat = moves.indices.map { free[$0] ? Int32(-1) : moves[$0].region }
        for i in old.indices where free[i] {
            guard let s = islands[root[i]] else { continue }
            let region = regions[Int(s.region)]
            out.positions[i] -= region.normal * (dot(out.positions[i] - region.origin, region.normal) - region.at(out.positions[i]).height)
            flat[i] = s.region
        }
        for i in flat.indices where moves[i].edge { flat[i] = -1 }
        report.flipped = out.unfold(from: mesh, flat: flat) { regions[Int($0)].normal }

        // How even it became.
        var before = 0.0, after = 0.0, weight = 0.0
        for (t, f) in mesh.triangles.enumerated() {
            let r = moves[Int(f.x)].region
            guard r >= 0, moves[Int(f.y)].region == r, moves[Int(f.z)].region == r else { continue }
            let a = mesh.normal(t), b = out.normal(t), w = Double(length(a)), n = regions[Int(r)].normal
            guard w > 0, length(b) > 0 else { continue }
            before += w * Double(acos(min(1, max(-1, dot(normalize(a), n)))))
            after += w * Double(acos(min(1, max(-1, dot(normalize(b), n)))))
            weight += w
        }
        if weight > 0 { (report.tiltBefore, report.tiltAfter) = (Float(before / weight * 180 / .pi), Float(after / weight * 180 / .pi)) }
        return (out, report)
    }

    /// 0 up to `limit`, unchanged from twice of it, steady in between.
    static func pressed(_ d: Float, _ limit: Float) -> Float {
        let a = abs(d)
        return a <= limit ? 0 : a >= 2 * limit ? d : (d < 0 ? -2 : 2) * (a - limit)
    }

    // MARK: Finding regions

    func regions(_ mesh: TriangleMesh) -> [Region] {
        let q = parameters, normals = mesh.smoothNormals(rounds: 3)
        // Sums per patch, in parts on all cores.
        let parts = chunks(mesh.triangles.count, parts: 16)
        let sums = parallelMap(parts.count) { part -> [SIMD4<Int32>: Patch] in
            var out: [SIMD4<Int32>: Patch] = [:]
            for t in parts[part] {
                let (a, b, c) = mesh.corners(t), f = mesh.triangles[t], w = Double(length(cross(b - a, c - a)) / 2)
                guard w > 0 else { continue }
                let m = (a + b + c) / 3, n = normals[Int(f.x)] + normals[Int(f.y)] + normals[Int(f.z)], p = SIMD3<Double>(m)
                var patch = Patch(weight: w, sum: p * w, normal: SIMD3<Double>(normalize(n + 1e-9)) * w)
                patch.square = p * p * w
                patch.mixed = SIMD3(p.x * p.y, p.y * p.z, p.z * p.x) * w
                out[Self.key(m, n, q.patch), default: Patch()] += patch
            }
            return out
        }
        var all: [SIMD4<Int32>: Patch] = [:]
        for s in sums { for (k, v) in s { all[k, default: Patch()] += v } }
        let keys = all.keys.sorted { ($0.w, $0.z, $0.y, $0.x) < ($1.w, $1.z, $1.y, $1.x) }, patches = keys.map { all[$0]! }
        var index: [SIMD4<Int32>: Int32] = [:]
        for (i, k) in keys.enumerated() { index[k] = Int32(i) }
        let places = index

        // Every patch with its neighbors: plane, roughness.
        struct Flat: Sendable { var normal: SIMD3<Float>, middle: SIMD3<Float>, rough: Float, near: [Int32] }
        let flats = parallelMap(keys.count) { i -> Flat in
            let own = patches[i], mine = own.normal / max(1e-12, (own.normal * own.normal).sum().squareRoot())
            var sum = Patch(), near: [Int32] = []
            for z in Int32(-1)...1 { for y in Int32(-1)...1 { for x in Int32(-1)...1 { for side in Int32(0)..<6 {
                let k = keys[i]
                guard let j = places[SIMD4(k.x + x, k.y + y, k.z + z, side)] else { continue }
                let other = patches[Int(j)], l = (other.normal * other.normal).sum().squareRoot()
                guard (other.normal * mine).sum() > 0.8 * l else { continue }
                sum += other
                if Int(j) != i { near.append(j) }
            }}}}
            guard sum.weight > 0 else { return Flat(normal: SIMD3<Float>(mine), middle: SIMD3<Float>(own.middle), rough: .infinity, near: []) }
            let n = sum.flattest, m = SIMD3<Float>(own.middle)
            // Its middle on the fitted plane.
            let off = ((SIMD3<Double>(m) - sum.middle) * n).sum()
            // A flat patch and its neighbors fill about their share of the area.
            let full = sum.weight > 3 * Double(q.patch * q.patch)
            return Flat(normal: SIMD3<Float>(n), middle: m - SIMD3<Float>(n * off), rough: full ? Float(sum.spread(n).squareRoot()) : .infinity, near: near)
        }

        // Grow from the calmest patches.
        let turn = cos(q.turn * .pi / 180), spread = cos(q.spread * .pi / 180)
        var region = [Int32](repeating: -1, count: keys.count), out: [Region] = []
        for seed in keys.indices.sorted(by: { flats[$0].rough < flats[$1].rough }) where region[seed] < 0 && flats[seed].rough < q.rough {
            var members = [seed], at = 0, normal = SIMD3<Float>(patches[seed].normal), whole = patches[seed]
            region[seed] = Int32(seed)
            while at < members.count {
                let i = members[at]
                at += 1
                let mean = normalize(normal)
                for j in flats[i].near where region[Int(j)] < 0 {
                    let a = flats[i], b = flats[Int(j)], d = b.middle - a.middle
                    guard b.rough < q.rough, dot(a.normal, b.normal) > turn, dot(mean, b.normal) > spread,
                          abs(dot(d, a.normal)) < q.step, abs(dot(d, b.normal)) < q.step else { continue }
                    region[Int(j)] = Int32(seed)
                    members.append(Int(j))
                    whole += patches[Int(j)]
                    normal += b.normal * Float(patches[Int(j)].weight)
                }
            }
            guard Float(whole.weight) >= q.area, let done = finish(members.map { (patches[$0], flats[$0].middle) }, whole,
                                    rough: members.map { flats[$0].rough }.sorted()[members.count / 2]) else { continue }
            out.append(done)
        }
        return out
    }

    /// Checks width and bend, and lays out the grid.
    private func finish(_ members: [(patch: Patch, middle: SIMD3<Float>)], _ whole: Patch, rough: Float) -> Region? {
        let q = parameters, n = SIMD3<Float>(whole.flattest), origin = SIMD3<Float>(whole.middle)
        let helper: SIMD3<Float> = abs(n.y) < 0.9 ? SIMD3(0, 1, 0) : SIMD3(1, 0, 0), a = normalize(cross(helper, n)), b = cross(n, a)
        // Main directions within the plane.
        var xx: Float = 0, xy: Float = 0, yy: Float = 0, w: Float = 0
        let flat = members.map { m -> (x: Float, y: Float, z: Float, w: Float) in
            let d = m.middle - origin
            return (dot(d, a), dot(d, b), dot(d, n), Float(m.patch.weight))
        }
        for f in flat {
            xx += f.w * f.x * f.x
            xy += f.w * f.x * f.y
            yy += f.w * f.y * f.y
            w += f.w
        }
        let angle = 0.5 * atan2(2 * xy, xx - yy), u = a * cos(angle) + b * sin(angle), v = cross(n, u)
        let middle = (xx + yy) / 2 / w, half = (((xx - yy) / 2 / w) * ((xx - yy) / 2 / w) + (xy / w) * (xy / w)).squareRoot()
        // An even strip of width s has the variance s² / 12.
        guard (12 * max(0, middle - half)).squareRoot() >= q.width else { return nil }

        let turned = flat.map { f in (x: f.x * cos(angle) + f.y * sin(angle), y: -f.x * sin(angle) + f.y * cos(angle), z: f.z, w: f.w) }
        guard !bends(turned) else { return nil }

        let noise = min(q.noise.1, max(q.noise.0, q.sigmas * rough)), cell = q.patch, margin = 5 * cell
        let lo = SIMD2(turned.map(\.x).min()! - margin, turned.map(\.y).min()! - margin)
        let hi = SIMD2(turned.map(\.x).max()! + margin, turned.map(\.y).max()! + margin)
        let columns = Int(((hi.x - lo.x) / cell).rounded(.up)) + 1, rows = Int(((hi.y - lo.y) / cell).rounded(.up)) + 1
        var weight = [Float](repeating: 0, count: columns * rows), height = weight
        for t in turned {
            let i = Int((t.y - lo.y) / cell) * columns + Int((t.x - lo.x) / cell)
            weight[i] += t.w
            height[i] += t.w * t.z
        }
        // The region with small gaps closed, a bit beyond its rim: up to the next surface.
        var reach = weight.map { $0 > 0 ? Float(1) : 0 }
        for grow in [true, true, true, false] {
            let old = reach
            for y in 0..<rows { for x in 0..<columns {
                var best = old[y * columns + x]
                for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1)] where x + dx >= 0 && y + dy >= 0 && x + dx < columns && y + dy < rows {
                    let o = old[(y + dy) * columns + x + dx]
                    best = grow ? max(best, o) : min(best, o)
                }
                reach[y * columns + x] = best
            }}
        }
        // The soft course: wide mean (about 25 cm), a flat surface where it stays within the noise.
        for _ in 0..<3 {
            weight = Self.box(weight, columns, rows, 3)
            height = Self.box(height, columns, rows, 3)
        }
        for i in height.indices { height[i] = weight[i] > 1e-12 ? Self.pressed(height[i] / weight[i], noise) : 0 }
        return Region(normal: n, u: u, v: v, origin: origin + u * lo.x + v * lo.y, area: w, noise: noise, cell: cell, columns: columns, rows: rows, height: height, reach: reach)
    }

    /// Whether a curved surface explains the region much better than a plane: a column, a vault.
    private func bends(_ points: [(x: Float, y: Float, z: Float, w: Float)]) -> Bool {
        // z = c0 + c1 x + c2 y + c3 x² + c4 xy + c5 y², by normal equations.
        var m = [[Double]](repeating: [Double](repeating: 0, count: 7), count: 6), plain = 0.0, total = 0.0
        func basis(_ x: Float, _ y: Float) -> [Double] { [1, Double(x), Double(y), Double(x * x), Double(x * y), Double(y * y)] }
        for p in points {
            let f = basis(p.x, p.y), w = Double(p.w), z = Double(p.z)
            for i in 0..<6 {
                for j in 0..<6 { m[i][j] += w * f[i] * f[j] }
                m[i][6] += w * f[i] * z
            }
            plain += w * z * z
            total += w
        }
        for i in 0..<6 {
            guard let pivot = (i..<6).max(by: { abs(m[$0][i]) < abs(m[$1][i]) }), abs(m[pivot][i]) > 1e-15 else { return false }
            m.swapAt(i, pivot)
            for r in 0..<6 where r != i {
                let k = m[r][i] / m[i][i]
                for c in i..<7 { m[r][c] -= k * m[i][c] }
            }
        }
        let c = (0..<6).map { m[$0][6] / m[$0][$0] }
        let left = points.reduce(0.0) { sum, p in
            let e = Double(p.z) - zip(c, basis(p.x, p.y)).reduce(0) { $0 + $1.0 * $1.1 }
            return sum + Double(p.w) * e * e
        }
        let flat = (plain / total).squareRoot(), curved = (left / total).squareRoot()
        return flat > 0.003 && curved < 0.5 * flat
    }

    private static func box(_ v: [Float], _ columns: Int, _ rows: Int, _ half: Int) -> [Float] {
        var a = v, out = v
        for y in 0..<rows { for x in 0..<columns {
            var s: Float = 0
            for i in max(0, x - half)...min(columns - 1, x + half) { s += v[y * columns + i] }
            a[y * columns + x] = s
        }}
        for y in 0..<rows { for x in 0..<columns {
            var s: Float = 0
            for i in max(0, y - half)...min(rows - 1, y + half) { s += a[i * columns + x] }
            out[y * columns + x] = s
        }}
        return out
    }
}

extension TriangleMesh {
    /// Vertex normals, averaged with their neighbors.
    func smoothNormals(rounds: Int) -> [SIMD3<Float>] {
        var out = vertexNormals
        for _ in 0..<rounds {
            var sum = out
            for f in triangles {
                let all = out[Int(f.x)] + out[Int(f.y)] + out[Int(f.z)]
                for k in 0..<3 { sum[Int(f[k])] += all }
            }
            out = sum.map { let l = length($0); return l > 0 ? $0 / l : SIMD3(0, 1, 0) }
        }
        return out
    }

    /// Turns triangles back that flipped when their corners were moved from `old`: the
    /// corners go to the middle of their neighbors, on a surface only along it.
    /// `flat`: surface of each vertex, or -1. Returns how many remain.
    mutating func unfold(from old: TriangleMesh, flat: [Int32], normal: (Int32) -> SIMD3<Float>) -> Int {
        var left = 0, suspects = Array(triangles.indices.map { Int32($0) })
        for round in 0...20 {
            var loose = [Bool](repeating: false, count: positions.count)
            left = 0
            for t in suspects {
                let f = triangles[Int(t)], r = flat[Int(f.x)], even = r >= 0 && flat[Int(f.y)] == r && flat[Int(f.z)] == r
                let moved = SIMD3(positions[Int(f.x)] != old.positions[Int(f.x)] ? 1 : 0, positions[Int(f.y)] != old.positions[Int(f.y)] ? 1 : 0,
                                  positions[Int(f.z)] != old.positions[Int(f.z)] ? 1 : 0)
                guard moved != .zero, dot(self.normal(Int(t)), even ? normal(r) : old.normal(Int(t))) < 0 else { continue }
                left += 1
                for k in 0..<3 where moved[k] == 1 { loose[Int(f[k])] = true }
            }
            if left == 0 || round == 20 { break }
            // Only triangles around moved corners can change.
            suspects = []
            for (t, f) in triangles.enumerated() where loose[Int(f.x)] || loose[Int(f.y)] || loose[Int(f.z)] { suspects.append(Int32(t)) }
            var sum: [Int32: SIMD4<Float>] = [:]
            for t in suspects {
                let f = triangles[Int(t)]
                for k in 0..<3 where loose[Int(f[k])] {
                    sum[f[k], default: .zero] += SIMD4(positions[Int(f[(k + 1) % 3])], 1) + SIMD4(positions[Int(f[(k + 2) % 3])], 1)
                }
            }
            for (v, s) in sum {
                var d = SIMD3(s.x, s.y, s.z) / s.w - positions[Int(v)]
                if flat[Int(v)] >= 0 {
                    let n = normal(flat[Int(v)])
                    d -= n * dot(d, n)
                }
                positions[Int(v)] += d
            }
        }
        return left
    }
}
