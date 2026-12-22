// Fewer triangles for the same shape: edge collapse with quadric error
// metrics (Garland and Heckbert 1997). Instead of a queue, passes with a
// rising error limit; much faster and nearly as good.

import Foundation

struct MeshSimplifier {
    /// Error (m) that nobody notices; below it triangles always go.
    var tolerance: Float
    /// No new edge gets longer than this (m): every triangle has to fit into photos.
    var maxEdge: Float
    /// Triangles to aim for, never fewer than the tolerance leaves.
    var target: Int
    /// Error (m) that is never exceeded, whatever the target.
    var maxError: Float = .infinity

    /// Symmetric 4 x 4 matrix of a sum of squared plane distances.
    private struct Quadric {
        var a = SIMD4<Double>.zero // xx xy xz xw
        var b = SIMD4<Double>.zero // yy yz yw ww
        var c = SIMD2<Double>.zero // zz zw

        init() {}
        init(normal n: SIMD3<Double>, distance d: Double, weight w: Double = 1) {
            a = SIMD4(n.x * n.x, n.x * n.y, n.x * n.z, n.x * d) * w
            b = SIMD4(n.y * n.y, n.y * n.z, n.y * d, d * d) * w
            c = SIMD2(n.z * n.z, n.z * d) * w
        }
        static func += (l: inout Quadric, r: Quadric) {
            l.a += r.a
            l.b += r.b
            l.c += r.c
        }
        func error(_ p: SIMD3<Double>) -> Double {
            let x = p.x * p.x * a.x + 2 * p.x * p.y * a.y + 2 * p.x * p.z * a.z + 2 * p.x * a.w
            let y = p.y * p.y * b.x + 2 * p.y * p.z * b.y + 2 * p.y * b.z
            return max(0, x + y + p.z * p.z * c.x + 2 * p.z * c.y + b.w)
        }
        /// Point of the smallest error, nil if it is not well determined.
        var best: SIMD3<Double>? {
            let r0 = SIMD3(a.x, a.y, a.z), r1 = SIMD3(a.y, b.x, b.y), r2 = SIMD3(a.z, b.y, c.x), t = -SIMD3(a.w, b.z, c.y)
            func cross(_ p: SIMD3<Double>, _ q: SIMD3<Double>) -> SIMD3<Double> {
                SIMD3(p.y * q.z - p.z * q.y, p.z * q.x - p.x * q.z, p.x * q.y - p.y * q.x)
            }
            let c0 = cross(r1, r2), c1 = cross(r2, r0), c2 = cross(r0, r1), det = (r0 * c0).sum(), scale = a.x + b.x + c.x
            guard abs(det) > 1e-3 * scale * scale * scale / 27 else { return nil }
            return (c0 * t.x + c1 * t.y + c2 * t.z) / det
        }
    }

    /// `progress` may stop it by returning false; the mesh so far comes back.
    func simplify(_ mesh: TriangleMesh, progress: (Double) -> Bool = { _ in true }) -> TriangleMesh {
        guard mesh.triangles.count > 4 else { return mesh }
        // Around the middle, so doubles have digits to spare.
        let middle = mesh.positions.reduce(SIMD3<Double>.zero) { $0 + SIMD3<Double>($1) } / Double(mesh.positions.count)
        var p = mesh.positions.map { SIMD3<Double>($0) - middle }
        var faces = mesh.triangles, quadrics = [Quadric](repeating: .init(), count: p.count)
        func cross(_ a: SIMD3<Double>, _ b: SIMD3<Double>) -> SIMD3<Double> {
            SIMD3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x)
        }
        func unit(_ a: SIMD3<Double>) -> SIMD3<Double> { a / max(1e-30, (a * a).sum().squareRoot()) }
        for f in faces {
            let a = p[Int(f.x)], n = unit(cross(p[Int(f.y)] - a, p[Int(f.z)] - a)), q = Quadric(normal: n, distance: -(n * a).sum())
            for k in 0..<3 { quadrics[Int(f[k])] += q }
        }
        // The open rim keeps its line: planes across the surface along it.
        var rim = [Bool](repeating: false, count: p.count)
        var edges: [SIMD2<Int32>: Int32] = [:]
        edges.reserveCapacity(faces.count * 3 / 2)
        for (t, f) in faces.enumerated() {
            for (a, b) in [(f.x, f.y), (f.y, f.z), (f.z, f.x)] {
                let key = SIMD2(min(a, b), max(a, b))
                if edges.removeValue(forKey: key) == nil { edges[key] = Int32(t) }
            }
        }
        for (e, t) in edges {
            let f = faces[Int(t)], a = p[Int(e.x)], b = p[Int(e.y)]
            let n = cross(p[Int(f.y)] - p[Int(f.x)], p[Int(f.z)] - p[Int(f.x)]), across = unit(cross(b - a, n))
            let q = Quadric(normal: across, distance: -(across * a).sum(), weight: 4)
            for v in [e.x, e.y] {
                quadrics[Int(v)] += q
                rim[Int(v)] = true
            }
        }
        edges = [:]

        /// Where a and b meet with the smallest error.
        func meeting(_ a: Int, _ b: Int) -> (Double, SIMD3<Double>) {
            var q = quadrics[a]
            q += quadrics[b]
            if rim[a] == rim[b], let s = q.best {
                let m = (p[a] + p[b]) / 2, d = s - m, e = p[a] - p[b]
                if (d * d).sum() < (e * e).sum() { return (q.error(s), s) }
            }
            // An inner vertex moves to the rim, never the other way.
            let options = rim[a] == rim[b] ? [(p[a] + p[b]) / 2, p[a], p[b]] : [rim[a] ? p[a] : p[b]]
            return options.map { (q.error($0), $0) }.min { $0.0 < $1.0 }!
        }

        let longest = Double(maxEdge) * Double(maxEdge), smallest = Double(tolerance) * Double(tolerance)
        var limit = smallest / 256, alive = faces.count
        for pass in 0..<200 {
            guard progress(min(1, Double(pass) / 40)) else { break }
            // Triangles around each vertex.
            faces = faces.filter { $0.x >= 0 }
            alive = faces.count
            if alive <= target, limit > smallest { break }
            var start = [Int32](repeating: 0, count: p.count + 1)
            for f in faces { for k in 0..<3 { start[Int(f[k]) + 1] += 1 } }
            for i in 0..<p.count { start[i + 1] += start[i] }
            var fill = start, ring = [Int32](repeating: 0, count: faces.count * 3)
            for (t, f) in faces.enumerated() {
                for k in 0..<3 {
                    ring[Int(fill[Int(f[k])])] = Int32(t)
                    fill[Int(f[k])] += 1
                }
            }
            // Vertices whose ring changed in this pass wait for the next one.
            var touched = [Bool](repeating: false, count: p.count)
            var collapsed = 0

            /// Would moving `v` to `s` turn or squash a triangle that stays, or stretch an edge?
            func spoils(_ v: Int, _ other: Int, _ s: SIMD3<Double>) -> Bool {
                for r in Int(start[v])..<Int(start[v + 1]) {
                    let f = faces[Int(ring[r])]
                    if f.x < 0 || f.x == Int32(other) || f.y == Int32(other) || f.z == Int32(other) { continue }
                    let k = f.x == Int32(v) ? 0 : f.y == Int32(v) ? 1 : 2
                    let b = p[Int(f[(k + 1) % 3])], c = p[Int(f[(k + 2) % 3])], d1 = b - s, d2 = c - s
                    let l1 = (d1 * d1).sum(), l2 = (d2 * d2).sum(), cosine = (d1 * d2).sum() / max(1e-30, (l1 * l2).squareRoot())
                    if l1 > longest || l2 > longest || abs(cosine) > 0.995 { return true }
                    let before = unit(cross(b - p[v], c - p[v])), after = unit(cross(d1, d2))
                    if (before * after).sum() < 0.3 { return true }
                }
                return false
            }
            /// Vertices next to both ends; more than two (one at the rim) would fold the surface.
            func common(_ a: Int, _ b: Int) -> Int {
                var near: [Int32] = [], n = 0
                for r in Int(start[a])..<Int(start[a + 1]) {
                    let f = faces[Int(ring[r])]
                    guard f.x >= 0 else { continue }
                    for k in 0..<3 where Int(f[k]) != a && Int(f[k]) != b && !near.contains(f[k]) { near.append(f[k]) }
                }
                var seen: [Int32] = []
                for r in Int(start[b])..<Int(start[b + 1]) {
                    let f = faces[Int(ring[r])]
                    guard f.x >= 0 else { continue }
                    for k in 0..<3 where Int(f[k]) != a && Int(f[k]) != b && near.contains(f[k]) && !seen.contains(f[k]) {
                        seen.append(f[k])
                        n += 1
                    }
                }
                return n
            }

            for t in faces.indices {
                if alive <= target, limit > smallest { break }
                for k in 0..<3 {
                    let f = faces[t]
                    if f.x < 0 { break }
                    let a = Int(f[k]), b = Int(f[(k + 1) % 3])
                    if touched[a] || touched[b] { continue }
                    let (error, s) = meeting(a, b)
                    guard error < limit else { continue }
                    var shared = 0
                    for r in Int(start[a])..<Int(start[a + 1]) {
                        let g = faces[Int(ring[r])]
                        if g.x >= 0, g.x == Int32(b) || g.y == Int32(b) || g.z == Int32(b) { shared += 1 }
                    }
                    // Both at the rim, but the edge runs through the inside: would pinch the surface.
                    if rim[a], rim[b], shared != 1 { continue }
                    if common(a, b) != shared || spoils(a, b, s) || spoils(b, a, s) { continue }
                    p[a] = s
                    quadrics[a] += quadrics[b]
                    rim[a] = rim[a] || rim[b]
                    for r in Int(start[a])..<Int(start[a + 1]) {
                        let g = faces[Int(ring[r])]
                        if g.x >= 0 { for j in 0..<3 { touched[Int(g[j])] = true } }
                    }
                    for r in Int(start[b])..<Int(start[b + 1]) {
                        let i = Int(ring[r])
                        var g = faces[i]
                        guard g.x >= 0 else { continue }
                        for j in 0..<3 { touched[Int(g[j])] = true }
                        if g.x == Int32(a) || g.y == Int32(a) || g.z == Int32(a) {
                            faces[i] = SIMD3(repeating: -1)
                            alive -= 1
                        } else {
                            for j in 0..<3 where g[j] == Int32(b) { g[j] = Int32(a) }
                            faces[i] = g
                        }
                    }
                    collapsed += 1
                    break
                }
            }
            if limit >= smallest, alive <= target { break }
            // Nearly nothing left to do at this error: allow more.
            if collapsed < max(1, alive / 50) {
                if limit >= smallest, limit >= Double(maxError) * Double(maxError) || collapsed == 0 && limit > longest { break }
                limit *= 4
            }
        }
        let out = TriangleMesh(positions: p.map { SIMD3<Float>($0 + middle) }, triangles: faces.filter { $0.x >= 0 })
        return out.filtered { _ in true }
    }
}
