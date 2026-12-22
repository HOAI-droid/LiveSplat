// Triangle mesh of a scan (E75) and the operations on its shape.

import Foundation

public struct TriangleMesh: Sendable, Equatable {
    /// Meters, Y up.
    public var positions: [SIMD3<Float>]
    /// Counterclockwise seen from outside.
    public var triangles: [SIMD3<Int32>]

    public init(positions: [SIMD3<Float>] = [], triangles: [SIMD3<Int32>] = []) {
        self.positions = positions
        self.triangles = triangles
    }

    @inline(__always) func corners(_ t: Int) -> (SIMD3<Float>, SIMD3<Float>, SIMD3<Float>) {
        let f = triangles[t]
        return (positions[Int(f.x)], positions[Int(f.y)], positions[Int(f.z)])
    }

    /// Normal with the length of twice the area.
    @inline(__always) func normal(_ t: Int) -> SIMD3<Float> {
        let (a, b, c) = corners(t)
        return cross(b - a, c - a)
    }

    public var area: Float { Float(triangles.indices.reduce(0.0) { $0 + Double(length(normal($1))) / 2 }) }

    /// Smooth normals, triangles weighted by their area.
    public var vertexNormals: [SIMD3<Float>] {
        var out = [SIMD3<Float>](repeating: .zero, count: positions.count)
        for t in triangles.indices {
            let n = normal(t), f = triangles[t]
            for k in 0..<3 { out[Int(f[k])] += n }
        }
        for i in out.indices {
            let l = length(out[i])
            out[i] = l > 0 ? out[i] / l : SIMD3(0, 1, 0)
        }
        return out
    }

    /// Keeps the triangles for which `keep` is true, drops unused vertices.
    public func filtered(_ keep: (Int) -> Bool) -> TriangleMesh {
        var index = [Int32](repeating: -1, count: positions.count), out = TriangleMesh()
        for t in triangles.indices where keep(t) {
            var f = triangles[t]
            for k in 0..<3 {
                let v = Int(f[k])
                if index[v] < 0 {
                    index[v] = Int32(out.positions.count)
                    out.positions.append(positions[v])
                }
                f[k] = index[v]
            }
            out.triangles.append(f)
        }
        return out
    }

    /// Part number of every triangle; parts share no vertex.
    func parts() -> (part: [Int32], count: Int) {
        var sets = DisjointSets(positions.count)
        for f in triangles {
            sets.join(f.x, f.y)
            sets.join(f.y, f.z)
        }
        var number = [Int32](repeating: -1, count: positions.count), count: Int32 = 0
        let part = triangles.map { f -> Int32 in
            let root = Int(sets.root(f.x))
            if number[root] < 0 {
                number[root] = count
                count += 1
            }
            return number[root]
        }
        return (part, Int(count))
    }

    /// Drops loose parts with less surface than `area` (m²), except the largest.
    public func withoutCrumbs(area limit: Float) -> TriangleMesh {
        let (part, count) = parts()
        guard count > 1 else { return self }
        var areas = [Float](repeating: 0, count: count)
        for t in triangles.indices { areas[Int(part[t])] += length(normal(t)) / 2 }
        let largest = areas.max() ?? 0
        return filtered { areas[Int(part[$0])] >= min(limit, largest) }
    }

    /// Open edges as closed loops of vertices, in the direction that a filling
    /// triangle needs. Edges that meet in a complicated way are left out.
    func holes() -> [[Int32]] {
        var edges = Set<SIMD2<Int32>>()
        for f in triangles {
            for (a, b) in [(f.x, f.y), (f.y, f.z), (f.z, f.x)] where edges.remove(SIMD2(b, a)) == nil { edges.insert(SIMD2(a, b)) }
        }
        var next: [Int32: Int32] = [:], broken = Set<Int32>()
        for e in edges where next.updateValue(e.x, forKey: e.y) != nil { broken.insert(e.y) }
        var out: [[Int32]] = [], done = Set<Int32>()
        for start in next.keys.sorted() where !done.contains(start) {
            var loop: [Int32] = [], at = start, closed = false
            while let to = next[at], done.insert(at).inserted, !broken.contains(at) {
                loop.append(at)
                at = to
                if at == start {
                    closed = true
                    break
                }
            }
            if closed, loop.count >= 3 { out.append(loop) }
        }
        return out
    }

    /// Closes holes up to a circumference (m) with a fan around their middle.
    public func closingHoles(upTo limit: Float) -> TriangleMesh {
        var out = self
        for loop in holes() {
            var around: Float = 0, middle = SIMD3<Float>.zero
            for (i, v) in loop.enumerated() {
                around += length(positions[Int(v)] - positions[Int(loop[(i + 1) % loop.count])])
                middle += positions[Int(v)]
            }
            guard around <= limit else { continue }
            if loop.count == 3 {
                out.triangles.append(SIMD3(loop[0], loop[1], loop[2]))
                continue
            }
            let center = Int32(out.positions.count)
            out.positions.append(middle / Float(loop.count))
            for i in loop.indices { out.triangles.append(SIMD3(loop[i], loop[(i + 1) % loop.count], center)) }
        }
        return out
    }

    /// Taubin smoothing: takes noise out without shrinking the shape.
    public func smoothed(rounds: Int) -> TriangleMesh {
        guard rounds > 0, !triangles.isEmpty else { return self }
        var out = self
        let n = positions.count
        var open = [Bool](repeating: false, count: n)
        for loop in holes() { for v in loop { open[Int(v)] = true } }
        for round in 0..<(2 * rounds) {
            var sum = [SIMD4<Float>](repeating: .zero, count: n)
            for f in triangles {
                let a = SIMD4(out.positions[Int(f.x)], 1), b = SIMD4(out.positions[Int(f.y)], 1), c = SIMD4(out.positions[Int(f.z)], 1)
                sum[Int(f.x)] += b + c
                sum[Int(f.y)] += c + a
                sum[Int(f.z)] += a + b
            }
            let factor: Float = round % 2 == 0 ? 0.5 : -0.53
            for i in 0..<n where sum[i].w > 0 && !open[i] {
                let mean = SIMD3(sum[i].x, sum[i].y, sum[i].z) / sum[i].w
                out.positions[i] += factor * (mean - out.positions[i])
            }
        }
        return out
    }
}

struct DisjointSets {
    private var parent: [Int32]
    init(_ count: Int) { parent = (0..<Int32(count)).map { $0 } }

    mutating func root(_ i: Int32) -> Int32 {
        var i = i
        while parent[Int(i)] != i {
            parent[Int(i)] = parent[Int(parent[Int(i)])]
            i = parent[Int(i)]
        }
        return i
    }

    mutating func join(_ a: Int32, _ b: Int32) {
        let x = root(a), y = root(b)
        if x != y { parent[Int(max(x, y))] = min(x, y) }
    }
}
