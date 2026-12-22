// Fuses the depth maps of a scan into one surface (E75).
//
// Truncated signed distance field (Curless and Levoy 1996) in blocks of 8³
// voxels that exist only near a measured surface, and a surface net
// (Gibson 1998) that takes the mesh out of it. Runs on the CPU on all cores.

import Foundation

public struct SurfaceVolume: Sendable {
    public let voxel: Float
    /// Distance from the surface up to which the field is known (m).
    public let truncation: Float
    static let side = 8, cells = 512

    private var index: [SIMD3<Int32>: Int32] = [:]
    private(set) var blocks: [SIMD3<Int32>] = []
    /// Per voxel: distance / truncation (-1...1, positive outside) and weight.
    private var field: [SIMD2<Float>] = []
    /// Only this region is built; nil builds everything.
    private let bounds: (min: SIMD3<Float>, max: SIMD3<Float>)?

    public init(voxel: Float, truncation: Float, bounds: (min: SIMD3<Float>, max: SIMD3<Float>)? = nil) {
        self.voxel = voxel
        self.truncation = truncation
        self.bounds = bounds
    }

    public var blockCount: Int { blocks.count }
    public static let bytesPerBlock = cells * MemoryLayout<SIMD2<Float>>.stride

    /// Blocks within the truncation distance of the measured surface.
    private func touched(_ depth: DepthMap, _ k: CameraIntrinsics, _ pose: Pose) -> Set<SIMD3<Int32>> {
        let size = voxel * Float(Self.side), reach = truncation + voxel, eye = pose.translation
        let rows = chunks(depth.height)
        let step = max(1, Int(min(k.fx, k.fy) * size / 4 / 3)) // still dense enough at 3 m
        return parallelMap(rows.count) { part -> Set<SIMD3<Int32>> in
            var out = Set<SIMD3<Int32>>(), last = SIMD3<Int32>(repeating: .max)
            for y in rows[part] where y % step == 0 {
                for x in stride(from: 0, to: depth.width, by: step) {
                    let z = depth[x, y]
                    guard z > 0, z.isFinite else { continue }
                    let ray = pose.rotate(k.unproject(u: Float(x) + 0.5, v: Float(y) + 0.5, depth: 1))
                    var s = z - reach
                    while true {
                        let p = eye + ray * min(s, z + reach)
                        if bounds.map({ all(p .>= $0.min - reach) && all(p .<= $0.max + reach) }) ?? true {
                            let b = SIMD3<Int32>((p / size).rounded(.down))
                            if b != last {
                                out.insert(b)
                                last = b
                            }
                        }
                        if s >= z + reach { break }
                        s += size / 2
                    }
                }
            }
            return out
        }.reduce(into: Set()) { $0.formUnion($1) }
    }

    /// Number of blocks a set of depth maps needs, to choose the voxel size.
    public static func blocksNeeded(voxel: Float, truncation: Float, bounds: (min: SIMD3<Float>, max: SIMD3<Float>)?,
                                    maps: [(DepthMap, CameraIntrinsics, Pose)]) -> Int {
        let volume = SurfaceVolume(voxel: voxel, truncation: truncation, bounds: bounds)
        return maps.reduce(into: Set<SIMD3<Int32>>()) { $0.formUnion(volume.touched($1.0, $1.1, $1.2)) }.count
    }

    /// Adds one depth map. `weight` per pixel (0 = no measurement), or nil.
    public mutating func add(_ depth: DepthMap, weight: [Float]? = nil, intrinsics: CameraIntrinsics, cameraToWorld pose: Pose) {
        let k = intrinsics.scaled(toWidth: depth.width, height: depth.height)
        for b in touched(depth, k, pose) where index[b] == nil {
            index[b] = Int32(blocks.count)
            blocks.append(b)
        }
        field.append(contentsOf: repeatElement(SIMD2(1, 0), count: blocks.count * Self.cells - field.count))

        let slope = Self.slopes(depth, k)
        let view = pose.inverse, blocks = blocks, voxel = voxel, truncation = truncation
        let size = voxel * Float(Self.side)
        let parts = chunks(blocks.count, parts: 64)
        let dx = pose.inverse.rotate(SIMD3(voxel, 0, 0))
        let job = Fusion(depth: depth.meters, slope: slope, weight: weight, k: k, view: view, dx: dx, voxel: voxel, truncation: truncation)
        field.withUnsafeMutableBufferPointer { buffer in
            let target = SendablePointer(buffer.baseAddress!)
            parallelFor(parts.count) { part in
                for b in parts[part] { job.run(corner: SIMD3<Float>(blocks[b]) * size, into: target.pointer + b * Self.cells) }
            }
        }
    }

    /// One depth map on its way into the blocks.
    private struct Fusion: Sendable {
        let depth: [Float], slope: [SIMD3<Float>], weight: [Float]?
        let k: CameraIntrinsics, view: Pose, dx: SIMD3<Float>
        let voxel: Float, truncation: Float

        func run(corner: SIMD3<Float>, into base: UnsafeMutablePointer<SIMD2<Float>>) {
            let w = Float(k.width), h = Float(k.height), size = voxel * 8, radius = size * 0.87
            let middle = view.transform(corner + size / 2), far = -middle.z
            guard far > -radius else { return }
            if far > radius { // outside the picture?
                let u = k.fx * middle.x / far + k.cx, v = k.cy - k.fy * middle.y / far, r = 1.5 * k.fx * radius / (far - radius)
                guard u > -r, v > -r, u < w + r, v < h + r else { return }
            }
            for i in 0..<64 {
                var q = view.transform(corner + SIMD3<Float>(0, Float(i & 7), Float(i >> 3)) * voxel)
                for x in 0..<8 {
                    if let (distance, weight) = sample(q) {
                        let old = base[i * 8 + x], sum = old.y + weight
                        base[i * 8 + x] = SIMD2((old.x * old.y + min(1, distance / truncation) * weight) / sum, sum)
                    }
                    q += dx
                }
            }
        }

        /// Distance of a point (camera space) in front of the surface, and what the measurement counts.
        @inline(__always) private func sample(_ q: SIMD3<Float>) -> (Float, Float)? {
            let d = -q.z
            guard d > 0.05 else { return nil }
            let u = k.fx * q.x / d + k.cx, v = k.cy - k.fy * q.y / d
            guard u >= 0, v >= 0, u < Float(k.width), v < Float(k.height) else { return nil }
            let x = Int(u), y = Int(v), i = y * k.width + x, measured = depth[i], s = slope[i]
            guard measured > 0, s.x > 0 else { return nil }
            // Between pixels the surface follows its slope there.
            let du = u - Float(x) - 0.5, dv = v - Float(y) - 0.5
            let here = 1 / (1 / measured + du * s.y + dv * s.z), distance = (here - d) * s.x
            guard distance > -truncation else { return nil }
            var weight = s.x / (measured * measured) * (weight?[i] ?? 1)
            // Behind the surface the measurement says less and less.
            if distance < 0 { weight *= 1 + distance / truncation }
            return weight > 0 ? (distance, weight) : nil
        }
    }

    /// Per pixel: cosine between surface and line of sight, and the change of
    /// 1 / depth to the right and down. Cosine 0 = no use (edge, no neighbors).
    static func slopes(_ depth: DepthMap, _ k: CameraIntrinsics) -> [SIMD3<Float>] {
        let w = depth.width, h = depth.height, z = depth.meters
        let rows = chunks(h)
        return parallelMap(rows.count) { part -> [SIMD3<Float>] in
            var out: [SIMD3<Float>] = []
            out.reserveCapacity(rows[part].count * w)
            for y in rows[part] {
                for x in 0..<w {
                    let i = y * w + x, d = z[i]
                    guard d > 0 else {
                        out.append(.zero)
                        continue
                    }
                    // 1 / depth is linear in the picture on a plane.
                    func change(_ step: Int, _ before: Bool, _ after: Bool) -> Float? {
                        let a = before && z[i - step] > 0 ? 1 / d - 1 / z[i - step] : nil, b = after && z[i + step] > 0 ? 1 / z[i + step] - 1 / d : nil
                        guard let a else { return b }
                        guard let b else { return a }
                        return abs(a - b) * d < 0.01 ? (a + b) / 2 : abs(a) < abs(b) ? a : b
                    }
                    guard let gx = change(1, x > 0, x + 1 < w), let gy = change(w, y > 0, y + 1 < h) else {
                        out.append(.zero)
                        continue
                    }
                    // Plane n·p = 1 in camera space, p = (X, down, depth).
                    let u = Float(x) + 0.5 - k.cx, v = Float(y) + 0.5 - k.cy
                    let n = SIMD3(gx * k.fx, gy * k.fy, 1 / d - gx * u - gy * v), ray = SIMD3(u / k.fx, v / k.fy, 1)
                    let cosine = abs(dot(n, ray)) / max(1e-9, length(n) * length(ray))
                    // Distance to the plane per depth along the ray is cosine times ray length.
                    out.append(cosine < 0.1 ? .zero : SIMD3(cosine * length(ray), gx, gy))
                }
            }
            return out
        }.flatMap { $0 }
    }

    // MARK: Surface

    /// The surface as a mesh.
    public func mesh() -> TriangleMesh {
        guard !blocks.isEmpty else { return TriangleMesh() }
        let parts = chunks(blocks.count, parts: 64)
        let pieces: [Piece] = parallelMap(parts.count) { cells(parts[$0]) }
        var positions: [SIMD3<Float>] = [], vertex: [Int32] = []
        vertex.reserveCapacity(blocks.count * Self.cells)
        for p in pieces {
            let base = Int32(positions.count)
            vertex.append(contentsOf: p.vertex.map { $0 < 0 ? -1 : $0 + base })
            positions.append(contentsOf: p.positions)
        }
        let vertices = vertex, points = positions
        let faces: [[SIMD3<Int32>]] = parallelMap(parts.count) { quads(parts[$0], vertices, points) }
        return TriangleMesh(positions: positions, triangles: faces.flatMap { $0 })
    }

    private struct Piece: Sendable {
        var positions: [SIMD3<Float>] = []
        /// Vertex of each cell of the blocks of this piece, -1 = none.
        var vertex: [Int32] = []
    }

    /// The blocks at +x, +y, +z and their combinations (bit 0 = x), -1 = none.
    private func neighbors(_ b: Int, _ sign: Int32) -> [Int32] {
        (0..<8).map { c -> Int32 in
            let step = SIMD3<Int32>(Int32(c & 1), Int32(c >> 1 & 1), Int32(c >> 2 & 1)) &* sign
            return index[blocks[b] &+ step] ?? -1
        }
    }

    @inline(__always) private static func cell(_ x: Int, _ y: Int, _ z: Int) -> Int { ((z & 7) << 6) | ((y & 7) << 3) | (x & 7) }

    /// One vertex per cell that the surface passes through: the mean of its crossings.
    private func cells(_ range: Range<Int>) -> Piece {
        var out = Piece(), value = [Float](repeating: 0, count: 8)
        out.vertex = .init(repeating: -1, count: range.count * Self.cells)
        for b in range {
            let next = neighbors(b, 1), first = (b - range.lowerBound) * Self.cells
            for i in 0..<Self.cells {
                let x = i & 7, y = (i >> 3) & 7, z = i >> 6
                var inside = 0, valid = true
                for c in 0..<8 {
                    let px = x + (c & 1), py = y + ((c >> 1) & 1), pz = z + (c >> 2)
                    let block = Int(next[(px >> 3) | ((py >> 3) << 1) | ((pz >> 3) << 2)])
                    guard block >= 0 else { valid = false; break }
                    let f = field[block * Self.cells + Self.cell(px, py, pz)]
                    guard f.y > 0 else { valid = false; break }
                    value[c] = f.x
                    if f.x < 0 { inside += 1 }
                }
                guard valid, inside > 0, inside < 8 else { continue }
                out.vertex[first + i] = Int32(out.positions.count)
                let corner = blocks[b] &* 8 &+ SIMD3<Int32>(Int32(x), Int32(y), Int32(z))
                out.positions.append((SIMD3<Float>(corner) + Self.middle(value)) * voxel)
            }
        }
        return out
    }

    private static func middle(_ value: [Float]) -> SIMD3<Float> {
        var sum = SIMD3<Float>.zero, crossings: Float = 0
        for a in 0..<3 {
            for c in 0..<8 where (c >> a) & 1 == 0 {
                let p = value[c], q = value[c | (1 << a)]
                guard (p < 0) != (q < 0) else { continue }
                var at = SIMD3<Float>(Float(c & 1), Float((c >> 1) & 1), Float(c >> 2))
                at[a] = p / (p - q)
                sum += at
                crossings += 1
            }
        }
        return sum / crossings
    }

    /// One quad per voxel edge that crosses the surface, between the four cells around it.
    private func quads(_ range: Range<Int>, _ vertices: [Int32], _ points: [SIMD3<Float>]) -> [SIMD3<Int32>] {
        var out: [SIMD3<Int32>] = []
        for b in range {
            let next = neighbors(b, 1), before = neighbors(b, -1)
            /// Vertex of the cell at p, one step back along u and v if asked.
            func vertex(_ p: SIMD3<Int>, _ u: Int, _ v: Int) -> Int32 {
                var c = p, side = 0
                if u >= 0 { c[u] -= 1; if c[u] < 0 { side |= 1 << u } }
                if v >= 0 { c[v] -= 1; if c[v] < 0 { side |= 1 << v } }
                let block = Int(before[side])
                return block < 0 ? -1 : vertices[block * Self.cells + Self.cell(c.x, c.y, c.z)]
            }
            for i in 0..<Self.cells {
                let f = field[b * Self.cells + i], p = SIMD3<Int>(i & 7, (i >> 3) & 7, i >> 6)
                guard f.y > 0 else { continue }
                for a in 0..<3 {
                    var q = p
                    q[a] += 1
                    let block = q[a] == Self.side ? Int(next[1 << a]) : b
                    guard block >= 0 else { continue }
                    let g = field[block * Self.cells + Self.cell(q.x, q.y, q.z)]
                    guard g.y > 0, (f.x < 0) != (g.x < 0) else { continue }
                    let u = (a + 1) % 3, v = (a + 2) % 3
                    var k = SIMD4<Int32>(vertex(p, u, v), vertex(p, -1, v), vertex(p, -1, -1), vertex(p, u, -1))
                    guard k.min() >= 0 else { continue }
                    if f.x >= 0 { k = SIMD4(k.w, k.z, k.y, k.x) } // outside at the lower end
                    let d1 = length(points[Int(k.x)] - points[Int(k.z)]), d2 = length(points[Int(k.y)] - points[Int(k.w)])
                    if d1 <= d2 {
                        out.append(SIMD3(k.x, k.y, k.z))
                        out.append(SIMD3(k.x, k.z, k.w))
                    } else {
                        out.append(SIMD3(k.y, k.z, k.w))
                        out.append(SIMD3(k.y, k.w, k.x))
                    }
                }
            }
        }
        return out
    }
}

/// Lets parallel jobs write to separate places of one buffer.
struct SendablePointer<T>: @unchecked Sendable {
    let pointer: UnsafeMutablePointer<T>
    init(_ pointer: UnsafeMutablePointer<T>) { self.pointer = pointer }
}

/// Runs `body(i)` for 0..<count on all cores.
func parallelFor(_ count: Int, _ body: @escaping @Sendable (Int) -> Void) {
    DispatchQueue.concurrentPerform(iterations: count, execute: body)
}
