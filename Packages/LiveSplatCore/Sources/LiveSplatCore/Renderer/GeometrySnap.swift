// Measuring points that sit on the geometry (E95): what lies under a finger,
// a surface, an edge or a corner, and where exactly.
//
// A small picture of the depth around the finger is taken apart into planes.
// In 1 / depth every plane is linear in the picture, so it is found and
// fitted with sums over pixels. Where two planes meet is an edge, where one
// ends in front of something farther away too, and where two edges of a
// plane cross is a corner. The place comes from the fitted planes, not from
// single splats: these are rounded and noisy right where one wants to measure.
// The picture is sharper than the depth: a straight line in it moves an edge
// to where it is seen, and also is an edge where the depth shows none, like
// the gap around a door.
//
// Platform independent, tested under Linux.

import Foundation

public enum GeometrySnap {
    public enum Kind: String, Codable, Sendable { case surface, edge, corner }

    public struct Hit: Equatable, Sendable {
        public var kind: Kind
        /// World position on the geometry.
        public var point: SIMD3<Float>
        /// Normal of the surface it belongs to, towards the camera.
        public var normal: SIMD3<Float>
        /// Direction of the edge.
        public var axis: SIMD3<Float>?
        /// How far the measured surface scatters around the fitted planes (m).
        public var scatter: Float
    }

    public struct Parameters: Sendable {
        /// Distance from the finger (screen points) at which edges and corners catch it.
        public var edgeReach: Float = 12, cornerReach: Float = 16
        /// What was caught before is kept a little longer.
        public var hold: Float = 1.4
        /// How far a surface may scatter around its plane (m, and share of the distance).
        public var tolerance: (Float, Float) = (0.003, 0.004)
        /// Smallest angle between two planes that make an edge.
        public var minAngle: Float = 20 * .pi / 180
        /// How far something behind an edge is away at least (m, and share of the distance).
        public var jump: (Float, Float) = (0.012, 0.02)
        public var maxPlanes = 5
        /// A line in the picture must be this strong (step in brightness) and long (pixels) to be an edge by itself.
        public var contrast: Float = 0.08, length: Float = 26
        /// Distance to the finger counts this much more for edges that only the depth or only the picture shows.
        public var unseen: Float = 1.6, drawn: Float = 1.2
        public init() {}
    }

    /// - Parameters:
    ///   - depth: distances along the axis of `camera` around the finger, 0 = nothing; about 100 x 100.
    ///   - picture: brightness (0...1) of the same pixels, for the visible lines.
    ///   - finger: where it points, in pixels of `depth`.
    ///   - scale: screen points per pixel of `depth`.
    ///   - previous: the last result while the finger moves.
    /// - Returns: nil if there is nothing at all.
    public static func find(depth: DepthMap, picture: [Float]? = nil, camera: RenderCamera, finger: SIMD2<Float>, scale: Float, previous: Hit? = nil,
                            parameters p: Parameters = .init()) -> Hit? {
        guard let patch = Patch(depth: depth, picture: picture, camera: camera, finger: finger, parameters: p) else { return nil }
        func reach(_ kind: Kind) -> Float {
            let r = (kind == .corner ? p.cornerReach : p.edgeReach) / scale
            guard let previous, previous.kind == kind, let at = SplatPicker.screen(previous.point, camera: camera) else { return r }
            return length(at - finger) < p.hold * r ? p.hold * r : r
        }
        let edges = patch.edges(within: max(reach(.edge), reach(.corner)) + 10 / scale)
        if let corner = patch.corner(edges, within: reach(.corner)) { return corner }
        if let edge = patch.edge(edges, within: reach(.edge)) { return edge }
        return patch.surface()
    }

    /// Side of the square looked at (screen points) and its pixels.
    public static let side: Float = 96, pixels = 108

    /// The camera for a square cut out of the view around a place on the
    /// screen, and that place in it. `camera` counts in screen points.
    public static func closeUp(_ camera: RenderCamera, around at: SIMD2<Float>, side: Float = side, pixels: Int = pixels) -> (camera: RenderCamera, finger: SIMD2<Float>) {
        let zoom = Float(pixels) / side
        var part = camera, k = camera.intrinsics
        k.fx *= zoom
        k.fy *= zoom
        k.cx = (k.cx - at.x) * zoom + Float(pixels) / 2
        k.cy = (k.cy - at.y) * zoom + Float(pixels) / 2
        k.width = pixels
        k.height = pixels
        part.intrinsics = k
        return (part, SIMD2(repeating: Float(pixels) / 2))
    }

    /// What the finger should feel when the point moves on, nil if nothing new was reached.
    public static func click(from old: Hit?, to new: Hit) -> Kind? {
        guard let old else { return new.kind }
        if old.kind != new.kind { return new.kind }
        switch new.kind {
        case .corner: return distance(old.point, new.point) > 0.004 ? .corner : nil
        case .edge:
            // Another edge, not a step along the same one.
            guard let a = old.axis, let b = new.axis else { return .edge }
            let way = new.point - old.point, across = way - dot(way, a) * a
            return abs(dot(a, b)) < 0.94 || distance(across, .zero) > max(0.006, 4 * max(old.scatter, new.scatter)) ? .edge : nil
        case .surface: return dot(old.normal, new.normal) < 0.8 ? .surface : nil
        }
    }

    /// What `picture` holds.
    public static func brightness(_ rgb: SIMD3<Float>) -> Float { (rgb * SIMD3(0.299, 0.587, 0.114)).sum() }

    /// Planes are found on every second pixel.
    static let grid = 2
}

/// 1 / depth = a + b x + c y, x and y in pixels from the finger.
struct InversePlane {
    var a: Double, b: Double, c: Double

    @inline(__always) func at(_ x: Double, _ y: Double) -> Double { a + b * x + c * y }
}

private struct Patch {
    struct Plane {
        var fit: InversePlane
        /// Camera space, towards the camera.
        var normal: SIMD3<Float>
        var scatter: Float
    }

    struct Edge {
        /// Direction and normal in the picture: n · p = d.
        var n: SIMD2<Double>, d: Double
        /// The planes that meet, or the one that ends (twice).
        var planes: (Int, Int)
        /// Places along the line (pixels from its foot point) where the picture confirms it, ascending.
        var support: [Double]
        /// How much closer the finger must be: a full edge is found in the
        /// depth and in the picture, the others in one of them.
        var weight = 1.0
        var along: SIMD2<Double> { SIMD2(-n.y, n.x) }
        func point(_ t: Double) -> SIMD2<Double> { n * d + along * t }
    }

    /// How close to a crease both planes must be seen (pixels): rounded off by the splats, but not far apart.
    static let touch = 6.0

    let w: Int, h: Int
    let q: [Double] // 1 / depth, 0 = nothing
    let picture: [Float]?
    let camera: RenderCamera
    let finger: SIMD2<Double>
    let p: GeometrySnap.Parameters
    private(set) var planes: [Plane] = []
    /// Plane of every pixel of the grid, -1 = none; and its own direction.
    private var label: [Int] = []
    private var local: [SIMD3<Float>?] = []
    private let gw: Int, gh: Int

    init?(depth: DepthMap, picture: [Float]?, camera: RenderCamera, finger: SIMD2<Float>, parameters: GeometrySnap.Parameters) {
        w = depth.width
        h = depth.height
        guard w >= 16, h >= 16 else { return nil }
        q = depth.meters.map { $0 > 0 && $0.isFinite ? 1 / Double($0) : 0 }
        guard q.contains(where: { $0 > 0 }) else { return nil }
        self.picture = picture?.count == depth.width * depth.height ? picture : nil
        self.camera = camera
        self.finger = SIMD2(Double(finger.x), Double(finger.y))
        p = parameters
        gw = w / GeometrySnap.grid
        gh = h / GeometrySnap.grid
        findPlanes()
    }

    // MARK: Planes

    @inline(__always) private func x(_ i: Int) -> Double { Double(i) + 0.5 - finger.x }
    @inline(__always) private func y(_ j: Int) -> Double { Double(j) + 0.5 - finger.y }
    @inline(__always) private func tolerance(_ q: Double) -> Double { Double(p.tolerance.0) + Double(p.tolerance.1) / q }

    /// Normal of the plane in camera space, and how much a deviation along
    /// the axis shrinks across the surface in the direction of the finger.
    private func normal(_ f: InversePlane) -> SIMD3<Float> {
        // 1 = a z + b x z + c y z with x z = fx X + (cx - finger) z and so on.
        let k = camera.intrinsics, u = Double(k.cx) - finger.x, v = Double(k.cy) - finger.y
        let n = SIMD3<Double>(f.b * Double(k.fx), -f.c * Double(k.fy), -(f.a + f.b * u + f.c * v))
        let m = SIMD3<Float>(n / (n * n).sum().squareRoot())
        return m.z < 0 ? -m : m // the camera looks along -z
    }

    private struct Sums {
        var n = 0.0, x = 0.0, y = 0.0, xx = 0.0, xy = 0.0, yy = 0.0, q = 0.0, qx = 0.0, qy = 0.0, qq = 0.0
        @inline(__always) mutating func add(_ X: Double, _ Y: Double, _ Q: Double) {
            n += 1; x += X; y += Y; xx += X * X; xy += X * Y; yy += Y * Y; q += Q; qx += Q * X; qy += Q * Y; qq += Q * Q
        }
        /// Least squares; also the mean squared deviation.
        func solve() -> (InversePlane, Double)? {
            guard n >= 6 else { return nil }
            let mx = x / n, my = y / n, mq = q / n
            let a = xx / n - mx * mx, b = xy / n - mx * my, c = yy / n - my * my
            let u = qx / n - mq * mx, v = qy / n - mq * my, det = a * c - b * b
            guard det > 1e-6 * max(1, a * c) else { return nil }
            let bx = (u * c - v * b) / det, by = (v * a - u * b) / det
            let rest = qq / n - mq * mq - bx * u - by * v
            return (InversePlane(a: mq - bx * mx - by * my, b: bx, c: by), max(0, rest))
        }
    }

    /// Deviation across the surface (m) of a pixel from a plane.
    @inline(__always) private func off(_ f: InversePlane, _ X: Double, _ Y: Double, _ Q: Double, facing: Double) -> Double {
        let e = f.at(X, Y)
        guard e > 1e-6 else { return .infinity }
        return abs(1 / e - 1 / Q) * facing
    }

    private func facing(_ n: SIMD3<Float>) -> Double {
        let ray = normalize(camera.intrinsics.unproject(u: Float(finger.x), v: Float(finger.y), depth: 1))
        return Double(max(0.15, abs(dot(n, ray))))
    }

    private mutating func findPlanes() {
        let s = GeometrySnap.grid, radius = max(3, min(w, h) / 24)
        // Small planes around every pixel of the grid: where they start from and which way each place faces.
        var fits = [InversePlane?](repeating: nil, count: gw * gh)
        local = [SIMD3<Float>?](repeating: nil, count: gw * gh)
        for gy in 0..<gh {
            for gx in 0..<gw {
                let cx = gx * s, cy = gy * s, center = q[cy * w + cx]
                guard center > 0 else { continue }
                var sums = Sums(), seen = 0
                for j in max(0, cy - radius)...min(h - 1, cy + radius) {
                    for i in stride(from: max(0, cx - radius), through: min(w - 1, cx + radius), by: 1) {
                        seen += 1
                        let v = q[j * w + i]
                        // Not across an edge in depth.
                        if v > 0, abs(1 / v - 1 / center) < 0.05 / center + 0.01 { sums.add(x(i), y(j), v) }
                    }
                }
                guard sums.n > 0.6 * Double(seen), let (f, rest) = sums.solve() else { continue }
                let n = normal(f)
                local[gy * gw + gx] = n
                if rest.squareRoot() / (center * center) * facing(n) < tolerance(center) { fits[gy * gw + gx] = f }
            }
        }
        label = [Int](repeating: -1, count: gw * gh)
        var free = (0..<(gw * gh)).filter { q[($0 / gw) * s * w + ($0 % gw) * s] > 0 }
        let least = max(24, gw * gh / 60)
        while planes.count < p.maxPlanes, free.count >= least {
            // Hypotheses from all over the patch; the largest agreement wins.
            let starts = free.filter { fits[$0] != nil }
            guard !starts.isEmpty else { break }
            var best: (InversePlane, Int)?
            for k in 0..<min(48, starts.count) {
                let f = fits[starts[k * starts.count / min(48, starts.count)]]!, count = members(f, free).count
                if count > best?.1 ?? 0 { best = (f, count) }
            }
            guard var (f, _) = best else { break }
            var mine: [Int] = [], rest = 0.0
            for _ in 0..<4 {
                mine = members(f, free)
                var sums = Sums()
                for i in mine { sums.add(x((i % gw) * s), y((i / gw) * s), q[(i / gw) * s * w + (i % gw) * s]) }
                guard let (g, r) = sums.solve() else { break }
                f = g
                rest = r
            }
            mine = members(f, free)
            guard mine.count >= least else { break }
            guard seen(f, mine) else {
                // The blur between an edge and what lies behind it: no surface.
                let gone = Set(mine)
                free.removeAll { gone.contains($0) }
                continue
            }
            let n = normal(f), here = f.at(0, 0), depth = here > 1e-6 ? 1 / here : 1 / f.a
            planes.append(Plane(fit: f, normal: n, scatter: Float(rest.squareRoot() * depth * depth * facing(n))))
            for i in mine { label[i] = planes.count - 1 }
            free = free.filter { label[$0] < 0 }
        }
    }

    /// Not looked at along its surface, in the middle of its pixels.
    private func seen(_ f: InversePlane, _ mine: [Int]) -> Bool {
        let s = GeometrySnap.grid, u = mine.reduce(0) { $0 + $1 % gw } * s / mine.count, v = mine.reduce(0) { $0 + $1 / gw } * s / mine.count
        let ray = normalize(camera.intrinsics.unproject(u: Float(u), v: Float(v), depth: 1))
        return abs(dot(normal(f), ray)) > 0.16
    }

    /// Pixels of the grid that lie on a plane and face the same way.
    private func members(_ f: InversePlane, _ candidates: [Int]) -> [Int] {
        let s = GeometrySnap.grid, n = normal(f), c = facing(n)
        return candidates.filter { i in
            let gx = (i % gw) * s, gy = (i / gw) * s, v = q[gy * w + gx]
            guard off(f, x(gx), y(gy), v, facing: c) < tolerance(v) else { return false }
            return local[i].map { dot($0, n) > 0.8 } ?? true
        }
    }

    // MARK: Edges

    func edges(within reach: Float) -> [Edge] {
        var creases: [Edge] = []
        for i in planes.indices {
            for j in planes.indices where j > i { if let e = crease(i, j) { creases.append(e) } }
        }
        let solid = creases + planes.indices.flatMap { i in borders(i, creases: creases.filter { $0.planes.0 == i || $0.planes.1 == i }, within: Double(reach)) }
        return sharpened(solid, lines(within: Double(reach)))
    }

    /// Edges moved to the lines seen next to them, then the lines left over.
    private func sharpened(_ solid: [Edge], _ lines: [Line]) -> [Edge] {
        var used = Set<Int>()
        var out = solid.map { e -> Edge in
            let t = e.support.min { abs($0) < abs($1) } ?? 0, at = e.point(t)
            let near = lines.indices.filter { abs((lines[$0].n * e.n).sum()) > 0.985 }.map { (k: $0, off: abs((at * lines[$0].n).sum() - lines[$0].d)) }
            guard let best = near.filter({ $0.off < Self.touch }).min(by: { $0.off < $1.off }) else {
                var alone = e
                alone.weight = picture == nil ? 1 : Double(p.unseen)
                return alone
            }
            used.insert(best.k)
            var moved = e
            let l = lines[best.k], sign = (l.n * e.n).sum() < 0 ? -1.0 : 1
            moved.n = l.n * sign
            moved.d = l.d * sign
            return moved
        }
        for (k, l) in lines.enumerated() where !used.contains(k) && l.step >= Double(p.contrast) && l.support.last! - l.support.first! >= Double(p.length) {
            // On the nearer one of the surfaces beside it.
            let t = l.support.min { abs($0) < abs($1) }!, at = l.n * l.d + SIMD2(-l.n.y, l.n.x) * t
            let beside = [-4.0, 4].compactMap { plane(at + l.n * $0) }
            guard let on = beside.max(by: { planes[$0].fit.at(at.x, at.y) < planes[$1].fit.at(at.x, at.y) }) else { continue }
            out.append(Edge(n: l.n, d: l.d, planes: (on, on), support: l.support, weight: Double(p.drawn)))
        }
        return out
    }

    /// Plane at a place in the picture (from the finger), if there is one.
    private func plane(_ at: SIMD2<Double>) -> Int? {
        let i = Int(at.x + finger.x) / GeometrySnap.grid, j = Int(at.y + finger.y) / GeometrySnap.grid
        guard i >= 0, j >= 0, i < gw, j < gh, label[j * gw + i] >= 0 else { return nil }
        return label[j * gw + i]
    }

    private struct Line {
        var n: SIMD2<Double>, d: Double
        var support: [Double]
        /// Difference in brightness across it.
        var step: Double
    }

    /// Straight lines in the picture that pass near the finger.
    private func lines(within reach: Double) -> [Line] {
        guard let picture else { return [] }
        let r = Int(max(reach, 24)) + 8, fx = Int(finger.x), fy = Int(finger.y)
        let x0 = max(2, fx - r), x1 = min(w - 3, fx + r), y0 = max(2, fy - r), y1 = min(h - 3, fy + r)
        guard x0 < x1, y0 < y1 else { return [] }
        // Sobel, in brightness per pixel.
        var gx = [Float](repeating: 0, count: w * h), gy = gx, size = gx
        for j in (y0 - 1)...(y1 + 1) {
            for i in (x0 - 1)...(x1 + 1) {
                let k = j * w + i
                let a = picture[k - w - 1], b = picture[k - w], c = picture[k - w + 1], d = picture[k - 1], e = picture[k + 1]
                let f = picture[k + w - 1], g = picture[k + w], h = picture[k + w + 1]
                gx[k] = (c + 2 * e + h - a - 2 * d - f) / 8
                gy[k] = (f + 2 * g + h - a - 2 * b - c) / 8
                size[k] = (gx[k] * gx[k] + gy[k] * gy[k]).squareRoot()
            }
        }
        var points: [(at: SIMD2<Double>, n: SIMD2<Double>, size: Double)] = []
        for j in y0...y1 {
            for i in x0...x1 {
                let k = j * w + i, m = size[k]
                guard m > 0.008 else { continue }
                // The top across the line, between the pixels.
                let across = abs(gx[k]) > abs(gy[k]), a = size[across ? k - 1 : k - w], b = size[across ? k + 1 : k + w]
                guard m > a, m >= b else { continue }
                let t = Double((a - b) / (2 * (a - 2 * m + b) == 0 ? 1 : 2 * (a - 2 * m + b)))
                points.append((SIMD2(x(i) + (across ? t : 0), y(j) + (across ? 0 : t)), SIMD2(Double(gx[k]), Double(gy[k])) / Double(m), Double(m)))
            }
        }
        var out: [Line] = []
        while points.count >= 12, out.count < 6 {
            var best: (n: SIMD2<Double>, d: Double, sum: Double) = (.zero, 0, 0)
            func on(_ n: SIMD2<Double>, _ d: Double, _ width: Double) -> [(at: SIMD2<Double>, n: SIMD2<Double>, size: Double)] {
                points.filter { abs(($0.at * n).sum() - d) < width && ($0.n * n).sum() > 0.92 }
            }
            for k in 0..<min(80, points.count) {
                let p = points[k * points.count / min(80, points.count)], d = (p.at * p.n).sum()
                let sum = on(p.n, d, 1.5).reduce(0) { $0 + min($1.size, 0.1) }
                if sum > best.sum { best = (p.n, d, sum) }
            }
            guard best.sum > 0 else { break }
            var n = best.n, d = best.d, mine = on(n, d, 1.5)
            for _ in 0..<4 where mine.count >= 8 {
                let total = mine.reduce(0) { $0 + $1.size }, m = mine.reduce(SIMD2<Double>.zero) { $0 + $1.at * $1.size } / total
                var xx = 0.0, xy = 0.0, yy = 0.0
                for q in mine { let e = q.at - m; xx += q.size * e.x * e.x; xy += q.size * e.x * e.y; yy += q.size * e.y * e.y }
                let angle = 0.5 * atan2(2 * xy, xx - yy), turned = SIMD2(-sin(angle), cos(angle))
                n = (turned * n).sum() < 0 ? -turned : turned
                d = (n * m).sum()
                mine = on(n, d, 1)
            }
            points.removeAll { abs(($0.at * best.n).sum() - best.d) < 1.5 && ($0.n * best.n).sum() > 0.92 || abs(($0.at * n).sum() - d) < 1.5 && ($0.n * n).sum() > 0.92 }
            guard mine.count >= 12 else { continue }
            let along = SIMD2(-n.y, n.x), places = mine.map { ($0.at * along).sum() }.sorted()
            // Without large gaps, close to the finger.
            guard Double(places.count) > 0.6 * (places.last! - places.first!) * max(abs(along.x), abs(along.y)), places.last! - places.first! > 12 else { continue }
            // The brightness beside it, away from the blur.
            var step = 0.0, count = 0.0
            for t in places {
                let at = n * d + along * t, a = at + n * 3, b = at - n * 3
                if let u = value(a), let v = value(b) { step += Double(u - v); count += 1 }
            }
            guard count > 0 else { continue }
            out.append(Line(n: n, d: d, support: places, step: abs(step / count)))
        }
        return out
    }

    private func value(_ at: SIMD2<Double>) -> Float? {
        let i = Int((at.x + finger.x).rounded(.down)), j = Int((at.y + finger.y).rounded(.down))
        guard i >= 0, j >= 0, i < w, j < h else { return nil }
        return picture?[j * w + i]
    }

    /// Two planes that meet.
    private func crease(_ i: Int, _ j: Int) -> Edge? {
        let a = planes[i], b = planes[j], turn = acos(min(1, max(-1, dot(a.normal, b.normal))))
        guard turn > p.minAngle else { return nil }
        let g = SIMD2(a.fit.b - b.fit.b, a.fit.c - b.fit.c), size = (g * g).sum().squareRoot()
        guard size > 1e-9 else { return nil }
        let n = g / size, d = (b.fit.a - a.fit.a) / size, along = SIMD2(-n.y, n.x)
        // Both must reach the line, on opposite sides of it, and turn there and not little by little.
        let s = GeometrySnap.grid, near = Double(min(w, h)) / 7, step = 4.0
        let axis = normalize(cross(a.normal, b.normal))
        var bins: [Int: (Int, Int)] = [:], bend = (0.0, 0.0), count = (0.0, 0.0), sides = (0.0, 0.0)
        for (k, l) in label.enumerated() where l == i || l == j {
            let q = SIMD2(x((k % gw) * s), y((k / gw) * s)), side = (q * n).sum() - d
            guard abs(side) < near else { continue }
            let t = Int(((q * along).sum() / step).rounded())
            // One that only runs past behind the other does not get this close.
            if abs(side) < Self.touch {
                var bin = bins[t] ?? (0, 0)
                if l == i { bin.0 += 1 } else { bin.1 += 1 }
                bins[t] = bin
            }
            let own = l == i ? a.normal : b.normal
            // Turn around the edge against the plane.
            let bent = local[k].map { Double(dot(cross(own, $0), axis)) } ?? 0
            if l == i { bend.0 += bent * bent; count.0 += 1; sides.0 += side } else { bend.1 += bent * bent; count.1 += 1; sides.1 += side }
        }
        guard count.0 > 0, count.1 > 0, sides.0 * sides.1 < 0 else { return nil }
        // A round thing taken apart into flat pieces bends by 0.29 of the angle on both sides.
        guard (bend.0 / count.0).squareRoot() + (bend.1 / count.1).squareRoot() < 0.45 * Double(turn) else { return nil }
        let support = bins.filter { $0.value.0 >= 2 && $0.value.1 >= 2 }.map { Double($0.key) * step }.sorted()
        guard support.count >= 3 else { return nil }
        return Edge(n: n, d: d, planes: (i, j), support: support)
    }

    /// Where a plane ends in front of something farther away.
    private func borders(_ i: Int, creases: [Edge], within reach: Double) -> [Edge] {
        let f = planes[i].fit, c = facing(planes[i].normal), far = 6, inside = 3
        var points: [SIMD2<Double>] = []
        let r = Int(reach.rounded(.up)) + 6, fx = Int(finger.x), fy = Int(finger.y)
        for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
            let x0 = max(fx - r, dx > 0 ? inside : dx < 0 ? far : 0), x1 = min(fx + r, w - 1 - (dx > 0 ? far : dx < 0 ? inside : 0))
            let y0 = max(fy - r, dy > 0 ? inside : dy < 0 ? far : 0), y1 = min(fy + r, h - 1 - (dy > 0 ? far : dy < 0 ? inside : 0))
            guard x0 <= x1, y0 <= y1 else { continue }
            for j in y0...y1 {
                for i in x0...x1 {
                    let here = q[j * w + i]
                    guard here > 0 else { continue }
                    let back = q[(j + far * dy) * w + i + far * dx], plane = f.at(x(i), y(j))
                    guard plane > 1e-6 else { continue }
                    let away = back > 0 ? 1 / back - 1 / f.at(x(i + far * dx), y(j + far * dy)) : .infinity
                    guard away > Double(p.jump.0) + Double(p.jump.1) / plane else { continue }
                    let half = (plane + back) / 2, next = q[(j + dy) * w + i + dx]
                    guard here >= half, next < half else { continue }
                    let deep = q[(j - inside * dy) * w + i - inside * dx]
                    guard deep > 0, off(f, x(i - inside * dx), y(j - inside * dy), deep, facing: c) < 1.5 * tolerance(deep) else { continue }
                    let t = (here - half) / max(here - next, 1e-9)
                    let at = SIMD2(x(i) + t * Double(dx), y(j) + t * Double(dy))
                    // Seen at a flat angle, a surface that bends away looks like one that ends.
                    guard !creases.contains(where: { e in abs((at * e.n).sum() - e.d) < Double(far) + 1 && e.support.contains { abs($0 - (at * e.along).sum()) < 6 } }) else { continue }
                    points.append(at)
                }
            }
        }
        var out: [Edge] = []
        while points.count >= 8, out.count < 3 {
            var best: (n: SIMD2<Double>, d: Double, count: Int) = (.zero, 0, 0)
            for k in 0..<min(60, points.count * 2) {
                // Pairs from all over, always the same ones.
                let a = points[k * 7 % points.count], b = points[(k * 13 + points.count / 2 + k / 5) % points.count], v = b - a, size = (v * v).sum().squareRoot()
                guard size > 6 else { continue }
                let n = SIMD2(-v.y, v.x) / size, d = (n * a).sum()
                let count = points.count { abs(($0 * n).sum() - d) < 1.2 }
                if count > best.count { best = (n, d, count) }
            }
            guard best.count >= 8 else { break }
            var n = best.n, d = best.d
            for _ in 0..<2 {
                let mine = points.filter { abs(($0 * n).sum() - d) < 1.2 }, m = mine.reduce(.zero, +) / Double(mine.count)
                var xx = 0.0, xy = 0.0, yy = 0.0
                for q in mine { let e = q - m; xx += e.x * e.x; xy += e.x * e.y; yy += e.y * e.y }
                let angle = 0.5 * atan2(2 * xy, xx - yy)
                n = SIMD2(-sin(angle), cos(angle))
                d = (n * m).sum()
            }
            let along = SIMD2(-n.y, n.x), on = points.filter { abs(($0 * n).sum() - d) < 1.2 }.map { ($0 * along).sum() }.sorted()
            points.removeAll { abs(($0 * n).sum() - d) < 2.5 }
            guard on.count >= 8, on.last! - on.first! >= 8 else { continue }
            out.append(Edge(n: n, d: d, planes: (i, i), support: on))
        }
        return out
    }

    // MARK: Choice

    private func world(_ at: SIMD2<Double>, plane: Int) -> SIMD3<Float>? {
        let q = planes[plane].fit.at(at.x, at.y)
        guard q > 1e-6 else { return nil }
        return camera.pose.transform(camera.intrinsics.unproject(u: Float(at.x + finger.x), v: Float(at.y + finger.y), depth: Float(1 / q)))
    }

    func corner(_ edges: [Edge], within reach: Float) -> GeometrySnap.Hit? {
        var best: (GeometrySnap.Hit, Double)?
        for (k, a) in edges.enumerated() {
            for b in edges[(k + 1)...] {
                let shared = [a.planes.0, a.planes.1].first { $0 == b.planes.0 || $0 == b.planes.1 }
                let cross = a.n.x * b.n.y - a.n.y * b.n.x
                guard let shared, abs(cross) > 0.35 else { continue }
                let at = SIMD2(a.d * b.n.y - b.d * a.n.y, a.n.x * b.d - b.n.x * a.d) / cross, away = (at * at).sum().squareRoot() * max(a.weight, b.weight)
                guard away < Double(reach), away < best?.1 ?? .infinity else { continue }
                // Both lines must come close to it.
                guard [a, b].allSatisfy({ e in e.support.contains { abs($0 - (at * e.along).sum()) < 9 } }) else { continue }
                guard let point = world(at, plane: shared) else { continue }
                let scatter = max(planes[a.planes.0].scatter, planes[b.planes.0].scatter, planes[shared].scatter)
                best = (GeometrySnap.Hit(kind: .corner, point: point, normal: camera.pose.rotate(planes[shared].normal), axis: nil, scatter: scatter), away)
            }
        }
        return best?.0
    }

    func edge(_ edges: [Edge], within reach: Float) -> GeometrySnap.Hit? {
        var best: (GeometrySnap.Hit, Double)?
        for e in edges {
            // The foot point, or the nearest place where the edge really is.
            guard let first = e.support.first, let last = e.support.last else { continue }
            var t = min(max(0, first), last)
            if let near = e.support.min(by: { abs($0 - t) < abs($1 - t) }), abs(near - t) > 6 { t = near }
            let at = e.point(t), away = (at * at).sum().squareRoot() * e.weight
            guard away < Double(reach), away < best?.1 ?? .infinity else { continue }
            guard let point = world(at, plane: e.planes.0), let ahead = world(e.point(t + 4), plane: e.planes.0) else { continue }
            best = (GeometrySnap.Hit(kind: .edge, point: point, normal: camera.pose.rotate(planes[e.planes.0].normal), axis: normalize(ahead - point),
                                     scatter: max(planes[e.planes.0].scatter, planes[e.planes.1].scatter)), away)
        }
        return best?.0
    }

    /// The plane under the finger, the measured depth where nothing is flat,
    /// or the nearest place with a surface.
    func surface() -> GeometrySnap.Hit? {
        var i = min(max(Int(finger.x), 0), w - 1), j = min(max(Int(finger.y), 0), h - 1)
        if q[j * w + i] <= 0 {
            var nearest = Double.infinity
            for y in 0..<h { for x in 0..<w where q[y * w + x] > 0 {
                let dx = Double(x) + 0.5 - finger.x, dy = Double(y) + 0.5 - finger.y, away = dx * dx + dy * dy
                if away < nearest { (nearest, i, j) = (away, x, y) }
            } }
        }
        let here = q[j * w + i]
        guard here > 0 else { return nil }
        let inside = abs(Double(i) + 0.5 - finger.x) <= 1 && abs(Double(j) + 0.5 - finger.y) <= 1
        let at = inside ? SIMD2<Double>.zero : SIMD2(x(i), y(j))
        let on = planes.indices.map { k in (k, off(planes[k].fit, x(i), y(j), here, facing: facing(planes[k].normal))) }.min { $0.1 < $1.1 }
        if let (k, distance) = on, distance < 1.5 * tolerance(here), let point = world(at, plane: k) {
            return GeometrySnap.Hit(kind: .surface, point: point, normal: camera.pose.rotate(planes[k].normal), axis: nil, scatter: planes[k].scatter)
        }
        let point = camera.pose.transform(camera.intrinsics.unproject(u: Float(at.x + finger.x), v: Float(at.y + finger.y), depth: Float(1 / here)))
        let own = local[min(gh - 1, j / GeometrySnap.grid) * gw + min(gw - 1, i / GeometrySnap.grid)] ?? SIMD3(0, 0, 1)
        return GeometrySnap.Hit(kind: .surface, point: point, normal: camera.pose.rotate(own), axis: nil, scatter: Float(tolerance(here)))
    }
}

@inline(__always) private func length(_ v: SIMD2<Float>) -> Float { (v * v).sum().squareRoot() }
@inline(__always) private func distance(_ a: SIMD3<Float>, _ b: SIMD3<Float>) -> Float { ((a - b) * (a - b)).sum().squareRoot() }

/// Moves a point finer than the finger: slow movements count less than fast ones.
public struct FineDrag: Sendable {
    /// Screen position of the point.
    public private(set) var position: SIMD2<Float>
    private var finger: SIMD2<Float>
    /// Share of the finger's way when it crawls, and the speeds (points per second) between which it grows to all of it.
    static let least: Float = 0.3, slow: Float = 40, fast: Float = 350

    public init(point: SIMD2<Float>, finger: SIMD2<Float>) {
        position = point
        self.finger = finger
    }

    public mutating func move(to next: SIMD2<Float>, seconds: Float) {
        let way = next - finger, speed = length(way) / max(seconds, 0.001)
        let share = min(1, max(0, (speed - Self.slow) / (Self.fast - Self.slow)))
        position += way * (Self.least + (1 - Self.least) * share)
        finger = next
    }
}
