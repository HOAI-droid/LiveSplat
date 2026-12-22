// Export pipeline (M8): optional alignment (floor on Y = 0, walls parallel to
// X and Z, origin in the middle of the floor plan), optional thinning to a
// splat budget (Quest preset), then one of the standard formats.

import Foundation

// MARK: Alignment

/// Rigid transform that puts the floor on Y = 0 and the dominant wall
/// direction on the X axis. ARKit's Y already points against gravity, so only
/// a turn about Y and a translation are needed.
public struct SceneAlignment: Equatable, Sendable, Codable {
    /// Turn about +Y in radians, applied first.
    public var yaw: Float
    /// Added after the turn.
    public var translation: SIMD3<Float>
    /// Height of the detected floor before alignment, nil if none was found.
    public var floorHeight: Float?
    /// 0...1, how clearly the walls agree on one direction (0 = no turn).
    public var wallConfidence: Float

    public static let identity = SceneAlignment(yaw: 0, translation: .zero, floorHeight: nil, wallConfidence: 0)

    public init(yaw: Float, translation: SIMD3<Float>, floorHeight: Float?, wallConfidence: Float) {
        self.yaw = yaw
        self.translation = translation
        self.floorHeight = floorHeight
        self.wallConfidence = wallConfidence
    }

    public func apply(_ p: SIMD3<Float>) -> SIMD3<Float> {
        let c = cos(yaw), s = sin(yaw)
        return SIMD3(c * p.x + s * p.z, p.y, -s * p.x + c * p.z) + translation
    }

    /// Estimates the alignment from the splats themselves: flat splats give
    /// normals (axis of the smallest scale), weighted by opacity times area.
    /// A `wallNormal` (from a tapped wall) replaces the automatic wall
    /// direction; ARKit `planes`, if given, take precedence over the splats
    /// for the floor and the walls (the tapped wall still wins).
    public static func estimate(_ cloud: GaussianCloud, wallNormal: SIMD3<Float>? = nil, planes: [ScanPlane] = []) -> SceneAlignment {
        guard cloud.count > 0 else { return .identity }
        var horizontal: [(y: Float, w: Float)] = []
        var c4: Double = 0, s4: Double = 0, verticalWeight: Double = 0
        var ys: [Float] = []
        ys.reserveCapacity(cloud.count)
        for i in 0..<cloud.count {
            let p = cloud.position(i)
            ys.append(p.y)
            // Only flat splats have a meaningful normal.
            let s = cloud.scale(i)
            guard s.min() < 0.5 * (s.sum() - s.min() - s.max()) else { continue }
            let (normal, area) = normalAndArea(cloud, i)
            let w = cloud.opacity(i) * area
            guard w > 0, w.isFinite else { continue }
            if abs(normal.y) > 0.9 {
                horizontal.append((p.y, w))
            } else if abs(normal.y) < 0.3 {
                let theta = Double(atan2(normal.z, normal.x))
                c4 += Double(w) * cos(4 * theta)
                s4 += Double(w) * sin(4 * theta)
                verticalWeight += Double(w)
            }
        }
        var confidence = verticalWeight > 0 ? Float((c4 * c4 + s4 * s4).squareRoot() / verticalWeight) : 0
        var yaw = confidence >= 0.2 ? Float(atan2(s4, c4) / 4) : 0
        let fromPlanes = ScanPlanes.alignment(planes)
        if let planeYaw = fromPlanes.yaw {
            yaw = planeYaw
            confidence = fromPlanes.wallConfidence
        }
        if let n = wallNormal, abs(n.x) + abs(n.z) > 1e-6 {
            // Turn the tapped wall's normal onto the nearest of +-X, +-Z.
            yaw = remainder(atan2(n.z, n.x), Float.pi / 2)
            confidence = 1
        }
        let floor = fromPlanes.floorHeight ?? floorHeight(horizontal)
        let groundY = floor ?? percentile(ys, 0.02)

        // Origin in the middle of the floor plan (2nd to 98th percentile).
        let turned = SceneAlignment(yaw: yaw, translation: .zero, floorHeight: nil, wallConfidence: 0)
        var xs: [Float] = [], zs: [Float] = []
        xs.reserveCapacity(cloud.count)
        zs.reserveCapacity(cloud.count)
        for i in 0..<cloud.count {
            let p = turned.apply(cloud.position(i))
            xs.append(p.x)
            zs.append(p.z)
        }
        let center = SIMD3((percentile(xs, 0.02) + percentile(xs, 0.98)) / 2, groundY,
                           (percentile(zs, 0.02) + percentile(zs, 0.98)) / 2)
        return SceneAlignment(yaw: yaw, translation: -center, floorHeight: floor, wallConfidence: confidence)
    }

    /// Normal of a tapped wall: the splat must be flat and roughly vertical.
    public static func wallNormal(_ cloud: GaussianCloud, splat i: Int) -> SIMD3<Float>? {
        let s = cloud.scale(i)
        guard s.min() < 0.5 * (s.sum() - s.min() - s.max()) else { return nil }
        let (n, _) = normalAndArea(cloud, i)
        guard abs(n.y) < 0.3 else { return nil }
        let horizontal = SIMD3<Float>(n.x, 0, n.z)
        return horizontal / (horizontal * horizontal).sum().squareRoot()
    }

    /// Unit normal (axis of the smallest scale) and area of the two larger axes.
    static func normalAndArea(_ cloud: GaussianCloud, _ i: Int) -> (SIMD3<Float>, Float) {
        let s = cloud.scale(i)
        var smallest = 0
        for a in 1..<3 where s[a] < s[smallest] { smallest = a }
        let area = (s.x * s.y * s.z) / s[smallest]
        let q = cloud.rotation(i)
        let length = (q * q).sum().squareRoot()
        let u = length > 0 ? q / length : SIMD4(0, 0, 0, 1)
        let (x, y, z, w) = (u.x, u.y, u.z, u.w)
        let column: SIMD3<Float> = switch smallest {
        case 0: SIMD3(1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y))
        case 1: SIMD3(2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x))
        default: SIMD3(2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y))
        }
        return (column, area)
    }

    /// Lowest clear peak of horizontal area in a 1 cm histogram.
    static func floorHeight(_ samples: [(y: Float, w: Float)]) -> Float? {
        guard samples.count >= 20 else { return nil }
        let lo = samples.map(\.y).min()!, hi = samples.map(\.y).max()!
        let bin: Float = 0.01
        let bins = min(10_000, Int((hi - lo) / bin) + 1)
        var weight = [Float](repeating: 0, count: bins)
        for s in samples { weight[min(bins - 1, Int((s.y - lo) / bin))] += s.w }
        // Smooth over +-2 cm so a slightly uneven floor forms one peak.
        var smooth = [Float](repeating: 0, count: bins)
        for b in 0..<bins {
            for k in max(0, b - 2)...min(bins - 1, b + 2) { smooth[b] += weight[k] }
        }
        guard let top = smooth.max(), top > 0 else { return nil }
        for b in 0..<bins where smooth[b] >= 0.2 * top {
            // Climb to the local maximum of this first significant peak.
            var peak = b
            while peak + 1 < bins && smooth[peak + 1] >= smooth[peak] { peak += 1 }
            return lo + (Float(peak) + 0.5) * bin
        }
        return nil
    }

    static func percentile(_ values: [Float], _ q: Float) -> Float {
        guard !values.isEmpty else { return 0 }
        let sorted = values.sorted()
        return sorted[min(sorted.count - 1, max(0, Int(q * Float(sorted.count - 1))))]
    }
}

public extension GaussianCloud {
    /// Applies an alignment: positions, rotations and SH coefficients turn
    /// together, so every view of the scene looks the same as before.
    func aligned(_ alignment: SceneAlignment) -> GaussianCloud {
        var copy = self
        let half = alignment.yaw / 2
        let turn = SIMD4<Float>(0, sin(half), 0, cos(half)) // (x, y, z, w)
        for i in 0..<count {
            let p = alignment.apply(position(i))
            copy.positions[i * 3] = p.x
            copy.positions[i * 3 + 1] = p.y
            copy.positions[i * 3 + 2] = p.z
            let q = Self.multiply(turn, rotation(i))
            for k in 0..<4 { copy.rotations[i * 4 + k] = q[k] }
        }
        let n = restCoefficients
        guard n > 0, alignment.yaw != 0 else { return copy }
        let c = cos(alignment.yaw), s = sin(alignment.yaw)
        let matrices = SHRotation.matrices(rotation: [SIMD3(c, 0, s), SIMD3(0, 1, 0), SIMD3(-s, 0, c)], degree: shDegree)
        for i in 0..<count {
            var start = 0
            for m in matrices {
                let size = m.count
                for channel in 0..<3 {
                    var old = [Float](repeating: 0, count: size)
                    for a in 0..<size { old[a] = shRest[(i * n + start + a) * 3 + channel] }
                    for a in 0..<size {
                        var v: Float = 0
                        for b in 0..<size { v += m[a][b] * old[b] }
                        copy.shRest[(i * n + start + a) * 3 + channel] = v
                    }
                }
                start += size
            }
        }
        return copy
    }

    /// Hamilton product of quaternions stored as (x, y, z, w).
    static func multiply(_ a: SIMD4<Float>, _ b: SIMD4<Float>) -> SIMD4<Float> {
        SIMD4(a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
              a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
              a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
              a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z)
    }

    /// Keeps the `budget` splats with the largest visible weight (opacity
    /// times area of the two larger axes), in their original order.
    func thinned(to budget: Int) -> GaussianCloud {
        guard budget < count else { return self }
        let scores = (0..<count).map { i -> Float in
            opacity(i) * SceneAlignment.normalAndArea(self, i).1
        }
        let keep = (0..<count).sorted { scores[$0] > scores[$1] }.prefix(max(0, budget)).sorted()
        return subset(Array(keep))
    }

    /// The given splats in the given order.
    public func subset(_ indices: [Int]) -> GaussianCloud {
        var out = GaussianCloud(count: indices.count, shDegree: shDegree)
        out.antialiased = antialiased
        let n = restCoefficients
        for (j, i) in indices.enumerated() {
            for a in 0..<3 {
                out.positions[j * 3 + a] = positions[i * 3 + a]
                out.logScales[j * 3 + a] = logScales[i * 3 + a]
                out.shDC[j * 3 + a] = shDC[i * 3 + a]
            }
            for k in 0..<4 { out.rotations[j * 4 + k] = rotations[i * 4 + k] }
            out.logitOpacities[j] = logitOpacities[i]
            for k in 0..<(n * 3) { out.shRest[j * n * 3 + k] = shRest[i * n * 3 + k] }
        }
        return out
    }
}

/// Rotation of real SH coefficients in the 3DGS basis. Each band is fitted by
/// least squares on fixed sample directions, which is exact because a rotated
/// band stays in the same band.
enum SHRotation {
    /// One (2l+1)^2 matrix per band 1...degree; `rotation` holds the rows of R
    /// for the map p -> R p.
    static func matrices(rotation r: [SIMD3<Float>], degree: Int) -> [[[Float]]] {
        let directions = (0..<48).map { k -> SIMD3<Double> in
            // Fibonacci sphere.
            let y = 1 - 2 * (Double(k) + 0.5) / 48
            let radius = (1 - y * y).squareRoot()
            let phi = Double(k) * 2.399_963_229_728_653
            return SIMD3(radius * cos(phi), y, radius * sin(phi))
        }
        let rows = r.map { SIMD3<Double>(Double($0.x), Double($0.y), Double($0.z)) }
        func rotate(_ d: SIMD3<Double>) -> SIMD3<Double> {
            SIMD3((rows[0] * d).sum(), (rows[1] * d).sum(), (rows[2] * d).sum())
        }
        return (1...max(1, degree)).filter { $0 <= degree }.map { l in
            let size = 2 * l + 1
            // c' = (Bn^T Bn)^-1 Bn^T Bo c with Bn = Y(R d), Bo = Y(d).
            var normal = [[Double]](repeating: [Double](repeating: 0, count: size), count: size)
            var right = [[Double]](repeating: [Double](repeating: 0, count: size), count: size)
            for d in directions {
                let new = basis(l, rotate(d)), old = basis(l, d)
                for a in 0..<size {
                    for b in 0..<size {
                        normal[a][b] += new[a] * new[b]
                        right[a][b] += new[a] * old[b]
                    }
                }
            }
            let m = solve(normal, right)
            return m.map { $0.map { Float($0) } }
        }
    }

    /// Basis functions of band l in 3DGS order and signs (see SphericalHarmonics).
    static func basis(_ l: Int, _ d: SIMD3<Double>) -> [Double] {
        let x = d.x, y = d.y, z = d.z
        let xx = x * x, yy = y * y, zz = z * z
        switch l {
        case 1:
            return [-y, z, -x]
        case 2:
            return [x * y, -y * z, 0.288_675_13 * (2 * zz - xx - yy), -x * z, 0.5 * (xx - yy)]
        default:
            return [-y * (3 * xx - yy), 4.898_979_5 * x * y * z, -0.774_596_67 * y * (4 * zz - xx - yy),
                    0.632_455_53 * z * (2 * zz - 3 * xx - 3 * yy), -0.774_596_67 * x * (4 * zz - xx - yy),
                    2.449_489_7 * z * (xx - yy), -x * (xx - 3 * yy)]
        }
    }

    /// Solves A X = B for X by Gauss-Jordan elimination with partial pivoting.
    static func solve(_ a: [[Double]], _ b: [[Double]]) -> [[Double]] {
        var a = a, x = b
        let n = a.count
        for col in 0..<n {
            let pivot = (col..<n).max { abs(a[$0][col]) < abs(a[$1][col]) }!
            a.swapAt(col, pivot)
            x.swapAt(col, pivot)
            let p = a[col][col]
            for k in 0..<n { a[col][k] /= p }
            for k in 0..<x[col].count { x[col][k] /= p }
            for row in 0..<n where row != col {
                let f = a[row][col]
                guard f != 0 else { continue }
                for k in 0..<n { a[row][k] -= f * a[col][k] }
                for k in 0..<x[row].count { x[row][k] -= f * x[col][k] }
            }
        }
        return x
    }
}

// MARK: Exporter

public enum SplatExportFormat: String, CaseIterable, Codable, Sendable {
    /// Inria layout, for desktop tools (SuperSplat, gsplat, Brush, Blender).
    case ply
    /// Niantic spz version 3, compact, for sharing and the Quest.
    case spz
    /// Binary glTF with KHR_gaussian_splatting, for engines and the web.
    case glb

    public var fileExtension: String { rawValue }
}

public struct SplatExportOptions: Equatable, Sendable {
    public var format: SplatExportFormat = .spz
    /// Only for .ply: RDF (COLMAP, original 3DGS files) or RUB (Y up).
    public var plyAxes: AxisConvention = .rdf
    public var align = true
    /// Splat budget; nil keeps all.
    public var maxSplats: Int?
    /// Normal of a wall tapped in the viewer; replaces the automatic direction.
    public var wallNormal: SIMD3<Float>?
    /// ARKit planes of the scan (same coordinates and scale as the cloud).
    public var planes: [ScanPlane] = []

    public init(format: SplatExportFormat = .spz, plyAxes: AxisConvention = .rdf, align: Bool = true, maxSplats: Int? = nil) {
        self.format = format
        self.plyAxes = plyAxes
        self.align = align
        self.maxSplats = maxSplats
    }

    /// Splat budget for the Quest 3 (concept: 500,000).
    public static let questBudget = 500_000
}

public enum SplatExporter {
    public struct Result: Sendable {
        public var url: URL
        public var splats: Int
        public var bytes: Int
        public var alignment: SceneAlignment
    }

    /// Prepares the cloud as the options say and encodes it.
    public static func encode(_ input: GaussianCloud, options: SplatExportOptions) -> (Data, Int, SceneAlignment) {
        var cloud = input
        if let budget = options.maxSplats { cloud = cloud.thinned(to: budget) }
        var alignment = SceneAlignment.identity
        if options.align {
            alignment = SceneAlignment.estimate(cloud, wallNormal: options.wallNormal, planes: options.planes)
            cloud = cloud.aligned(alignment)
        }
        let data: Data = switch options.format {
        case .ply: GaussianPLY.write(cloud, axes: options.plyAxes)
        case .spz: SPZ.write(cloud)
        case .glb: GLTFSplat.writeGLB(cloud)
        }
        return (data, cloud.count, alignment)
    }

    /// Writes `<name>.<ext>` into `directory` (replacing an older export).
    public static func export(_ cloud: GaussianCloud, name: String, to directory: URL, options: SplatExportOptions) throws -> Result {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let (data, splats, alignment) = encode(cloud, options: options)
        let url = directory.appendingPathComponent(name).appendingPathExtension(options.format.fileExtension)
        try data.write(to: url, options: .atomic)
        return Result(url: url, splats: splats, bytes: data.count, alignment: alignment)
    }
}
