// Pose correction after capture (E61). ARKit's poses are locally precise
// but drift over a walk; when ARKit corrects itself later, the keyframes
// already stored keep their old poses, so revisited surfaces lie twice in
// the scene (measured: 7 cm median, 24 cm max on a 3 m walk).
//
// 1. Loop candidates: keyframe pairs far apart in time that look at the same
//    place (camera centers and view directions close).
// 2. Point-to-plane ICP on the LiDAR depth (projective association) gives
//    their relative pose; weak or degenerate matches are dropped.
// 3. Pose graph: ARKit's relative poses between neighbors (odometry) plus the
//    loop edges, solved by Gauss-Newton with the first keyframe fixed. Loop
//    edges that still disagree afterwards are dropped and the graph solved
//    again.
//
// Platform independent (no simd, no ARKit), so it is tested under Linux.

import Foundation

public struct PoseRefiner: Sendable {
    public struct Input: Sendable {
        public var depth: DepthMap
        public var confidence: ConfidenceMap?
        /// Intrinsics of any resolution; scaled to the depth map.
        public var intrinsics: CameraIntrinsics
        public var cameraToWorld: Pose

        public init(depth: DepthMap, confidence: ConfidenceMap?, intrinsics: CameraIntrinsics, cameraToWorld: Pose) {
            self.depth = depth
            self.confidence = confidence
            self.intrinsics = intrinsics
            self.cameraToWorld = cameraToWorld
        }
    }

    public struct Parameters: Sendable {
        /// Least index gap of a loop pair.
        public var loopGap = 15
        public var loopDistance: Float = 0.8
        public var loopAngleDegrees: Float = 30
        public var loopsPerFrame = 2
        public var maxLoops = 400
        /// ICP: association distances (m), coarse to fine, iterations each.
        public var icpThresholds: [Float] = [0.30, 0.15, 0.08, 0.04, 0.02]
        public var icpIterations = 5
        public var minInliers = 400
        public var minInlierShare: Float = 0.5
        public var maxRMSE: Float = 0.015
        /// Least share of the smallest normal direction (no single plane).
        public var minNormalSpread: Float = 0.001
        /// Largest correction an ICP match may make to ARKit's guess.
        public var maxCorrection: Float = 0.5
        /// Uncertainty of ARKit's neighbor poses and of ICP loops.
        public var odometrySigma: (meters: Float, radians: Float) = (0.005, 0.003)
        public var loopSigma: (meters: Float, radians: Float) = (0.01, 0.005)
        public var iterations = 10
        /// The graph is solved densely (6 values per keyframe, envelope
        /// Cholesky): 600 keyframes take about 100 MB; longer scans keep ARKit's poses.
        public var maxFrames = 600
        /// Loop edges with a normalized error above this after solving are
        /// dropped. 10 rather than 3 (E61): on the 3 m scan, gate 3 threw out
        /// 18 of 65 true loops (PSNR 16.68 against 17.26 dB).
        public var outlierGate: Float = 10
        /// Cauchy scale (normalized error) for loop edges in the first solve:
        /// loops that disagree with the others lose weight instead of
        /// bending the graph; nil = plain least squares.
        public var robustScale: Float? = 2
        public init() {}
    }

    public struct Loop: Sendable {
        public var from: Int
        public var to: Int
        /// Relative pose `to`-camera from `from`-camera (ICP).
        public var relative: Pose
        public var rmse: Float
        public var inliers: Int
        /// Translation ICP changed against ARKit's relative pose (m).
        public var correction: Float
    }

    public struct Result: Sendable {
        public var poses: [Pose]
        public var candidates: Int
        public var loops: [Loop]
        /// Loop edges dropped as outliers after the first solve.
        public var rejected: Int
        /// Largest and median change of a camera center (m).
        public var maxShift: Float
        public var medianShift: Float
        public var seconds: Double
    }

    public var parameters: Parameters

    public init(parameters: Parameters = .init()) {
        self.parameters = parameters
    }

    public func refine(_ frames: [Input]) -> Result {
        let clock = ContinuousClock(), began = clock.now
        let original = frames.map(\.cameraToWorld)
        guard frames.count > parameters.loopGap, frames.count <= parameters.maxFrames else {
            return Result(poses: original, candidates: 0, loops: [], rejected: 0, maxShift: 0, medianShift: 0, seconds: 0)
        }
        let prepared = frames.map { Prepared($0) }
        let candidates = loopCandidates(original)
        var loops: [Loop] = []
        for (i, j) in candidates {
            if let loop = match(prepared, i, j) { loops.append(loop) }
        }
        var poses = solve(original, start: original, loops: loops, robust: parameters.robustScale)
        // Drop loops that disagree with the solution, then solve again.
        let kept = loops.filter { normalizedError($0, poses) <= parameters.outlierGate }
        let rejected = loops.count - kept.count
        if rejected > 0 || parameters.robustScale != nil { poses = solve(original, start: poses, loops: kept) }
        let shifts = zip(original, poses).map { $0.distance(to: $1) }.sorted()
        return Result(poses: poses, candidates: candidates.count, loops: kept, rejected: rejected,
                      maxShift: shifts.last ?? 0, medianShift: shifts[shifts.count / 2],
                      seconds: Self.seconds(began.duration(to: clock.now)))
    }

    // MARK: Loop candidates

    func loopCandidates(_ poses: [Pose]) -> [(Int, Int)] {
        let cosLimit = cos(parameters.loopAngleDegrees * .pi / 180)
        var all: [(Int, Int, Float)] = []
        for i in poses.indices {
            for j in 0..<max(0, i - parameters.loopGap + 1) {
                let distance = poses[i].distance(to: poses[j])
                guard distance < parameters.loopDistance else { continue }
                if dot(Self.forward(poses[i]), Self.forward(poses[j])) > cosLimit { all.append((i, j, distance)) }
            }
        }
        all.sort { $0.2 < $1.2 }
        var perFrame = [Int](repeating: 0, count: poses.count)
        var chosen: [(Int, Int)] = []
        for (i, j, _) in all where perFrame[i] < parameters.loopsPerFrame && perFrame[j] < parameters.loopsPerFrame * 2 {
            chosen.append((i, j))
            perFrame[i] += 1
            perFrame[j] += 1
            if chosen.count == parameters.maxLoops { break }
        }
        return chosen
    }

    static func forward(_ p: Pose) -> SIMD3<Float> { -SIMD3(p.c2.x, p.c2.y, p.c2.z) }

    // MARK: ICP

    /// Depth map as camera-space points and normals (zero where invalid).
    struct Prepared: Sendable {
        var width: Int
        var height: Int
        var k: CameraIntrinsics
        var points: [SIMD3<Float>]
        var normals: [SIMD3<Float>]
        var valid: [Bool]
        var pose: Pose

        init(_ input: Input) {
            let d = input.depth
            width = d.width
            height = d.height
            k = input.intrinsics.scaled(toWidth: d.width, height: d.height)
            pose = input.cameraToWorld
            let n = d.width * d.height
            points = .init(repeating: .zero, count: n)
            normals = .init(repeating: .zero, count: n)
            valid = .init(repeating: false, count: n)
            for y in 0..<height {
                for x in 0..<width {
                    let i = y * width + x
                    let z = d.meters[i]
                    let confident = input.confidence.map { $0.values[i] >= 2 } ?? true
                    guard z > 0.15, z < 6, confident else { continue }
                    points[i] = k.unproject(u: Float(x) + 0.5, v: Float(y) + 0.5, depth: z)
                    valid[i] = true
                }
            }
            for y in 1..<(height - 1) {
                for x in 1..<(width - 1) {
                    let i = y * width + x
                    guard valid[i], valid[i - 1], valid[i + 1], valid[i - width], valid[i + width] else { continue }
                    let z = -points[i].z
                    // No normals across depth jumps.
                    let jump = max(abs(points[i - 1].z - points[i + 1].z), abs(points[i - width].z - points[i + width].z))
                    guard jump < 0.1 * z else { continue }
                    var nrm = cross(points[i + 1] - points[i - 1], points[i - width] - points[i + width])
                    let length = (nrm * nrm).sum().squareRoot()
                    guard length > 1e-9 else { continue }
                    nrm /= length
                    if dot(nrm, points[i]) > 0 { nrm = -nrm }
                    normals[i] = nrm
                }
            }
        }

        func hasNormal(_ i: Int) -> Bool { normals[i] != .zero }
    }

    /// Relative pose `b`-camera from `a`-camera by point-to-plane ICP, or nil
    /// for a weak, degenerate or implausible match.
    func match(_ frames: [Prepared], _ a: Int, _ b: Int) -> Loop? {
        let fa = frames[a], fb = frames[b]
        let guess = fb.pose.inverse * fa.pose
        var t = guess
        var source: [SIMD3<Float>] = []
        for y in stride(from: 1, to: fa.height - 1, by: 2) {
            for x in stride(from: 1, to: fa.width - 1, by: 2) where fa.hasNormal(y * fa.width + x) {
                source.append(fa.points[y * fa.width + x])
            }
        }
        guard source.count >= parameters.minInliers else { return nil }
        var inliers = 0, associated = 0
        var sumSquares: Double = 0
        var normalSpread: Float = 0
        for threshold in parameters.icpThresholds {
            for _ in 0..<parameters.icpIterations {
                var h = [Double](repeating: 0, count: 36), g = [Double](repeating: 0, count: 6)
                var nn = [Double](repeating: 0, count: 9)
                inliers = 0
                associated = 0
                sumSquares = 0
                for p in source {
                    let q0 = t.transform(p)
                    guard let uv = fb.k.project(q0) else { continue }
                    let u = Int(uv.x), v = Int(uv.y)
                    guard u >= 0, v >= 0, u < fb.width, v < fb.height else { continue }
                    let j = v * fb.width + u
                    guard fb.hasNormal(j) else { continue }
                    associated += 1
                    let n = fb.normals[j]
                    let r = dot(n, q0 - fb.points[j])
                    guard abs(r) < threshold else { continue }
                    inliers += 1
                    sumSquares += Double(r * r)
                    let c = cross(q0, n)
                    let jac = [Double(c.x), Double(c.y), Double(c.z), Double(n.x), Double(n.y), Double(n.z)]
                    // Huber weight at a third of the threshold.
                    let w = abs(r) < threshold / 3 ? 1.0 : Double(threshold / 3 / abs(r))
                    for row in 0..<6 {
                        g[row] += w * jac[row] * Double(r)
                        for col in row..<6 { h[row * 6 + col] += w * jac[row] * jac[col] }
                    }
                    let nv = [Double(n.x), Double(n.y), Double(n.z)]
                    for row in 0..<3 { for col in 0..<3 { nn[row * 3 + col] += nv[row] * nv[col] } }
                }
                guard inliers >= 6 else { return nil }
                for row in 0..<6 { for col in 0..<row { h[row * 6 + col] = h[col * 6 + row] } }
                normalSpread = Float(Self.smallestEigenvalue(nn) / Double(inliers))
                guard let delta = Self.solve(h, g.map { -$0 }, size: 6) else { return nil }
                let d = delta.map { Float($0) }
                let step = Pose.exp(rotation: SIMD3(d[0], d[1], d[2]), translation: SIMD3(d[3], d[4], d[5]))
                t = step * t
                if d.map(abs).max()! < 1e-5 { break }
            }
        }
        let rmse = Float((sumSquares / Double(max(inliers, 1))).squareRoot())
        let correction = t.distance(to: guess)
        guard inliers >= parameters.minInliers,
              Float(inliers) >= parameters.minInlierShare * Float(max(associated, 1)),
              rmse <= parameters.maxRMSE,
              normalSpread >= parameters.minNormalSpread,
              correction <= parameters.maxCorrection else { return nil }
        return Loop(from: a, to: b, relative: t, rmse: rmse, inliers: inliers, correction: correction)
    }

    // MARK: Pose graph

    struct Edge {
        var i: Int
        var j: Int
        /// Measured pose of j's camera in i's camera frame.
        var measured: Pose
        var sigma: (meters: Float, radians: Float)
    }

    /// Gauss-Newton on left perturbations of every camera-to-world pose,
    /// the first fixed. Edge error: rotation vector and translation of
    /// measured⁻¹ · Ti⁻¹ · Tj, scaled by the edge's sigmas.
    /// `initial`: ARKit's poses (odometry edges), `start`: where to begin.
    func solve(_ initial: [Pose], start: [Pose], loops: [Loop], robust: Float? = nil) -> [Pose] {
        guard !loops.isEmpty else { return start }
        var edges: [Edge] = []
        for i in initial.indices.dropLast() {
            edges.append(Edge(i: i, j: i + 1, measured: initial[i].inverse * initial[i + 1], sigma: parameters.odometrySigma))
        }
        for loop in loops {
            // loop.relative maps `from`-camera points into `to`-camera: pose of `from` in `to`.
            edges.append(Edge(i: loop.to, j: loop.from, measured: loop.relative, sigma: parameters.loopSigma))
        }
        var poses = start
        let n = poses.count, size = 6 * n
        for _ in 0..<parameters.iterations {
            var h = [Double](repeating: 0, count: size * size)
            var g = [Double](repeating: 0, count: size)
            for (index, e) in edges.enumerated() {
                var r = Self.error(e, poses[e.i], poses[e.j])
                // Cauchy weight for loop edges (iteratively reweighted).
                var scale: Float = 1
                if let c = robust, index >= n - 1 {
                    let e2 = r.map { $0 * $0 }.reduce(0, +) / 6
                    scale = (1 / (1 + e2 / (c * c))).squareRoot()
                }
                // Numerical Jacobian for the 12 parameters of the two poses.
                var jac = [[Double]](repeating: [Double](repeating: 0, count: 6), count: 12)
                let eps: Float = 1e-4
                for k in 0..<12 {
                    var d = [Float](repeating: 0, count: 6)
                    d[k % 6] = eps
                    let step = Pose.exp(rotation: SIMD3(d[0], d[1], d[2]), translation: SIMD3(d[3], d[4], d[5]))
                    let ri = k < 6 ? step * poses[e.i] : poses[e.i]
                    let rj = k < 6 ? poses[e.j] : step * poses[e.j]
                    let rp = Self.error(e, ri, rj)
                    for m in 0..<6 { jac[k][m] = Double(scale * (rp[m] - r[m])) / Double(eps) }
                }
                r = r.map { $0 * scale }
                let blocks = [e.i, e.j]
                for (bi, ni) in blocks.enumerated() {
                    for a in 0..<6 {
                        let ka = bi * 6 + a
                        var ga = 0.0
                        for m in 0..<6 { ga += jac[ka][m] * Double(r[m]) }
                        g[ni * 6 + a] += ga
                        for (bj, nj) in blocks.enumerated() {
                            for b in 0..<6 {
                                let kb = bj * 6 + b
                                var v = 0.0
                                for m in 0..<6 { v += jac[ka][m] * jac[kb][m] }
                                h[(ni * 6 + a) * size + nj * 6 + b] += v
                            }
                        }
                    }
                }
            }
            // Fix the first pose; light damping keeps the system positive definite.
            for a in 0..<6 { h[a * size + a] += 1e12 }
            for a in 0..<size { h[a * size + a] *= 1 + 1e-6; h[a * size + a] += 1e-9 }
            guard let delta = Self.solve(h, g.map { -$0 }, size: size) else { break }
            var largest = 0.0
            for i in 0..<n {
                let d = (0..<6).map { Float(delta[i * 6 + $0]) }
                largest = max(largest, Double(d.map(abs).max()!))
                poses[i] = Pose.exp(rotation: SIMD3(d[0], d[1], d[2]), translation: SIMD3(d[3], d[4], d[5])) * poses[i]
            }
            if largest < 1e-5 { break }
        }
        return poses
    }

    /// Whitened error of an edge (6 values).
    static func error(_ e: Edge, _ ti: Pose, _ tj: Pose) -> [Float] {
        let residual = e.measured.inverse * (ti.inverse * tj)
        let w = rotationVector(residual)
        let t = residual.translation
        return [w.x / e.sigma.radians, w.y / e.sigma.radians, w.z / e.sigma.radians,
                t.x / e.sigma.meters, t.y / e.sigma.meters, t.z / e.sigma.meters]
    }

    func normalizedError(_ loop: Loop, _ poses: [Pose]) -> Float {
        let e = Edge(i: loop.to, j: loop.from, measured: loop.relative, sigma: parameters.loopSigma)
        let r = Self.error(e, poses[e.i], poses[e.j])
        return (r.map { $0 * $0 }.reduce(0, +) / 6).squareRoot()
    }

    // MARK: Math

    /// Rotation vector (axis times angle) of a pose's rotation.
    static func rotationVector(_ p: Pose) -> SIMD3<Float> {
        let trace = p.c0.x + p.c1.y + p.c2.z
        let angle = acos(min(max((trace - 1) / 2, -1), 1))
        let v = SIMD3(p.c1.z - p.c2.y, p.c2.x - p.c0.z, p.c0.y - p.c1.x)
        if angle < 1e-4 { return v * 0.5 }
        return v * (angle / (2 * sin(angle)))
    }

    /// Smallest eigenvalue of a symmetric 3x3 matrix (row-major).
    static func smallestEigenvalue(_ m: [Double]) -> Double {
        let a = m[0], b = m[4], c = m[8], d = m[1], e = m[5], f = m[2]
        let p1 = d * d + e * e + f * f
        let q = (a + b + c) / 3
        if p1 < 1e-18 { return min(a, b, c) }
        let p2 = (a - q) * (a - q) + (b - q) * (b - q) + (c - q) * (c - q) + 2 * p1
        let p = (p2 / 6).squareRoot()
        let b00 = (a - q) / p, b11 = (b - q) / p, b22 = (c - q) / p, b01 = d / p, b12 = e / p, b02 = f / p
        let det = b00 * (b11 * b22 - b12 * b12) - b01 * (b01 * b22 - b12 * b02) + b02 * (b01 * b12 - b11 * b02)
        let phi = acos(min(max(det / 2, -1), 1)) / 3
        return q + 2 * p * cos(phi + 2 * Double.pi / 3)
    }

    /// Solves the symmetric positive definite system `a x = b` (Cholesky); nil if not positive definite.
    /// Envelope form: entries left of a row's first nonzero stay zero, so the
    /// banded pose graph (neighbors plus a few loops) is solved in a fraction
    /// of the dense time.
    static func solve(_ a: [Double], _ b: [Double], size n: Int) -> [Double]? {
        var l = a
        var first = [Int](repeating: 0, count: n)
        for i in 0..<n {
            var f = i
            for j in 0..<i where l[i * n + j] != 0 { f = j; break }
            first[i] = f
        }
        for j in 0..<n {
            var s = l[j * n + j]
            for k in first[j]..<j { s -= l[j * n + k] * l[j * n + k] }
            guard s > 0 else { return nil }
            let d = s.squareRoot()
            l[j * n + j] = d
            for i in (j + 1)..<max(j + 1, n) where first[i] <= j {
                var t = l[i * n + j]
                for k in max(first[i], first[j])..<j { t -= l[i * n + k] * l[j * n + k] }
                l[i * n + j] = t / d
            }
        }
        var y = b
        for i in 0..<n {
            var s = y[i]
            for k in first[i]..<i { s -= l[i * n + k] * y[k] }
            y[i] = s / l[i * n + i]
        }
        for i in stride(from: n - 1, through: 0, by: -1) {
            var s = y[i]
            for k in (i + 1)..<max(i + 1, n) { s -= l[k * n + i] * y[k] }
            y[i] = s / l[i * n + i]
        }
        return y
    }

    static func seconds(_ d: Duration) -> Double {
        Double(d.components.seconds) + Double(d.components.attoseconds) / 1e18
    }
}
