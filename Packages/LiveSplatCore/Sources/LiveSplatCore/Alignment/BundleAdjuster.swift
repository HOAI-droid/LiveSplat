// Bundle adjustment with LiDAR depth and ARKit priors.
//
// Unknowns: one camera pose per keyframe, one 3D point per feature track and
// two values shared by all cameras (focal scale, first radial distortion
// term). Residuals: pixel error of every observation, LiDAR depth of every
// observation (keeps the metric scale), ARKit's relative pose between
// consecutive keyframes (carries blank walls where no features exist) and a
// very weak pull towards ARKit's absolute pose (fixes the gauge, so the
// scene stays level).
//
// Levenberg-Marquardt; points are eliminated (Schur complement), the reduced
// camera system is stored as 6 x 6 blocks of cameras that share points and
// solved by conjugate gradients.

import Foundation

struct BundleAdjuster: Sendable {
    struct Observation: Sendable {
        var camera: Int
        var pixel: SIMD2<Float>
        var depth: Float
    }

    struct Camera: Sendable {
        var worldToCamera: Pose
        var intrinsics: CameraIntrinsics
    }

    struct Parameters: Sendable {
        /// Cauchy scale of the pixel error, coarse to fine.
        var pixelScales: [Double] = [6, 3, 1.5]
        var iterationsPerScale = 8
        /// LiDAR depth error: constant plus share of the depth.
        var depthSigma: (Double, Double) = (0.01, 0.01)
        /// ARKit's relative pose between consecutive keyframes.
        var relativeSigma: (meters: Double, radians: Double) = (0.02, 0.01)
        /// Growth of the relative sigma with the distance walked (m per m).
        var relativeGrowth = 0.02
        /// Pull towards ARKit's absolute pose.
        var absoluteSigma: (meters: Double, radians: Double) = (0.5, 0.1)
        var refineIntrinsics = false
        var conjugateGradientSteps = 500
    }

    struct Solution: Sendable {
        var worldToCamera: [Pose]
        var points: [SIMD3<Double>]
        var focalScale: Double
        var radial: Double
        /// Median pixel error over all observations before and after.
        var medianBefore: Double
        var medianAfter: Double
    }

    var parameters = Parameters()

    /// Rigid transform in double precision.
    struct Rigid: Sendable {
        var x: SIMD3<Double>, y: SIMD3<Double>, z: SIMD3<Double>, t: SIMD3<Double> // columns
        init(_ p: Pose) {
            func d(_ v: SIMD4<Float>) -> SIMD3<Double> { SIMD3(Double(v.x), Double(v.y), Double(v.z)) }
            x = d(p.c0); y = d(p.c1); z = d(p.c2); t = d(p.c3)
        }
        init(x: SIMD3<Double>, y: SIMD3<Double>, z: SIMD3<Double>, t: SIMD3<Double>) { self.x = x; self.y = y; self.z = z; self.t = t }
        @inline(__always) func rotate(_ v: SIMD3<Double>) -> SIMD3<Double> { x * v.x + y * v.y + z * v.z }
        @inline(__always) func apply(_ v: SIMD3<Double>) -> SIMD3<Double> { rotate(v) + t }
        @inline(__always) func inverseRotate(_ v: SIMD3<Double>) -> SIMD3<Double> { SIMD3((x * v).sum(), (y * v).sum(), (z * v).sum()) }
        var inverse: Rigid {
            Rigid(x: SIMD3(x.x, y.x, z.x), y: SIMD3(x.y, y.y, z.y), z: SIMD3(x.z, y.z, z.z), t: -inverseRotate(t))
        }
        static func * (a: Rigid, b: Rigid) -> Rigid { Rigid(x: a.rotate(b.x), y: a.rotate(b.y), z: a.rotate(b.z), t: a.apply(b.t)) }
        static func exp(_ w: SIMD3<Double>, _ v: SIMD3<Double>) -> Rigid {
            let angle = (w * w).sum().squareRoot()
            func r(_ e: SIMD3<Double>) -> SIMD3<Double> {
                guard angle > 1e-14 else { return e + cross3(w, e) }
                let k = w / angle
                return e * cos(angle) + cross3(k, e) * sin(angle) + k * ((k * e).sum() * (1 - cos(angle)))
            }
            return Rigid(x: r([1, 0, 0]), y: r([0, 1, 0]), z: r([0, 0, 1]), t: v)
        }
        /// Rotation vector and translation.
        var log: (SIMD3<Double>, SIMD3<Double>) {
            let c = min(max((x.x + y.y + z.z - 1) / 2, -1), 1), angle = acos(c)
            let v = SIMD3(y.z - z.y, z.x - x.z, x.y - y.x)
            return (angle < 1e-7 ? v * 0.5 : v * (angle / (2 * sin(angle))), t)
        }
        /// Gram-Schmidt against drift from many small updates.
        mutating func orthonormalize() {
            x /= (x * x).sum().squareRoot()
            y -= x * (x * y).sum()
            y /= (y * y).sum().squareRoot()
            z = Self.cross3(x, y)
        }
        var pose: Pose {
            func f(_ v: SIMD3<Double>, _ w: Float) -> SIMD4<Float> { SIMD4(Float(v.x), Float(v.y), Float(v.z), w) }
            return Pose(c0: f(x, 0), c1: f(y, 0), c2: f(z, 0), c3: f(t, 1))
        }
        @inline(__always) static func cross3(_ a: SIMD3<Double>, _ b: SIMD3<Double>) -> SIMD3<Double> {
            SIMD3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x)
        }
    }

    private struct Prior {
        var i: Int            // previous camera, or -1 for an absolute prior
        var j: Int
        var measured: Rigid   // pose of j relative to i (camera j from camera i), or absolute world-to-camera
        var weight: (rotation: Double, translation: Double) // 1 / sigma
    }

    /// Linearized system at the current estimate.
    private final class System: @unchecked Sendable {
        let cameras: Int
        let globals: Int
        var size: Int { cameras * 6 + globals }
        /// Per observation: Jcᵀ W Jp, 8 x 3 (6 pose rows, 2 global rows).
        var w: [SIMD3<Double>]
        /// Per point: inverse of the damped 3 x 3 block (xx xy xz yy yz zz) and gradient.
        var vInverse: [(SIMD3<Double>, SIMD3<Double>)]
        var gp: [SIMD3<Double>]
        /// Camera blocks 8 x 8 per camera (pose and its coupling to the globals), row-major.
        var u: [Double]
        var gc: [Double]
        /// Prior coupling between consecutive cameras: 6 x 6 blocks.
        var links: [(Int, Int, [Double])] = []
        init(cameras: Int, globals: Int, observations: Int, points: Int) {
            self.cameras = cameras
            self.globals = globals
            w = .init(repeating: .zero, count: observations * 8)
            vInverse = .init(repeating: (.zero, .zero), count: points)
            gp = .init(repeating: .zero, count: points)
            u = .init(repeating: 0, count: cameras * 64)
            gc = .init(repeating: 0, count: cameras * 6 + globals)
        }
    }

    @inline(__always) private static func symmetric(_ m: (SIMD3<Double>, SIMD3<Double>), _ v: SIMD3<Double>) -> SIMD3<Double> {
        // m.0 = (xx, xy, xz), m.1 = (yy, yz, zz)
        SIMD3((m.0 * v).sum(), m.0.y * v.x + m.1.x * v.y + m.1.y * v.z, m.0.z * v.x + m.1.y * v.y + m.1.z * v.z)
    }

    private static func inverse(_ a: SIMD3<Double>, _ b: SIMD3<Double>) -> (SIMD3<Double>, SIMD3<Double>) {
        let c00 = b.x * b.z - b.y * b.y, c01 = a.z * b.y - a.y * b.z, c02 = a.y * b.y - a.z * b.x
        let det = a.x * c00 + a.y * c01 + a.z * c02
        guard det > 1e-300 else { return (.zero, .zero) }
        return (SIMD3(c00, c01, c02) / det, SIMD3(a.x * b.z - a.z * a.z, a.y * a.z - a.x * b.y, a.x * b.x - a.y * a.y) / det)
    }

    /// `tracks[p]`: observations of point p. Cameras are in capture order;
    /// `breaks`: first cameras of further recordings, whose motion from the camera before is unknown.
    func solve(cameras input: [Camera], reference: [Pose], breaks: Set<Int> = [], points start: [SIMD3<Double>], tracks: [[Observation]]) -> Solution {
        let p = parameters
        let n = input.count
        var poses = input.map { Rigid($0.worldToCamera) }
        var points = start
        var globals = SIMD2<Double>(0, 0) // focal scale - 1, radial term
        let observations = tracks.flatMap { $0 }
        let firstObservation = tracks.reduce(into: [0]) { $0.append($0.last! + $1.count) }
        let ks = input.map { k -> SIMD4<Double> in SIMD4(Double(k.intrinsics.fx), Double(k.intrinsics.fy), Double(k.intrinsics.cx), Double(k.intrinsics.cy)) }

        var collected: [Prior] = []
        let arkit = reference.map { Rigid($0.inverse) } // reference is camera-to-world
        for j in 0..<n {
            collected.append(Prior(i: -1, j: j, measured: arkit[j], weight: (1 / p.absoluteSigma.radians, 1 / p.absoluteSigma.meters)))
            if j > 0, !breaks.contains(j) {
                let moved = Double(reference[j].distance(to: reference[j - 1]))
                collected.append(Prior(i: j - 1, j: j, measured: arkit[j] * arkit[j - 1].inverse,
                                    weight: (1 / (p.relativeSigma.radians + 0.01 * moved), 1 / (p.relativeSigma.meters + p.relativeGrowth * moved))))
            }
        }

        let priors = collected

        /// Pixel and depth residual of an observation; nil behind the camera.
        @Sendable func residual(_ o: Observation, _ c: SIMD3<Double>, _ g: SIMD2<Double>) -> SIMD3<Double>? {
            let d = -c.z
            guard d > 0.05 else { return nil }
            let k = ks[o.camera], a = c.x / d, b = c.y / d
            let s = (1 + g.x) * (1 + g.y * (a * a + b * b))
            let sigma = p.depthSigma.0 + p.depthSigma.1 * Double(o.depth)
            return SIMD3(k.x * s * a + k.z - Double(o.pixel.x), -k.y * s * b + k.w - Double(o.pixel.y),
                         o.depth > 0 ? (d - Double(o.depth)) / sigma : 0)
        }
        // Robust costs: Cauchy on the pixel error (scale c) and on the depth error.
        @Sendable func cost(_ poses: [Rigid], _ points: [SIMD3<Double>], _ g: SIMD2<Double>, _ c: Double) -> Double {
            let dc = Self.depthScale(c)
            let parts = parallelMap(chunks(points.count).count) { part -> Double in
                var sum = 0.0
                for q in chunks(points.count)[part] {
                    for k in firstObservation[q]..<firstObservation[q + 1] {
                        let o = observations[k]
                        guard let r = residual(o, poses[o.camera].apply(points[q]), g) else { sum += 20; continue }
                        sum += c * c * log(1 + (r.x * r.x + r.y * r.y) / (c * c)) + dc * dc * log(1 + r.z * r.z / (dc * dc))
                    }
                }
                return sum
            }
            var sum = parts.reduce(0, +)
            for prior in priors {
                let e = Self.priorError(prior, poses)
                sum += (e.0 * e.0).sum() + (e.1 * e.1).sum()
            }
            sum += g.x * g.x * 1e4 + g.y * g.y * 1e2
            return sum
        }
        func median(_ poses: [Rigid], _ points: [SIMD3<Double>], _ g: SIMD2<Double>) -> Double {
            var e: [Double] = []
            for q in points.indices {
                for k in firstObservation[q]..<firstObservation[q + 1] {
                    let o = observations[k]
                    if let r = residual(o, poses[o.camera].apply(points[q]), g) { e.append((r.x * r.x + r.y * r.y).squareRoot()) }
                }
            }
            e.sort()
            return e.isEmpty ? 0 : e[e.count / 2]
        }

        let medianBefore = median(poses, points, globals)
        var lambda = 1e-4
        for (stage, scale) in p.pixelScales.enumerated() {
            // The camera model joins last: with wrong poses it would explain their error.
            let globalCount = p.refineIntrinsics && stage == p.pixelScales.count - 1 ? 2 : 0
            var current = cost(poses, points, globals, scale)
            for _ in 0..<p.iterationsPerScale {
                // Snapshots for the parallel closures.
                let (ps, xs, gs) = (poses, points, globals)
                var accepted = false, small = false
                for _ in 0..<5 {
                    let system = linearize(poses: ps, points: xs, globals: gs, observations: observations, first: firstObservation, ks: ks,
                                           priors: priors, scale: scale, lambda: lambda, globalCount: globalCount)
                    let dc = conjugateGradients(system, observations: observations, first: firstObservation, steps: p.conjugateGradientSteps)
                    // Back substitution for the points.
                    let dp = Self.backSubstitute(system, dc, observations: observations, first: firstObservation, n: n)
                    var nextPoses = ps
                    for i in 0..<n {
                        nextPoses[i] = Rigid.exp(SIMD3(dc[i * 6], dc[i * 6 + 1], dc[i * 6 + 2]), SIMD3(dc[i * 6 + 3], dc[i * 6 + 4], dc[i * 6 + 5])) * ps[i]
                        nextPoses[i].orthonormalize()
                    }
                    var nextPoints = xs
                    for i in nextPoints.indices { nextPoints[i] += dp[i] }
                    let nextGlobals = globalCount > 0 ? gs + SIMD2(dc[n * 6], dc[n * 6 + 1]) : gs
                    let value = cost(nextPoses, nextPoints, nextGlobals, scale)
                    if value < current {
                        small = current - value < 1e-5 * current
                        current = value
                        poses = nextPoses; points = nextPoints; globals = nextGlobals
                        lambda = max(lambda / 5, 1e-9)
                        accepted = true
                        break
                    }
                    lambda = min(lambda * 8, 1e6)
                }
                if !accepted || small { break }
            }
        }
        return Solution(worldToCamera: poses.map(\.pose), points: points, focalScale: 1 + globals.x, radial: globals.y,
                        medianBefore: medianBefore, medianAfter: median(poses, points, globals))
    }

    /// Cauchy scale of the depth error (in sigmas) that goes with a pixel scale.
    private static func depthScale(_ pixels: Double) -> Double { max(1, pixels / 1.5) }

    /// Whitened error of a pose prior: rotation vector and translation.
    private static func priorError(_ prior: Prior, _ poses: [Rigid]) -> (SIMD3<Double>, SIMD3<Double>) {
        let actual = prior.i < 0 ? poses[prior.j] : poses[prior.j] * poses[prior.i].inverse
        let e = (actual * prior.measured.inverse).log
        return (e.0 * prior.weight.rotation, e.1 * prior.weight.translation)
    }

    private func linearize(poses: [Rigid], points: [SIMD3<Double>], globals g: SIMD2<Double>, observations: [Observation], first: [Int],
                           ks: [SIMD4<Double>], priors: [Prior], scale c: Double, lambda: Double, globalCount: Int) -> System {
        let n = poses.count
        let system = System(cameras: n, globals: globalCount, observations: observations.count, points: points.count)
        let ranges = chunks(points.count)
        let p = parameters, dc = Self.depthScale(c)
        struct Part { var u: [Double]; var gc: [Double] }
        let parts = system.w.withUnsafeMutableBufferPointer { w -> [Part] in
            system.vInverse.withUnsafeMutableBufferPointer { vInverse in
                system.gp.withUnsafeMutableBufferPointer { gp in
                    nonisolated(unsafe) let w = w, vInverse = vInverse, gp = gp
                    return parallelMap(ranges.count) { part -> Part in
                        var u = [Double](repeating: 0, count: n * 64), gc = [Double](repeating: 0, count: n * 8)
                        for q in ranges[part] {
                            var v0 = SIMD3<Double>.zero, v1 = SIMD3<Double>.zero, grad = SIMD3<Double>.zero
                            for k in first[q]..<first[q + 1] {
                                let o = observations[k], pose = poses[o.camera]
                                for m in 0..<8 { w[k * 8 + m] = .zero }
                                let x = pose.apply(points[q]), d = -x.z
                                guard d > 0.05 else { continue }
                                let kk = ks[o.camera], a = x.x / d, b = x.y / d, r2 = a * a + b * b
                                let f = 1 + g.x, radial = 1 + g.y * r2, s = f * radial
                                let ru = kk.x * s * a + kk.z - Double(o.pixel.x), rv = -kk.y * s * b + kk.w - Double(o.pixel.y)
                                let sigma = p.depthSigma.0 + p.depthSigma.1 * Double(o.depth)
                                let rd = o.depth > 0 ? (d - Double(o.depth)) / sigma : 0
                                // IRLS weights (Cauchy).
                                let wp = 1 / (1 + (ru * ru + rv * rv) / (c * c)), wd = o.depth > 0 ? 1 / (1 + rd * rd / (dc * dc)) : 0
                                // d(a, b)/dx and d(u, v)/d(a, b) with distortion.
                                let da = SIMD3(1 / d, 0, a / d), db = SIMD3(0, 1 / d, b / d)
                                let g2 = 2 * f * g.y
                                let ju = da * (kk.x * (s + g2 * a * a)) + db * (kk.x * g2 * a * b)
                                let jv = da * (-kk.y * g2 * a * b) + db * (-kk.y * (s + g2 * b * b))
                                let jd = SIMD3(0, 0, -1 / sigma)
                                for (j, r, weight, jf, jr) in [(ju, ru, wp, kk.x * radial * a, kk.x * f * r2 * a),
                                                               (jv, rv, wp, -kk.y * radial * b, -kk.y * f * r2 * b), (jd, rd, wd, 0.0, 0.0)] {
                                    let jp = pose.inverseRotate(j)            // to the world point
                                    let rot = Rigid.cross3(x, j)              // left rotation: j · (w × x)
                                    let jc = (rot.x, rot.y, rot.z, j.x, j.y, j.z, jf, jr)
                                    v0 += SIMD3(jp.x * jp.x, jp.x * jp.y, jp.x * jp.z) * weight
                                    v1 += SIMD3(jp.y * jp.y, jp.y * jp.z, jp.z * jp.z) * weight
                                    grad += jp * (weight * r)
                                    withUnsafeBytes(of: jc) { raw in
                                        let j = raw.bindMemory(to: Double.self)
                                        for m in 0..<8 {
                                            let jm = j[m] * weight
                                            w[k * 8 + m] += jp * jm
                                            gc[o.camera * 8 + m] += jm * r
                                            for l in 0..<8 { u[o.camera * 64 + m * 8 + l] += jm * j[l] }
                                        }
                                    }
                                }
                            }
                            v0.x += lambda * v0.x + 1e-9; v1.x += lambda * v1.x + 1e-9; v1.z += lambda * v1.z + 1e-9
                            vInverse[q] = Self.inverse(v0, v1)
                            gp[q] = grad
                        }
                        return Part(u: u, gc: gc)
                    }
                }
            }
        }
        for part in parts {
            for i in part.u.indices { system.u[i] += part.u[i] }
            for i in 0..<n {
                for m in 0..<6 { system.gc[i * 6 + m] += part.gc[i * 8 + m] }
                for m in 0..<globalCount { system.gc[n * 6 + m] += part.gc[i * 8 + 6 + m] }
            }
        }
        if globalCount > 0 {
            // Weak priors: 1 % focal scale, 0.1 radial.
            system.gc[n * 6] += 1e4 * g.x
            system.gc[n * 6 + 1] += 1e2 * g.y
        }
        for prior in priors { Self.addPrior(prior, poses, to: system) }
        for i in 0..<n { for m in 0..<6 { system.u[i * 64 + m * 9] *= 1 + lambda; system.u[i * 64 + m * 9] += 1e-9 } }
        return system
    }

    private static func addPrior(_ prior: Prior, _ poses: [Rigid], to s: System) {
        let e0 = priorError(prior, poses)
        let r = [e0.0.x, e0.0.y, e0.0.z, e0.1.x, e0.1.y, e0.1.z]
        // Numerical Jacobian; six values per pose, a few hundred priors.
        func jacobian(_ index: Int) -> [Double] {
            var j = [Double](repeating: 0, count: 36)
            let h = 1e-6
            let own = poses[index]
            for m in 0..<6 {
                var d = [0.0, 0, 0, 0, 0, 0]
                d[m] = h
                let moved = Rigid.exp(SIMD3(d[0], d[1], d[2]), SIMD3(d[3], d[4], d[5])) * own
                let e = priorError(prior, i: index == prior.i ? moved : (prior.i < 0 ? own : poses[prior.i]), j: index == prior.j ? moved : poses[prior.j])
                let v = [e.0.x, e.0.y, e.0.z, e.1.x, e.1.y, e.1.z]
                for row in 0..<6 { j[row * 6 + m] = (v[row] - r[row]) / h }
            }
            return j
        }
        let jj = jacobian(prior.j)
        func add(_ a: [Double], _ camera: Int) {
            for m in 0..<6 {
                for row in 0..<6 { s.gc[camera * 6 + m] += a[row * 6 + m] * r[row] }
                for l in 0..<6 {
                    var v = 0.0
                    for row in 0..<6 { v += a[row * 6 + m] * a[row * 6 + l] }
                    s.u[camera * 64 + m * 8 + l] += v
                }
            }
        }
        add(jj, prior.j)
        guard prior.i >= 0 else { return }
        let ji = jacobian(prior.i)
        add(ji, prior.i)
        var block = [Double](repeating: 0, count: 36)
        for m in 0..<6 { for l in 0..<6 { for row in 0..<6 { block[m * 6 + l] += ji[row * 6 + m] * jj[row * 6 + l] } } }
        s.links.append((prior.i, prior.j, block))
    }

    private static func priorError(_ prior: Prior, i: Rigid, j: Rigid) -> (SIMD3<Double>, SIMD3<Double>) {
        var p = prior
        p.j = 1
        if prior.i >= 0 { p.i = 0 }
        return priorError(p, [i, j])
    }

    /// Reduced camera system S = U - W V⁻¹ Wᵀ in block rows: camera blocks
    /// i <= j, a dense border for the globals.
    private struct Reduced: Sendable {
        var pairs: [(Int, Int)] = []     // block -> cameras (i <= j)
        var blocks: [Double] = []        // 36 per pair
        var border: [Double]             // cameras x 6 x globals
        var corner: [Double]             // globals x globals
        var right: [Double]
    }

    private func reduce(_ s: System, observations: [Observation], first: [Int]) -> Reduced {
        let n = s.cameras, globals = s.globals
        // Which camera pairs share a point, or a prior.
        var index = [Int32](repeating: -1, count: n * n)
        var out = Reduced(border: .init(repeating: 0, count: n * 6 * globals), corner: .init(repeating: 0, count: globals * globals), right: s.gc.map { -$0 })
        func block(_ i: Int, _ j: Int) -> Int {
            if index[i * n + j] < 0 { index[i * n + j] = Int32(out.pairs.count); out.pairs.append((i, j)) }
            return Int(index[i * n + j])
        }
        for i in 0..<n { _ = block(i, i) }
        for (i, j, _) in s.links { _ = block(min(i, j), max(i, j)) }
        for q in s.gp.indices {
            for a in first[q]..<first[q + 1] { for b in a..<first[q + 1] {
                let i = observations[a].camera, j = observations[b].camera
                _ = block(min(i, j), max(i, j))
            } }
        }
        out.blocks = .init(repeating: 0, count: out.pairs.count * 36)
        let lookup = index, count = out.pairs.count, ranges = chunks(s.gp.count)
        let parts = parallelMap(ranges.count) { part -> ([Double], [Double], [Double], [Double]) in
            var blocks = [Double](repeating: 0, count: count * 36), border = [Double](repeating: 0, count: n * 6 * globals)
            var corner = [Double](repeating: 0, count: globals * globals), right = [Double](repeating: 0, count: n * 6 + globals)
            for q in ranges[part] {
                let v = s.vInverse[q], reducedPoint = Self.symmetric(v, s.gp[q])
                for a in first[q]..<first[q + 1] {
                    let i = observations[a].camera
                    for m in 0..<(6 + globals) {
                        let wm = s.w[a * 8 + m], y = Self.symmetric(v, wm)
                        right[m < 6 ? i * 6 + m : n * 6 + m - 6] += (wm * reducedPoint).sum()
                        for b in first[q]..<first[q + 1] {
                            let j = observations[b].camera
                            if m < 6 {
                                if i <= j {
                                    let o = Int(lookup[i * n + j]) * 36 + m * 6
                                    for l in 0..<6 { blocks[o + l] -= (y * s.w[b * 8 + l]).sum() }
                                }
                                for l in 0..<globals { border[(i * 6 + m) * globals + l] -= (y * s.w[b * 8 + 6 + l]).sum() }
                            } else {
                                for l in 0..<globals { corner[(m - 6) * globals + l] -= (y * s.w[b * 8 + 6 + l]).sum() }
                            }
                        }
                    }
                }
            }
            return (blocks, border, corner, right)
        }
        for p in parts {
            for i in p.0.indices { out.blocks[i] += p.0[i] }
            for i in p.1.indices { out.border[i] += p.1[i] }
            for i in p.2.indices { out.corner[i] += p.2[i] }
            for i in p.3.indices { out.right[i] += p.3[i] }
        }
        for i in 0..<n {
            let o = Int(lookup[i * n + i]) * 36
            for m in 0..<6 {
                for l in 0..<6 { out.blocks[o + m * 6 + l] += s.u[i * 64 + m * 8 + l] }
                for l in 0..<globals { out.border[(i * 6 + m) * globals + l] += s.u[i * 64 + m * 8 + 6 + l] }
            }
            for m in 0..<globals { for l in 0..<globals { out.corner[m * globals + l] += s.u[i * 64 + (6 + m) * 8 + 6 + l] } }
        }
        if globals > 0 { out.corner[0] += 1e4; out.corner[3] += 1e2 }
        for (i, j, b) in s.links {
            let o = Int(lookup[min(i, j) * n + max(i, j)]) * 36
            for m in 0..<6 { for l in 0..<6 { out.blocks[o + m * 6 + l] += i < j ? b[m * 6 + l] : b[l * 6 + m] } }
        }
        return out
    }

    /// Solves S dc = right by conjugate gradients with block-diagonal preconditioning.
    private func conjugateGradients(_ system: System, observations: [Observation], first: [Int], steps: Int) -> [Double] {
        let n = system.cameras, size = system.size, globals = system.globals
        let s = reduce(system, observations: observations, first: first)
        func multiply(_ x: [Double]) -> [Double] {
            var y = [Double](repeating: 0, count: size)
            x.withUnsafeBufferPointer { x in y.withUnsafeMutableBufferPointer { y in s.blocks.withUnsafeBufferPointer { b in
                for (k, (i, j)) in s.pairs.enumerated() {
                    let o = k * 36, r = i * 6, c = j * 6
                    for m in 0..<6 {
                        var v = 0.0
                        let row = o + m * 6, xm = x[r + m]
                        for l in 0..<6 {
                            v += b[row + l] * x[c + l]
                            if i != j { y[c + l] += b[row + l] * xm }
                        }
                        y[r + m] += v
                    }
                }
                for i in 0..<(n * 6) { for l in 0..<globals {
                    y[i] += s.border[i * globals + l] * x[n * 6 + l]
                    y[n * 6 + l] += s.border[i * globals + l] * x[i]
                } }
                for m in 0..<globals { for l in 0..<globals { y[n * 6 + m] += s.corner[m * globals + l] * x[n * 6 + l] } }
            } } }
            return y
        }
        // The first n pairs are the diagonal blocks.
        let factors = (0..<n).map { Self.cholesky(Array(s.blocks[($0 * 36)..<($0 * 36 + 36)])) }
        func precondition(_ r: [Double]) -> [Double] {
            var z = r
            for i in 0..<n { Self.solve(factors[i], &z, i * 6) }
            for m in 0..<globals { z[n * 6 + m] = r[n * 6 + m] / max(s.corner[m * globals + m], 1e-9) }
            return z
        }
        var x = [Double](repeating: 0, count: size), r = s.right
        var z = precondition(r), d = z
        func inner(_ a: [Double], _ b: [Double]) -> Double { var v = 0.0; for i in a.indices { v += a[i] * b[i] }; return v }
        var rz = inner(r, z)
        let target = rz * 1e-12
        for _ in 0..<steps where rz > target && rz > 0 {
            let sd = multiply(d), curvature = inner(d, sd)
            guard curvature > 0 else { break }
            let alpha = rz / curvature
            for i in x.indices { x[i] += alpha * d[i]; r[i] -= alpha * sd[i] }
            z = precondition(r)
            let next = inner(r, z), beta = next / rz
            rz = next
            for i in d.indices { d[i] = z[i] + beta * d[i] }
        }
        return x
    }

    private static func backSubstitute(_ s: System, _ dc: [Double], observations: [Observation], first: [Int], n: Int) -> [SIMD3<Double>] {
        s.gp.indices.map { q in
            var t = s.gp[q]
            for k in first[q]..<first[q + 1] {
                let c = observations[k].camera * 6
                for m in 0..<6 { t += s.w[k * 8 + m] * dc[c + m] }
                for m in 0..<s.globals { t += s.w[k * 8 + 6 + m] * dc[n * 6 + m] }
            }
            return -symmetric(s.vInverse[q], t)
        }
    }

    /// Lower triangle of a 6 x 6 block; falls back to its diagonal.
    static func cholesky(_ a: [Double]) -> [Double] {
        var l = [Double](repeating: 0, count: 36)
        for i in 0..<6 {
            for j in 0...i {
                var s = a[i * 6 + j]
                for k in 0..<j { s -= l[i * 6 + k] * l[j * 6 + k] }
                if i == j {
                    guard s > 1e-12 * max(a[i * 7], 1e-12) else {
                        l = [Double](repeating: 0, count: 36)
                        for m in 0..<6 { l[m * 7] = max(a[m * 7], 1e-9).squareRoot() }
                        return l
                    }
                    l[i * 6 + i] = s.squareRoot()
                } else {
                    l[i * 6 + j] = s / l[j * 6 + j]
                }
            }
        }
        return l
    }

    static func solve(_ l: [Double], _ x: inout [Double], _ o: Int) {
        for i in 0..<6 {
            for k in 0..<i { x[o + i] -= l[i * 6 + k] * x[o + k] }
            x[o + i] /= l[i * 7]
        }
        for i in stride(from: 5, through: 0, by: -1) {
            for k in (i + 1)..<max(i + 1, 6) { x[o + i] -= l[k * 6 + i] * x[o + k] }
            x[o + i] /= l[i * 7]
        }
    }
}
