// Pose alignment after a scan: finds the same surface spots in many keyframes
// and moves the cameras until they agree (E63).
//
// ARKit's poses fit neighboring frames to 2 to 3 px and revisited places to
// 8 to 17 px (960 px images, measured on real LiDAR scans); sharp splats need
// about 1 px. Depth alone (the former ICP, E61) cannot see sliding along a
// wall or floor, image features can.
//
//   1. features on measured surfaces (FeatureExtractor)
//   2. pairs of keyframes that see the same place, by projecting LiDAR points
//   3. descriptor matches, gated by the world distance ARKit's poses allow,
//      verified by a rigid 3-point RANSAC on pixel errors
//   4. tracks (union-find) and bundle adjustment
//   5. again with a tight gate, subpixel refinement of every observation
//      against its track's reference patch, final adjustment
//
// Platform independent, tested under Linux.

import Foundation

public struct SceneAligner: Sendable {
    public struct Parameters: Sendable {
        public var maxFeatures = 1400
        /// Descriptor square relative to the median scene depth, limited (m).
        public var patchShare: Float = 0.06
        public var patchLimits: (Float, Float) = (0.02, 0.14)
        /// World distance two sightings of one spot may have: first round
        /// (ARKit's drift) and second round (after the first adjustment).
        public var gates: [Float] = [0.5, 0.12]
        /// Consecutive keyframes always matched, plus the best overlapping others.
        public var neighbors = 3
        public var pairsPerFrame = 10
        public var minInliers = 14
        /// Match verification threshold in pixels at a 960 px image.
        public var inlierPixels: Float = 6
        public var refineIntrinsics = false
        /// Trust in ARKit's motion between consecutive keyframes, meters (half of it in radians).
        public var motionSigma = 0.02
        public init() {}

        /// Edge of the descriptor squares for a scan whose surfaces are this far away.
        func patch(depth: Float) -> Float { min(max(depth * patchShare, patchLimits.0), patchLimits.1) }

        func extractor(patch: Float) -> FeatureExtractor {
            var e = FeatureExtractor()
            e.maxFeatures = maxFeatures
            e.patchMeters = patch
            return e
        }
    }

    public struct Result: Sendable {
        /// Camera-to-world, aligned to ARKit's world as a whole.
        public var poses: [Pose]
        /// Shared corrections of ARKit's camera model.
        public var focalScale: Float
        public var radial: Float
        public var pairs: Int
        public var tracks: Int
        public var observations: Int
        /// Keyframes with at least 10 observations (the others follow ARKit).
        public var constrained: Int
        /// Median pixel error of the tracks with ARKit's poses and now.
        public var pixelsBefore: Float
        public var pixelsAfter: Float
        public var maxShift: Float
        public var medianShift: Float
        public var seconds: Double
        /// Keyframes whose features were ready from the scan (E96).
        public var prepared = 0
    }

    public enum Stage: Sendable { case features, matching(Double), adjusting }

    public var parameters: Parameters
    public init(parameters: Parameters = .init()) { self.parameters = parameters }

    private struct Prepared: Sendable {
        var pyramid: ImagePyramid
        var features: FrameFeatures
        /// Sparse camera-space surface points for the overlap test.
        var samples: [SIMD3<Float>]
        var wasReady: Bool
        var luma: GrayImage { GrayImage(width: pyramid.levels[0].width, height: pyramid.levels[0].height, values: pyramid.levels[0].values) }
    }

    /// `frame(i)` loads one keyframe; only pyramids and features stay in memory.
    /// `reference`: ARKit's own poses if the keyframes come with better ones.
    /// `breaks`: first keyframes of further recordings.
    /// `prepared`: features found while scanning; used if they fit the whole scan.
    public func align(count: Int, reference: [Pose]? = nil, breaks: Set<Int> = [], prepared: [Int: PreparedFeatures] = [:], frame: @escaping @Sendable (Int) throws -> AlignmentFrame,
                      progress: (Stage) -> Bool = { _ in true }) throws -> Result? {
        let clock = ContinuousClock(), began = clock.now
        guard count > 2, progress(.features) else { return nil }
        let depths = try [count / 6, count / 2, count * 5 / 6].compactMap { try frame($0).depth.sparseMedian() }.sorted()
        var patch = parameters.patch(depth: depths.isEmpty ? 1.5 : depths[depths.count / 2])
        // All frames need the same size; close to the best one is as good.
        if let p = prepared.values.first?.patch, max(p / patch, patch / p) <= ScanPreparation.patchTolerance { patch = p }
        let ex = parameters.extractor(patch: patch), size = patch
        let loaded = parallelMap(count) { i -> Swift.Result<(Prepared, Pose), any Error> in
            Swift.Result {
                let f = try frame(i)
                let pyramid = ImagePyramid(f.luma)
                let ready = prepared[i].flatMap { $0.fits(patch: size, pose: f.cameraToWorld) ? $0.frame : nil }
                return (Prepared(pyramid: pyramid, features: ready ?? ex.extract(f, pyramid: pyramid), samples: Self.samples(f), wasReady: ready != nil), f.cameraToWorld)
            }
        }
        let all = try loaded.map { try $0.get() }
        let frames = all.map(\.0), arkit = reference ?? all.map(\.1)
        var poses = all.map(\.1)
        var solution: BundleAdjuster.Solution?
        var tracks: [[Sighting]] = []
        var pairCount = 0
        var focal: Double = 1, radial = 0.0
        for (round, gate) in parameters.gates.enumerated() {
            guard progress(.matching(Double(round) / Double(parameters.gates.count))) else { return nil }
            let pairs = overlappingPairs(frames, poses)
            let now = poses
            let matches = parallelMap(pairs.count) { self.match(frames, now, pairs[$0].0, pairs[$0].1, gate: gate) }
            pairCount = matches.reduce(0) { $0 + ($1.isEmpty ? 0 : 1) }
            tracks = Self.tracks(frames: frames, pairs: pairs, matches: matches)
            guard progress(.adjusting) else { return nil }
            guard tracks.count >= 30 else { continue }
            if round == parameters.gates.count - 1 { tracks = refineObservations(frames, poses, tracks) }
            var adjuster = BundleAdjuster()
            adjuster.parameters.refineIntrinsics = parameters.refineIntrinsics && round > 0
            adjuster.parameters.relativeSigma = (parameters.motionSigma, parameters.motionSigma / 2)
            if round == 0 { adjuster.parameters.pixelScales = [20, 6, 3] }
            let current = poses
            let starts = tracks.map { track -> SIMD3<Double> in
                var sum = SIMD3<Double>.zero
                for s in track {
                    let q = current[s.frame].transform(frames[s.frame].features.features[s.feature].point)
                    sum += SIMD3(Double(q.x), Double(q.y), Double(q.z))
                }
                return sum / Double(track.count)
            }
            let s = adjuster.solve(
                cameras: poses.indices.map { .init(worldToCamera: current[$0].inverse, intrinsics: frames[$0].features.intrinsics) },
                reference: arkit, breaks: breaks, points: starts,
                tracks: tracks.map { $0.map { .init(camera: $0.frame, pixel: $0.pixel, depth: frames[$0.frame].features.features[$0.feature].depth) } })
            poses = s.worldToCamera.map(\.inverse)
            solution = s
            focal = s.focalScale
            radial = s.radial
        }
        guard let solution else { return nil }
        var perFrame = [Int](repeating: 0, count: count)
        for t in tracks { for s in t { perFrame[s.frame] += 1 } }
        let shifts = zip(arkit, poses).map { $0.distance(to: $1) }.sorted()
        return Result(poses: poses, focalScale: Float(focal), radial: Float(radial), pairs: pairCount, tracks: tracks.count,
                      observations: tracks.reduce(0) { $0 + $1.count }, constrained: perFrame.filter { $0 >= 10 }.count,
                      pixelsBefore: medianError(frames, arkit, tracks), pixelsAfter: Float(solution.medianAfter),
                      maxShift: shifts.last!, medianShift: shifts[shifts.count / 2],
                      seconds: elapsed(began.duration(to: clock.now)), prepared: frames.count { $0.wasReady })
    }

    // MARK: Pairs

    private static func samples(_ f: AlignmentFrame) -> [SIMD3<Float>] {
        let d = f.depth, k = f.intrinsics.scaled(toWidth: d.width, height: d.height)
        var out: [SIMD3<Float>] = []
        for j in 0..<12 {
            for i in 0..<16 {
                let x = (2 * i + 1) * d.width / 32, y = (2 * j + 1) * d.height / 24
                let z = d[x, y]
                if z.isFinite, z > 0.1, z < 6 { out.append(k.unproject(u: Float(x) + 0.5, v: Float(y) + 0.5, depth: z)) }
            }
        }
        return out
    }

    /// Share of `a`'s surface samples that `b` sees, at a comparable distance.
    private static func overlap(_ a: Prepared, _ pa: Pose, _ b: Prepared, _ viewB: Pose) -> Float {
        guard !a.samples.isEmpty else { return 0 }
        let k = b.features.intrinsics, m = viewB * pa
        var hits = 0
        for p in a.samples {
            let q = m.transform(p)
            guard let uv = k.project(q), uv.x > 0, uv.y > 0, uv.x < Float(k.width), uv.y < Float(k.height) else { continue }
            let ratio = q.z / p.z
            if ratio > 0.4, ratio < 2.5 { hits += 1 }
        }
        return Float(hits) / Float(a.samples.count)
    }

    private func overlappingPairs(_ frames: [Prepared], _ poses: [Pose]) -> [(Int, Int)] {
        let n = frames.count, views = poses.map(\.inverse)
        let p = parameters
        let perFrame = parallelMap(n) { i -> [(Int, Int)] in
            var out: [(Int, Int)] = []
            for j in (i + 1)..<max(i + 1, min(n, i + 1 + p.neighbors)) { out.append((i, j)) }
            var scored: [(Int, Float)] = []
            let fi = Self.forward(poses[i])
            for j in 0..<n where abs(j - i) > p.neighbors {
                // Descriptors live on the surface: 60° between the views is fine.
                guard dot(fi, Self.forward(poses[j])) > 0.5 else { continue }
                let o = min(Self.overlap(frames[i], poses[i], frames[j], views[j]), Self.overlap(frames[j], poses[j], frames[i], views[i]))
                if o > 0.25 { scored.append((j, o)) }
            }
            // Spread over time: the best of every run of ten neighbors first,
            // so revisits are not crowded out by the frames just before.
            scored.sort { $0.1 > $1.1 }
            var taken: [Int] = []
            for (j, _) in scored where !taken.contains(where: { abs($0 - j) < 10 }) { taken.append(j); if taken.count >= p.pairsPerFrame * 7 / 10 { break } }
            for (j, _) in scored where taken.count < p.pairsPerFrame && !taken.contains(j) { taken.append(j) }
            return out + taken.map { (min(i, $0), max(i, $0)) }
        }
        var seen = Set<Int>()
        return perFrame.flatMap { $0 }.filter { seen.insert($0.0 * n + $0.1).inserted }
    }

    // MARK: Matching

    /// Verified matches (feature index in a, in b).
    private func match(_ frames: [Prepared], _ poses: [Pose], _ a: Int, _ b: Int, gate: Float) -> [(Int, Int)] {
        match(frames[a].features, poses[a], frames[b].features, poses[b], gate: gate)
    }

    func match(_ fa: FrameFeatures, _ poseA: Pose, _ fb: FrameFeatures, _ poseB: Pose, gate: Float) -> [(Int, Int)] {
        let na = fa.features.count, nb = fb.features.count
        guard na >= parameters.minInliers, nb >= parameters.minInliers else { return [] }
        let wa = fa.features.map { poseA.transform($0.point) }, wb = fb.features.map { poseB.transform($0.point) }
        let ra = fa.features.map { poseA.rotate($0.normal) }, rb = fb.features.map { poseB.rotate($0.normal) }
        // Only points whose world position lies in b's image (with a margin) can match.
        var best = [(Int32, Float, Float)](repeating: (-1, -1, -1), count: na) // index, best, second
        var reverse = [(Int32, Float)](repeating: (-1, -1), count: nb)
        let g2 = gate * gate
        let size = FeatureExtractor.descriptorSize
        // b's places and normals as six rows of numbers: comparing them all with
        // one point is quick then, and few are left for the descriptors (E96).
        var rows = [Float](repeating: 0, count: 6 * nb)
        for j in 0..<nb { for c in 0..<3 { rows[c * nb + j] = wb[j][c]; rows[(3 + c) * nb + j] = rb[j][c] } }
        var near = [UInt8](repeating: 0, count: nb + 8)
        fa.descriptors.withUnsafeBufferPointer { da in
            fb.descriptors.withUnsafeBufferPointer { db in
                for i in 0..<na {
                    let x = da.baseAddress! + i * size
                    var top: Float = -1, second: Float = -1, index: Int32 = -1
                    Self.mark(&near, rows, count: nb, place: wa[i], normal: ra[i], reach2: g2)
                    var j = -1
                    while true {
                        j = Self.next(near, after: j)
                        if j >= nb { break }
                        let y = db.baseAddress! + j * size
                        var acc = SIMD16<Float>.zero
                        for k in stride(from: 0, to: size, by: 16) {
                            let u = UnsafeRawPointer(x + k).loadUnaligned(as: SIMD16<Float>.self)
                            let v = UnsafeRawPointer(y + k).loadUnaligned(as: SIMD16<Float>.self)
                            acc += u * v
                        }
                        let s = acc.sum()
                        if s > top {
                            // A second corner right beside the best one is no rival.
                            if index >= 0 {
                                let e = wb[Int(index)] - wb[j]
                                if (e * e).sum() > 0.0001 { second = top }
                            }
                            top = s; index = Int32(j)
                        } else if s > second {
                            let e = wb[Int(index)] - wb[j]
                            if (e * e).sum() > 0.0001 { second = s }
                        }
                        if s > reverse[j].1 { reverse[j] = (Int32(i), s) }
                    }
                    best[i] = (index, top, second)
                }
            }
        }
        var candidates: [(Int, Int)] = []
        for i in 0..<na {
            let (j, s, t) = best[i]
            guard j >= 0, reverse[Int(j)].0 == Int32(i), s > 0.75 else { continue }
            // Ratio test on distances: |x - y|² = 2 - 2 x·y.
            if (1 - s) < 0.72 * (1 - max(t, -1)) { candidates.append((i, Int(j))) }
        }
        return verify(fa, fb, candidates)
    }

    /// near[j] = 1 where b's point j lies within reach and faces the same way.
    private static func mark(_ near: inout [UInt8], _ rows: [Float], count n: Int, place p: SIMD3<Float>, normal m: SIMD3<Float>, reach2: Float) {
        near.withUnsafeMutableBufferPointer { out in
            rows.withUnsafeBufferPointer { r in
                let o = out.baseAddress!, x = r.baseAddress!, y = x + n, z = y + n, nx = z + n, ny = nx + n, nz = ny + n
                for j in 0..<n {
                    let dx = x[j] - p.x, dy = y[j] - p.y, dz = z[j] - p.z
                    let close: UInt8 = dx * dx + dy * dy + dz * dz < reach2 ? 1 : 0
                    let alike: UInt8 = nx[j] * m.x + ny[j] * m.y + nz[j] * m.z > 0.6 ? 1 : 0
                    o[j] = close & alike
                }
            }
        }
    }

    /// The next marked index, or one past the end; `near` has 8 bytes more than points.
    @inline(__always)
    private static func next(_ near: [UInt8], after i: Int) -> Int {
        near.withUnsafeBytes { b in
            var j = i + 1
            while j + 8 <= b.count {
                let word = UInt64(littleEndian: b.loadUnaligned(fromByteOffset: j, as: UInt64.self))
                if word != 0 { return j + word.trailingZeroBitCount / 8 }
                j += 8
            }
            return b.count
        }
    }

    /// Rigid motion from three matches with depth, scored by pixel errors both ways.
    private func verify(_ fa: FrameFeatures, _ fb: FrameFeatures, _ m: [(Int, Int)]) -> [(Int, Int)] {
        let minimum = parameters.minInliers
        guard m.count >= minimum else { return [] }
        let limit = parameters.inlierPixels * Float(fa.intrinsics.width) / 960
        let l2 = limit * limit
        let pa = m.map { fa.features[$0.0] }, pb = m.map { fb.features[$0.1] }
        func inliers(_ t: Pose) -> [Int] {
            let back = t.inverse
            var out: [Int] = []
            for i in m.indices {
                guard let u = fb.intrinsics.project(t.transform(pa[i].point)), let v = fa.intrinsics.project(back.transform(pb[i].point)) else { continue }
                let e = u - pb[i].pixel, f = v - pa[i].pixel
                if (e * e).sum() < l2, (f * f).sum() < l2 { out.append(i) }
            }
            return out
        }
        var rng = SplitMix64(seed: UInt64(m.count) &* 7919)
        var best: [Int] = []
        var tries = 0, needed = 400
        while tries < needed {
            tries += 1
            let i = Int(rng.next() % UInt64(m.count)), j = Int(rng.next() % UInt64(m.count)), k = Int(rng.next() % UInt64(m.count))
            guard i != j, j != k, i != k, let t = Self.rigid([pa[i].point, pa[j].point, pa[k].point], [pb[i].point, pb[j].point, pb[k].point]) else { continue }
            let inside = inliers(t)
            if inside.count > best.count {
                best = inside
                let share = Double(inside.count) / Double(m.count)
                needed = min(needed, max(20, Int(log(0.001) / log(1 - min(share * share * share, 0.999)))))
            }
        }
        guard best.count >= minimum else { return [] }
        // Refit to all inliers, twice.
        for _ in 0..<2 {
            guard let t = Self.rigid(best.map { pa[$0].point }, best.map { pb[$0].point }) else { break }
            let inside = inliers(t)
            if inside.count < best.count { break }
            best = inside
        }
        guard best.count >= minimum, Double(best.count) >= 0.3 * Double(m.count) else { return [] }
        return best.map { m[$0] }
    }

    private static func forward(_ p: Pose) -> SIMD3<Float> { -SIMD3(p.c2.x, p.c2.y, p.c2.z) }

    /// Least-squares rigid motion b = T a (Horn's quaternion method).
    static func rigid(_ a: [SIMD3<Float>], _ b: [SIMD3<Float>]) -> Pose? {
        let n = Float(a.count)
        let ca = a.reduce(.zero, +) / n, cb = b.reduce(.zero, +) / n
        var h = [Double](repeating: 0, count: 9)
        for i in a.indices {
            let p = a[i] - ca, q = b[i] - cb
            for r in 0..<3 { for c in 0..<3 { h[r * 3 + c] += Double(p[r] * q[c]) } }
        }
        let (xx, xy, xz, yx, yy, yz, zx, zy, zz) = (h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], h[8])
        var m: [[Double]] = [
            [xx + yy + zz, yz - zy, zx - xz, xy - yx],
            [yz - zy, xx - yy - zz, xy + yx, zx + xz],
            [zx - xz, xy + yx, yy - xx - zz, yz + zy],
            [xy - yx, zx + xz, yz + zy, zz - xx - yy],
        ]
        // Largest eigenvector by Jacobi rotations.
        var v: [[Double]] = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
        for _ in 0..<12 {
            var off = 0.0
            for p in 0..<3 { for q in (p + 1)..<4 { off += abs(m[p][q]) } }
            if off < 1e-14 * (abs(m[0][0]) + abs(m[1][1]) + abs(m[2][2]) + abs(m[3][3]) + 1e-30) { break }
            for p in 0..<3 {
                for q in (p + 1)..<4 where abs(m[p][q]) > 1e-300 {
                    let theta = (m[q][q] - m[p][p]) / (2 * m[p][q])
                    let t = (theta >= 0 ? 1.0 : -1.0) / (abs(theta) + (theta * theta + 1).squareRoot())
                    let c = 1 / (t * t + 1).squareRoot(), s = t * c
                    for k in 0..<4 { let x = m[k][p], y = m[k][q]; m[k][p] = c * x - s * y; m[k][q] = s * x + c * y }
                    for k in 0..<4 { let x = m[p][k], y = m[q][k]; m[p][k] = c * x - s * y; m[q][k] = s * x + c * y }
                    for k in 0..<4 { let x = v[k][p], y = v[k][q]; v[k][p] = c * x - s * y; v[k][q] = s * x + c * y }
                }
            }
        }
        let i = (0..<4).max { m[$0][$0] < m[$1][$1] }!
        let w = v[0][i], x = v[1][i], y = v[2][i], z = v[3][i]
        guard w.isFinite, x.isFinite else { return nil }
        func f(_ a: Double, _ b: Double, _ c: Double) -> SIMD4<Float> { SIMD4(Float(a), Float(b), Float(c), 0) }
        var out = Pose(c0: f(1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)),
                       c1: f(2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)),
                       c2: f(2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)), c3: [0, 0, 0, 1])
        out.translation = cb - out.rotate(ca)
        return out
    }

    // MARK: Tracks

    struct Sighting: Sendable {
        var frame: Int
        var feature: Int
        var pixel: SIMD2<Float>
    }

    private static func tracks(frames: [Prepared], pairs: [(Int, Int)], matches: [[(Int, Int)]]) -> [[Sighting]] {
        var offset = [0]
        for f in frames { offset.append(offset.last! + f.features.features.count) }
        var parent = Array(0..<offset.last!)
        func root(_ i: Int) -> Int {
            var r = i
            while parent[r] != r { parent[r] = parent[parent[r]]; r = parent[r] }
            return r
        }
        for (pair, list) in zip(pairs, matches) {
            for (i, j) in list {
                let a = root(offset[pair.0] + i), b = root(offset[pair.1] + j)
                if a != b { parent[max(a, b)] = min(a, b) }
            }
        }
        var groups: [Int: [Sighting]] = [:]
        for (f, frame) in frames.enumerated() {
            for i in frame.features.features.indices {
                let node = offset[f] + i, r = root(node)
                groups[r, default: []].append(Sighting(frame: f, feature: i, pixel: frame.features.features[i].pixel))
            }
        }
        return groups.keys.sorted().compactMap { key -> [Sighting]? in
            // Two different corners of one frame in a track: a wrong link somewhere, keep each frame once at most.
            let g = groups[key]!
            guard g.count >= 2 else { return nil }
            var count: [Int: Int] = [:]
            for s in g { count[s.frame, default: 0] += 1 }
            let clean = g.filter { count[$0.frame] == 1 }
            return clean.count >= 2 && clean.count * 2 >= g.count ? clean : nil
        }
    }

    private func medianError(_ frames: [Prepared], _ poses: [Pose], _ tracks: [[Sighting]]) -> Float {
        let views = poses.map(\.inverse)
        var e: [Float] = []
        for t in tracks {
            var x = SIMD3<Float>.zero
            for s in t { x += poses[s.frame].transform(frames[s.frame].features.features[s.feature].point) }
            x /= Float(t.count)
            for s in t {
                guard let uv = frames[s.frame].features.intrinsics.project(views[s.frame].transform(x)) else { continue }
                e.append(length2(uv - s.pixel))
            }
        }
        e.sort()
        return e.isEmpty ? 0 : e[e.count / 2]
    }

    // MARK: Subpixel refinement

    /// Aligns every sighting with its track's reference patch: the patch
    /// around the reference corner is carried over by the surface plane, then
    /// shifted until the brightness (mean and contrast normalized) fits best.
    private func refineObservations(_ frames: [Prepared], _ poses: [Pose], _ tracks: [[Sighting]]) -> [[Sighting]] {
        let views = poses.map(\.inverse)
        let ranges = chunks(tracks.count, parts: 64)
        return parallelMap(ranges.count) { part -> [[Sighting]] in
            ranges[part].compactMap { t -> [Sighting]? in
                let track = tracks[t]
                // Reference: the most frontal, closest view.
                func rank(_ s: Sighting) -> Float {
                    let f = frames[s.frame].features.features[s.feature]
                    return -dot(f.normal, normalize(f.point)) / f.depth
                }
                let reference = track.max { rank($0) < rank($1) }!
                let f = frames[reference.frame].features.features[reference.feature]
                var out = [reference]
                for s in track where s.frame != reference.frame {
                    let relative = views[s.frame] * poses[reference.frame]
                    if let pixel = Self.alignPatch(frames[reference.frame], f, frames[s.frame], relative: relative, start: s.pixel) {
                        out.append(Sighting(frame: s.frame, feature: s.feature, pixel: pixel))
                    }
                }
                return out.count >= 2 ? out : nil
            }
        }.flatMap { $0 }
    }

    private static func alignPatch(_ a: Prepared, _ f: Feature, _ b: Prepared, relative: Pose, start: SIMD2<Float>) -> SIMD2<Float>? {
        let ka = a.features.intrinsics, kb = b.features.intrinsics
        let half = 6, n = (2 * half + 1) * (2 * half + 1)
        // Plane through the feature: depth of a's pixel u is d = (n·p) / (n·ray).
        let planeDistance = dot(f.normal, f.point)
        func carry(_ u: SIMD2<Float>) -> SIMD2<Float>? {
            let ray = ka.unproject(u: u.x, v: u.y, depth: 1)
            let den = dot(f.normal, ray)
            guard abs(den) > 0.05 else { return nil }
            let d = planeDistance / den
            guard d > 0.05 else { return nil }
            return kb.project(relative.transform(ray * d))
        }
        guard let c = carry(f.pixel), let cx = carry(f.pixel + [4, 0]), let cy = carry(f.pixel + [0, 4]) else { return nil }
        let ax = (cx - c) / 4, ay = (cy - c) / 4
        // Sample a at the level where b's pixels are not finer than a's.
        let zoom = abs(ax.x * ay.y - ax.y * ay.x).squareRoot()
        guard zoom > 0.2, zoom < 5 else { return nil }
        let lb = max(0, Int(log2(max(zoom, 1)).rounded())), la = max(0, Int(log2(max(1 / zoom, 1)).rounded()))
        guard la < a.pyramid.levels.count, lb < b.pyramid.levels.count else { return nil }
        let A = a.pyramid.levels[la], B = b.pyramid.levels[lb]
        let sa = 1 / Float(1 << la), sb = 1 / Float(1 << lb), step = Float(1 << la)
        return withUnsafeTemporaryAllocation(of: Float.self, capacity: n) { patch -> SIMD2<Float>? in
            var mean: Float = 0
            var i = 0
            let ok = A.values.withUnsafeBufferPointer { p -> Bool in
                for y in -half...half {
                    for x in -half...half {
                        guard let v = ImagePyramid.Level.sample(p, A.width, A.height, (f.pixel.x + Float(x) * step) * sa, (f.pixel.y + Float(y) * step) * sa) else { return false }
                        patch[i] = v; mean += v; i += 1
                    }
                }
                return true
            }
            guard ok else { return nil }
            mean /= Float(n)
            var norm: Float = 0
            for k in 0..<n { patch[k] -= mean; norm += patch[k] * patch[k] }
            guard norm > Float(n) * 1e-5 else { return nil }
            norm = norm.squareRoot()
            var pos = start
            var score: Float = -1
            return B.values.withUnsafeBufferPointer { p -> SIMD2<Float>? in
                for _ in 0..<12 {
                    // Gauss-Newton on zero-mean, unit-norm brightness.
                    var m: Float = 0, sum2: Float = 0
                    var gx: Float = 0, gy: Float = 0, hxx: Float = 0, hyy: Float = 0, hxy: Float = 0, cross: Float = 0
                    var gmx: Float = 0, gmy: Float = 0, bx: Float = 0, by: Float = 0, vx: Float = 0, vy: Float = 0
                    var k = 0
                    for y in -half...half {
                        for x in -half...half {
                            let q = (pos + ax * (Float(x) * step) + ay * (Float(y) * step)) * sb
                            guard let v = ImagePyramid.Level.sample(p, B.width, B.height, q.x, q.y),
                                  let r = ImagePyramid.Level.sample(p, B.width, B.height, q.x + 0.5, q.y), let l = ImagePyramid.Level.sample(p, B.width, B.height, q.x - 0.5, q.y),
                                  let d = ImagePyramid.Level.sample(p, B.width, B.height, q.x, q.y + 0.5), let u = ImagePyramid.Level.sample(p, B.width, B.height, q.x, q.y - 0.5) else { return nil }
                            let ix = r - l, iy = d - u, t = patch[k]
                            m += v; sum2 += v * v; cross += t * v
                            gmx += ix; gmy += iy
                            hxx += ix * ix; hyy += iy * iy; hxy += ix * iy
                            bx += ix * t; by += iy * t; vx += ix * v; vy += iy * v
                            k += 1
                        }
                    }
                    let c = Float(n)
                    m /= c
                    let variance = sum2 - c * m * m
                    guard variance > 1e-9 else { return nil }
                    score = cross / (norm * variance.squareRoot())
                    // b's contrast relative to a's.
                    let gain = cross / (norm * norm)
                    guard gain > 0.05 else { return nil }
                    // residual = (v - m) - gain * patch; gradients without their mean.
                    gx = vx - m * gmx - gain * bx
                    gy = vy - m * gmy - gain * by
                    hxx -= gmx * gmx / c; hyy -= gmy * gmy / c; hxy -= gmx * gmy / c
                    let det = hxx * hyy - hxy * hxy
                    guard det > 1e-12 else { return nil }
                    let delta = SIMD2(-(hyy * gx - hxy * gy) / det, -(hxx * gy - hxy * gx) / det)
                    pos += delta / sb
                    let moved = pos - start
                    if (moved * moved).sum() > 16 * Float(1 << (2 * lb)) { return nil }
                    if (delta * delta).sum() < 1e-4 { break }
                }
                return score > 0.8 ? pos : nil
            }
        }
    }
}

@inline(__always) private func length2(_ v: SIMD2<Float>) -> Float { (v * v).sum().squareRoot() }
