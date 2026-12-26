// Instant splats (M3, phase A of the concept): every keyframe turns its
// dense depth and color into flat Gaussian disks lying on the measured
// surface, before any training step.
//
//   T1  one disk per image tile: position from depth, normal from the depth
//       plane fitted in the tile, size from the pixel footprint, color from
//       the image, opacity 0.9. Sigma 0.75 of the tile and opacity 0.9 gave
//       the best held-out PSNR on the synthetic room (E33).
//   T2  tiles form a quadtree: textured or uneven tiles are split down to
//       `minTile` pixels, flat plain tiles stay large. Splitting stops at
//       `minFootprint` meters, so distant surfaces do not get tiny splats.
//
// Per keyframe, before new disks are added, one pass over the existing
// splats does two things with the same projection:
//   - coverage: splats that sit on the measured surface add their opacity
//     to a coarse image grid; only cells that stay below 80 % receive new
//     splats ("only add what is new", the work grows with new area, not
//     scan time);
//   - free space: splats clearly in front of the measured surface cannot
//     exist (the LiDAR sees through them); their opacity is lowered and
//     they are removed below `pruneOpacity` (floater removal).
//
// Platform independent and the reference for a later GPU version.

import Foundation

/// One keyframe at the working resolution.
public struct InstantKeyframe: Sendable {
    public var color: ColorImage
    public var depth: DenseDepth
    /// Intrinsics of `color` (already scaled to the working resolution).
    public var intrinsics: CameraIntrinsics
    public var cameraToWorld: Pose

    public init(color: ColorImage, depth: DenseDepth, intrinsics: CameraIntrinsics, cameraToWorld: Pose) {
        precondition(color.width == depth.width && color.height == depth.height)
        precondition(intrinsics.width == color.width && intrinsics.height == color.height)
        self.color = color
        self.depth = depth
        self.intrinsics = intrinsics
        self.cameraToWorld = cameraToWorld
    }
}

public struct InstantSplatter: Sendable {
    public struct Parameters: Hashable, Sendable {
        /// Largest and smallest tile in working-resolution pixels (powers of two).
        public var maxTile = 16
        public var minTile = 2
        /// Split when the luma standard deviation in a tile exceeds this.
        public var lumaDetail: Float = 0.035
        /// Split when the depth plane residual exceeds this part of the tile footprint.
        public var depthDetail: Float = 0.08
        /// Do not split below this world size of a tile (meters).
        public var minFootprint: Float = 0.004
        /// Always split above this world size of a tile (meters).
        public var maxFootprint: Float = 0.12
        /// The depth plane of small tiles is fitted over at least this many
        /// pixels around the tile center: the dense depth carries no detail
        /// finer than the LiDAR grid (about 4 working pixels).
        public var minPlaneWindow = 8
        /// Tiles need this share of pixels with depth.
        public var minValidFraction: Float = 0.6
        /// Disk standard deviation relative to the tile size.
        public var sigmaFactor: Float = 0.75
        /// Thickness of a disk relative to its smaller in-plane scale.
        public var flatness: Float = 0.05
        /// In-plane scale at most this multiple of the frontal footprint (grazing views).
        public var maxElongation: Float = 3
        public var initialOpacity: Float = 0.9
        /// Finer disks are lifted along the normal by this part of their
        /// depth per quadtree level, so they sort in front of the tails of
        /// coarser neighbours at the same depth. Off: +1 dB on a frontal
        /// checkerboard, but -0.35 dB on held-out views of the room (E33).
        public var detailLift: Float = 0
        /// Free-space test: a splat this far in front of the measured surface is a floater.
        public var freeSpaceRelative: Float = 0.03
        public var freeSpaceAbsolute: Float = 0.03
        /// Opacity factor per keyframe that sees through a splat.
        public var carveFactor: Float = 0.5
        public var pruneOpacity: Float = 0.05
        /// Upper bound of the cloud (adapted to free memory by the caller).
        public var maxSplats = 2_000_000

        public init() {}
    }

    public struct Report: Hashable, Sendable {
        public var added = 0
        public var carved = 0
        public var pruned = 0
        /// Share of image cells already covered before adding.
        public var coveredFraction: Float = 0
        public var totalSplats = 0
        /// Ascending indices (before adding) of the splats removed as floaters.
        public var removedIndices: [Int] = []
    }

    public var parameters: Parameters
    public private(set) var cloud: GaussianCloud

    /// Takes over a cloud that was changed elsewhere (live training), so the
    /// coverage and free-space checks see the current state.
    public mutating func replaceCloud(_ newCloud: GaussianCloud) {
        cloud = newCloud
    }

    public init(parameters: Parameters = Parameters(), cloud: GaussianCloud = GaussianCloud(count: 0, shDegree: 0)) {
        precondition(parameters.maxTile >= parameters.minTile && parameters.minTile >= 1)
        precondition(parameters.maxTile & (parameters.maxTile - 1) == 0 && parameters.minTile & (parameters.minTile - 1) == 0)
        self.parameters = parameters
        self.cloud = cloud
    }

    @discardableResult
    public mutating func add(_ keyframe: InstantKeyframe) -> Report {
        var report = Report()
        var coverage = CoverageGrid(width: keyframe.color.width, height: keyframe.color.height, cell: parameters.minTile)
        let remove = scanExisting(keyframe, coverage: &coverage, report: &report)
        if !remove.isEmpty {
            cloud.remove(remove)
            report.pruned = remove.count
            report.removedIndices = remove
        }
        report.coveredFraction = coverage.coveredFraction

        let luma = keyframe.color.luma
        // Rows of tiles do not know of each other: on all cores, put together in order.
        let s = parameters.maxTile, me = InstantSplatter(parameters: parameters)
        let rows = TileContext.with(keyframe, luma, coverage) { context in
            parallelMap((context.height + s - 1) / s) { row -> SplatBatch in
                var batch = SplatBatch()
                for x in stride(from: 0, to: context.width, by: s) { me.emit(x: x, y: row * s, size: s, context: context, into: &batch) }
                return batch
            }
        }
        report.added = cloud.append(SplatBatch(splats: rows.flatMap(\.splats)), limit: max(0, parameters.maxSplats - cloud.count))
        report.totalSplats = cloud.count
        return report
    }

    // MARK: Existing splats: coverage and free space

    private mutating func scanExisting(_ keyframe: InstantKeyframe, coverage: inout CoverageGrid, report: inout Report) -> [Int] {
        guard cloud.count > 0 else { return [] }
        // Every core looks at its part of the splats with a grid of its own. The
        // number of parts is fixed: the same result on any number of cores (E96).
        let cloud = self.cloud, empty = coverage, me = InstantSplatter(parameters: parameters)
        let parts = chunks(cloud.count, parts: 8)
        let seen = Splats.with(cloud) { splats in
            keyframe.depth.meters.withUnsafeBufferPointer { m in
                let depth = Shared(m)
                return parallelMap(parts.count) { me.look(at: splats, parts[$0], from: keyframe.cameraToWorld, keyframe.intrinsics, depth, empty) }
            }
        }
        var remove: [Int] = []
        for part in seen {
            coverage.multiply(part.coverage)
            for (i, opacity) in part.dimmed { self.cloud.logitOpacities[i] = GaussianCloud.logit(opacity) }
            remove += part.remove
            report.carved += part.dimmed.count + part.remove.count
        }
        return remove
    }

    /// What one keyframe says about some of the splats.
    private struct Look: Sendable {
        /// By those on the measured surface.
        var coverage: CoverageGrid
        /// In front of it: less opaque than before, or gone.
        var dimmed: [(Int, Float)] = []
        var remove: [Int] = []
    }

    /// The splats as bare memory, see `TileContext`.
    private struct Splats: @unchecked Sendable {
        let positions: UnsafeBufferPointer<Float>
        let logScales: UnsafeBufferPointer<Float>
        let rotations: UnsafeBufferPointer<Float>
        let logits: UnsafeBufferPointer<Float>

        static func with<R>(_ c: GaussianCloud, _ body: (Splats) -> R) -> R {
            c.positions.withUnsafeBufferPointer { p in
                c.logScales.withUnsafeBufferPointer { s in
                    c.rotations.withUnsafeBufferPointer { r in c.logitOpacities.withUnsafeBufferPointer { body(Splats(positions: p, logScales: s, rotations: r, logits: $0)) } }
                }
            }
        }

        func opacity(_ i: Int) -> Float { 1 / (1 + exp(-logits[i])) }
    }

    private struct Shared: @unchecked Sendable {
        let meters: UnsafeBufferPointer<Float>
        init(_ m: UnsafeBufferPointer<Float>) { meters = m }
    }

    /// `depth` is as large as the photo of `k`.
    private func look(at splats: Splats, _ part: Range<Int>, from pose: Pose, _ k: CameraIntrinsics, _ depth: Shared, _ empty: CoverageGrid) -> Look {
        let p = parameters
        let view = pose.inverse
        let camera = RenderCamera(pose: pose, intrinsics: k, near: 0.05)
        var out = Look(coverage: empty)
        for i in part {
            let position = SIMD3(splats.positions[i * 3], splats.positions[i * 3 + 1], splats.positions[i * 3 + 2])
            let c = view.transform(position)
            guard c.z < -0.05, let uv = k.project(c) else { continue }
            let ix = Int(uv.x.rounded(.down)), iy = Int(uv.y.rounded(.down))
            guard ix >= 0, iy >= 0, ix < k.width, iy < k.height else { continue }
            let measured = depth.meters[iy * k.width + ix]
            guard measured > 0 else { continue }
            let z = -c.z
            let margin = p.freeSpaceRelative * measured + p.freeSpaceAbsolute
            if z < measured - margin {
                let opacity = splats.opacity(i) * p.carveFactor
                if opacity < p.pruneOpacity { out.remove.append(i) } else { out.dimmed.append((i, opacity)) }
            } else if z <= measured + margin {
                let s = SIMD3(exp(splats.logScales[i * 3]), exp(splats.logScales[i * 3 + 1]), exp(splats.logScales[i * 3 + 2]))
                let q = SIMD4(splats.rotations[i * 4], splats.rotations[i * 4 + 1], splats.rotations[i * 4 + 2], splats.rotations[i * 4 + 3])
                if let f = Projection.footprint(position: position, scale: s, rotation: q, view: view, camera: camera) {
                    out.coverage.accumulate(f, opacity: splats.opacity(i))
                }
            }
        }
        return out
    }

    // MARK: Quadtree of tiles

    /// A keyframe as bare memory: arrays shared between the cores would make
    /// them wait for each other at every pixel, for counting the references.
    struct TileContext: @unchecked Sendable {
        let width: Int
        let height: Int
        let rgb: UnsafeBufferPointer<Float>
        let depth: UnsafeBufferPointer<Float>
        let luma: UnsafeBufferPointer<Float>
        let transmittance: UnsafeBufferPointer<Float>
        let cell: Int
        let columns: Int
        let threshold: Float
        let intrinsics: CameraIntrinsics
        let pose: Pose

        /// Valid only inside `body`.
        static func with<R>(_ f: InstantKeyframe, _ luma: GrayImage, _ coverage: CoverageGrid, _ body: (TileContext) -> R) -> R {
            f.color.rgb.withUnsafeBufferPointer { rgb in
                f.depth.meters.withUnsafeBufferPointer { depth in
                    luma.values.withUnsafeBufferPointer { luma in
                        coverage.transmittance.withUnsafeBufferPointer {
                            body(TileContext(width: f.color.width, height: f.color.height, rgb: rgb, depth: depth, luma: luma, transmittance: $0, cell: coverage.cell,
                                             columns: coverage.columns, threshold: coverage.threshold, intrinsics: f.intrinsics, pose: f.cameraToWorld))
                        }
                    }
                }
            }
        }

        /// Share of the cells of a tile that are covered already.
        func coveredShare(x0: Int, y0: Int, x1: Int, y1: Int) -> Float {
            let cx0 = x0 / cell, cx1 = (x1 - 1) / cell
            let cy0 = y0 / cell, cy1 = (y1 - 1) / cell
            var hit = 0
            for cy in cy0...cy1 {
                for cx in cx0...cx1 where 1 - transmittance[cy * columns + cx] >= threshold { hit += 1 }
            }
            return Float(hit) / Float((cx1 - cx0 + 1) * (cy1 - cy0 + 1))
        }
    }

    private func emit(x: Int, y: Int, size: Int, context: TileContext, into batch: inout SplatBatch) {
        let p = parameters
        let w = context.width, h = context.height
        guard x < w, y < h else { return }
        let x1 = min(x + size, w), y1 = min(y + size, h)
        let canSplit = size > p.minTile

        let covered = context.coveredShare(x0: x, y0: y, x1: x1, y1: y1)
        if covered >= 1 { return }
        if covered > 0, canSplit { return split(x: x, y: y, size: size, context: context, into: &batch) }
        if covered > 0.5 { return }

        guard let stats = TileStats(x0: x, y0: y, x1: x1, y1: y1, planeWindow: p.minPlaneWindow, context: context) else {
            if canSplit { split(x: x, y: y, size: size, context: context, into: &batch) }
            return
        }
        if stats.validFraction < p.minValidFraction {
            if canSplit { split(x: x, y: y, size: size, context: context, into: &batch) }
            return
        }
        let footprint = stats.centerDepth / context.intrinsics.fx * Float(size)
        if canSplit, footprint / 2 >= p.minFootprint || footprint > p.maxFootprint {
            let detailed = stats.lumaStd > p.lumaDetail || stats.planeResidual > p.depthDetail * footprint
            if detailed || footprint > p.maxFootprint {
                return split(x: x, y: y, size: size, context: context, into: &batch)
            }
        }
        if let splat = disk(stats: stats, size: x1 - x, context: context) {
            batch.splats.append(splat)
        }
    }

    private func split(x: Int, y: Int, size: Int, context: TileContext, into batch: inout SplatBatch) {
        let half = size / 2
        emit(x: x, y: y, size: half, context: context, into: &batch)
        emit(x: x + half, y: y, size: half, context: context, into: &batch)
        emit(x: x, y: y + half, size: half, context: context, into: &batch)
        emit(x: x + half, y: y + half, size: half, context: context, into: &batch)
    }

    private func disk(stats: TileStats, size: Int, context: TileContext) -> SplatBatch.Splat? {
        let p = parameters
        let k = context.intrinsics
        let uc = stats.centerU, vc = stats.centerV
        let d = stats.centerDepth
        guard d > 0 else { return nil }
        // Surface point and tangents from the fitted depth plane (camera space).
        let point = k.unproject(u: uc, v: vc, depth: d)
        let du = k.unproject(u: uc + 1, v: vc, depth: stats.planeDepth(du: 1, dv: 0)) - point
        let dv = k.unproject(u: uc, v: vc + 1, depth: stats.planeDepth(du: 0, dv: 1)) - point
        var normal = normalize(cross(du, dv))
        guard normal.x.isFinite else { return nil }
        if dot(normal, point) > 0 { normal = -normal } // face the camera at the origin
        let t1 = normalize(du)
        let t2 = normalize(cross(normal, t1))
        let frontal = d / k.fx * Float(size) * p.sigmaFactor
        let cap = frontal * p.maxElongation
        let s1 = min(length(du) * Float(size) * p.sigmaFactor, cap)
        let s2 = min(abs(dot(dv, t2)) * Float(size) * p.sigmaFactor, cap)
        guard s1 > 0, s2 > 0 else { return nil }
        let s3 = p.flatness * min(s1, s2)

        let levels = Float((p.maxTile / size).trailingZeroBitCount)
        let lifted = point + normal * (p.detailLift * d * levels)
        let pose = context.pose
        let world = pose.transform(lifted)
        let r = pose.rotate
        let rotation = Quaternion.fromColumns(r(t1), r(t2), r(normal))
        let dc = (stats.color - 0.5) / GaussianCloud.shC0
        return SplatBatch.Splat(position: world, logScale: SIMD3(log(s1), log(s2), log(s3)),
                                rotation: rotation, logitOpacity: GaussianCloud.logit(p.initialOpacity), dc: dc)
    }
}

// MARK: - Tile statistics

/// Least-squares plane in inverse depth, 1/d = a + b (u - uc) + c (v - vc),
/// which is exact for planar surfaces under a pinhole camera; plus luma
/// spread and mean color of a tile.
struct TileStats {
    var centerU: Float
    var centerV: Float
    var centerDepth: Float
    /// Inverse depth at the center and its slopes per pixel.
    var inverseDepth: Float
    var slopeU: Float
    var slopeV: Float

    /// Depth of the fitted plane at a pixel offset from the center.
    func planeDepth(du: Float, dv: Float) -> Float {
        let q = inverseDepth + slopeU * du + slopeV * dv
        return q > 0 ? 1 / q : 0
    }
    var planeResidual: Float
    var validFraction: Float
    var lumaStd: Float
    var color: SIMD3<Float>

    /// Relative depth band (plus 2 cm) that counts as the tile's surface.
    static let surfaceTolerance: Float = 0.08

    init?(x0: Int, y0: Int, x1: Int, y1: Int, planeWindow: Int, context: InstantSplatter.TileContext) {
        let width = context.width, height = context.height, rgb = context.rgb, depth = context.depth, luma = context.luma
        let uc = Float(x0 + x1) / 2, vc = Float(y0 + y1) / 2
        var color = SIMD3<Float>.zero, valid = 0
        // The plane window only takes pixels on the tile's own surface (near
        // its median depth), so it does not bridge depth edges.
        let reference = withUnsafeTemporaryAllocation(of: Float.self, capacity: (x1 - x0) * (y1 - y0)) { tileDepths -> Float in
            for y in y0..<y1 {
                for x in x0..<x1 {
                    let o = y * width + x
                    color += SIMD3(rgb[o * 3], rgb[o * 3 + 1], rgb[o * 3 + 2])
                    if depth[o] > 0 { tileDepths[valid] = depth[o]; valid += 1 }
                }
            }
            return valid == 0 ? 0 : Self.select(tileDepths, count: valid, valid / 2)
        }
        let inTile = Float(valid)
        let sameSurface = Self.surfaceTolerance * reference + 0.02
        // Detail is judged over the area the disk reaches (tile plus half a
        // tile around it): a plain tile next to an edge would otherwise
        // spread its Gaussian tail across the edge.
        let margin = (x1 - x0) / 2
        let lx0 = max(0, x0 - margin), lx1 = min(width, x1 + margin)
        let ly0 = max(0, y0 - margin), ly1 = min(height, y1 + margin)
        var lumaSum: Float = 0, lumaSq: Float = 0
        for y in ly0..<ly1 {
            for x in lx0..<lx1 {
                let l = luma[y * width + x]
                lumaSum += l
                lumaSq += l * l
            }
        }
        let lumaCount = Float((lx1 - lx0) * (ly1 - ly0))
        // Plane window: the tile, grown to `planeWindow` around its center.
        let grow = max(0, (planeWindow - (x1 - x0)) / 2), growY = max(0, (planeWindow - (y1 - y0)) / 2)
        let px0 = max(0, x0 - grow), px1 = min(width, x1 + grow)
        let py0 = max(0, y0 - growY), py1 = min(height, y1 + growY)

        var n: Float = 0, su: Float = 0, sv: Float = 0, sd: Float = 0
        var suu: Float = 0, svv: Float = 0, suv: Float = 0, sud: Float = 0, svd: Float = 0
        for y in py0..<py1 {
            for x in px0..<px1 {
                let d = depth[y * width + x]
                guard d > 0, abs(d - reference) <= sameSurface else { continue }
                let u = Float(x) + 0.5 - uc, v = Float(y) + 0.5 - vc
                let q = 1 / d
                n += 1; su += u; sv += v; sd += q
                suu += u * u; svv += v * v; suv += u * v; sud += u * q; svd += v * q
            }
        }
        let total = Float((x1 - x0) * (y1 - y0))
        validFraction = inTile / total
        let meanLuma = lumaSum / lumaCount
        lumaStd = sqrt(max(0, lumaSq / lumaCount - meanLuma * meanLuma))
        self.color = color / total
        centerU = uc
        centerV = vc
        guard n >= 1 else { return nil }
        // Normal equations of [1 u v] [a b c]ᵀ = d.
        if n >= 3, let s = solve3(SIMD3(n, su, sv), SIMD3(su, suu, suv), SIMD3(sv, suv, svv), SIMD3(sd, sud, svd)) {
            inverseDepth = s[0]; slopeU = s[1]; slopeV = s[2]
        } else {
            inverseDepth = sd / n; slopeU = 0; slopeV = 0
        }
        guard inverseDepth > 0 else { return nil }
        centerDepth = 1 / inverseDepth
        var residual: Float = 0
        for y in py0..<py1 {
            for x in px0..<px1 {
                let d = depth[y * width + x]
                guard d > 0, abs(d - reference) <= sameSurface else { continue }
                let q = inverseDepth + slopeU * (Float(x) + 0.5 - uc) + slopeV * (Float(y) + 0.5 - vc)
                let e = q > 0 ? d - 1 / q : d
                residual += e * e
            }
        }
        planeResidual = sqrt(residual / n)
    }

    /// The value that would be at `k` if the first `count` were sorted.
    private static func select(_ a: UnsafeMutableBufferPointer<Float>, count: Int, _ k: Int) -> Float {
        var lo = 0, hi = count - 1
        while lo < hi {
            let pivot = a[(lo + hi) / 2]
            var i = lo, j = hi
            while i <= j {
                while a[i] < pivot { i += 1 }
                while a[j] > pivot { j -= 1 }
                if i <= j { a.swapAt(i, j); i += 1; j -= 1 }
            }
            if k <= j { hi = j } else if k >= i { lo = i } else { break }
        }
        return a[k]
    }
}

/// Cramer's rule for a symmetric or general 3 x 3 system given by rows;
/// nil when it is (nearly) singular. No allocation, used per pixel.
@inline(__always)
func solve3(_ r0: SIMD3<Float>, _ r1: SIMD3<Float>, _ r2: SIMD3<Float>, _ b: SIMD3<Float>) -> SIMD3<Float>? {
    @inline(__always) func det(_ a: SIMD3<Float>, _ c: SIMD3<Float>, _ e: SIMD3<Float>) -> Float {
        a.x * (c.y * e.z - c.z * e.y) - a.y * (c.x * e.z - c.z * e.x) + a.z * (c.x * e.y - c.y * e.x)
    }
    let d = det(r0, r1, r2)
    guard abs(d) > 1e-6 * max(1e-12, abs(r0.x * r1.y * r2.z)) else { return nil }
    let x = det(SIMD3(b.x, r0.y, r0.z), SIMD3(b.y, r1.y, r1.z), SIMD3(b.z, r2.y, r2.z)) / d
    let y = det(SIMD3(r0.x, b.x, r0.z), SIMD3(r1.x, b.y, r1.z), SIMD3(r2.x, b.z, r2.z)) / d
    let z = det(SIMD3(r0.x, r0.y, b.x), SIMD3(r1.x, r1.y, b.y), SIMD3(r2.x, r2.y, b.z)) / d
    return SIMD3(x, y, z)
}

// MARK: - Coverage grid

/// Image cells (minTile pixels square) that existing splats already cover.
/// Coverage is the accumulated opacity of the projected splats at the cell
/// center, 1 - prod(1 - alpha_i), as the rasterizer would composite it; a
/// cell counts as covered from `threshold` on. Counting a cell as covered as
/// soon as one disk's tail reaches it leaves half transparent seams where
/// the splats of two keyframes meet.
struct CoverageGrid {
    let cell: Int
    let columns: Int
    let rows: Int
    var threshold: Float = 0.8
    private(set) var transmittance: [Float]

    init(width: Int, height: Int, cell: Int) {
        self.cell = cell
        columns = (width + cell - 1) / cell
        rows = (height + cell - 1) / cell
        transmittance = [Float](repeating: 1, count: columns * rows)
    }

    func isCovered(_ index: Int) -> Bool { 1 - transmittance[index] >= threshold }

    /// Adds what other splats cover.
    mutating func multiply(_ other: CoverageGrid) {
        for i in transmittance.indices { transmittance[i] *= other.transmittance[i] }
    }

    /// Adds one projected splat (center, conic and opacity as rendered).
    mutating func accumulate(_ splat: Projection.Footprint, opacity: Float) {
        let c = Float(cell)
        // 2 sigma is enough for coverage: beyond it alpha < 0.14 * opacity.
        let r = splat.radius * 2 / 3
        let cx0 = max(0, Int(((splat.center.x - r) / c).rounded(.down)))
        let cx1 = min(columns - 1, Int(((splat.center.x + r) / c).rounded(.down)))
        let cy0 = max(0, Int(((splat.center.y - r) / c).rounded(.down)))
        let cy1 = min(rows - 1, Int(((splat.center.y + r) / c).rounded(.down)))
        guard cx0 <= cx1, cy0 <= cy1 else { return }
        for cy in cy0...cy1 {
            for cx in cx0...cx1 {
                let dx = (Float(cx) + 0.5) * c - splat.center.x
                let dy = (Float(cy) + 0.5) * c - splat.center.y
                let power = -0.5 * (splat.conic.x * dx * dx + splat.conic.z * dy * dy) - splat.conic.y * dx * dy
                guard power <= 0 else { continue }
                let alpha = min(0.99, opacity * exp(power))
                transmittance[cy * columns + cx] *= 1 - alpha
            }
        }
    }

    var coveredFraction: Float {
        Float(transmittance.indices.lazy.filter { isCovered($0) }.count) / Float(max(1, transmittance.count))
    }
}

// MARK: - Batches and cloud editing

struct SplatBatch: Sendable {
    struct Splat: Sendable {
        var position: SIMD3<Float>
        var logScale: SIMD3<Float>
        var rotation: SIMD4<Float>
        var logitOpacity: Float
        var dc: SIMD3<Float>
    }

    var splats: [Splat] = []
}

extension GaussianCloud {
    /// Appends up to `limit` splats; returns how many were added.
    mutating func append(_ batch: SplatBatch, limit: Int) -> Int {
        let n = min(limit, batch.splats.count)
        guard n > 0 else { return 0 }
        // Room is not reserved: exactly fitting arrays would be copied with every photo.
        func add(_ array: inout [Float], _ stride: Int, _ value: (SplatBatch.Splat, Int) -> Float) {
            array.append(contentsOf: [Float](unsafeUninitializedCapacity: n * stride) { out, filled in
                for i in 0..<n { for c in 0..<stride { out[i * stride + c] = value(batch.splats[i], c) } }
                filled = n * stride
            })
        }
        add(&positions, 3) { $0.position[$1] }
        add(&logScales, 3) { $0.logScale[$1] }
        add(&rotations, 4) { $0.rotation[$1] }
        add(&logitOpacities, 1) { s, _ in s.logitOpacity }
        add(&shDC, 3) { $0.dc[$1] }
        shRest += [Float](repeating: 0, count: n * restCoefficients * 3)
        count += n
        return n
    }

    /// Removes the splats at the given ascending indices.
    mutating func remove(_ indices: [Int]) {
        guard !indices.isEmpty else { return }
        let rest = restCoefficients * 3, total = count
        // What lies between two of them moves up in one piece.
        func compact(_ array: inout [Float], stride: Int) {
            array.withUnsafeMutableBufferPointer { a in
                var write = indices[0]
                for (n, i) in indices.enumerated() {
                    let end = n + 1 < indices.count ? indices[n + 1] : total
                    (a.baseAddress! + write * stride).update(from: a.baseAddress! + (i + 1) * stride, count: (end - i - 1) * stride)
                    write += end - i - 1
                }
            }
            array.removeLast(indices.count * stride)
        }
        compact(&positions, stride: 3)
        compact(&logScales, stride: 3)
        compact(&rotations, stride: 4)
        compact(&logitOpacities, stride: 1)
        compact(&shDC, stride: 3)
        if rest > 0 { compact(&shRest, stride: rest) }
        count -= indices.count
    }
}

// MARK: - Small vector helpers (no simd, Linux testable)

@inline(__always) func dot(_ a: SIMD3<Float>, _ b: SIMD3<Float>) -> Float { (a * b).sum() }
@inline(__always) func length(_ a: SIMD3<Float>) -> Float { dot(a, a).squareRoot() }
@inline(__always) func normalize(_ a: SIMD3<Float>) -> SIMD3<Float> { a / length(a) }
@inline(__always) func cross(_ a: SIMD3<Float>, _ b: SIMD3<Float>) -> SIMD3<Float> {
    SIMD3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x)
}

extension Pose {
    /// Rotates a direction (no translation).
    func rotate(_ v: SIMD3<Float>) -> SIMD3<Float> {
        let x = SIMD3(c0.x, c0.y, c0.z), y = SIMD3(c1.x, c1.y, c1.z), z = SIMD3(c2.x, c2.y, c2.z)
        return x * v.x + y * v.y + z * v.z
    }
}

enum Quaternion {
    /// Unit quaternion (x, y, z, w) of the rotation matrix with the given columns.
    static func fromColumns(_ c0: SIMD3<Float>, _ c1: SIMD3<Float>, _ c2: SIMD3<Float>) -> SIMD4<Float> {
        let m00 = c0.x, m10 = c0.y, m20 = c0.z
        let m01 = c1.x, m11 = c1.y, m21 = c1.z
        let m02 = c2.x, m12 = c2.y, m22 = c2.z
        let trace = m00 + m11 + m22
        var q: SIMD4<Float>
        if trace > 0 {
            let s = (trace + 1).squareRoot() * 2
            q = SIMD4((m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, s / 4)
        } else if m00 > m11, m00 > m22 {
            let s = (1 + m00 - m11 - m22).squareRoot() * 2
            q = SIMD4(s / 4, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s)
        } else if m11 > m22 {
            let s = (1 + m11 - m00 - m22).squareRoot() * 2
            q = SIMD4((m01 + m10) / s, s / 4, (m12 + m21) / s, (m02 - m20) / s)
        } else {
            let s = (1 + m22 - m00 - m11).squareRoot() * 2
            q = SIMD4((m02 + m20) / s, (m12 + m21) / s, s / 4, (m10 - m01) / s)
        }
        return q / (q * q).sum().squareRoot()
    }
}
