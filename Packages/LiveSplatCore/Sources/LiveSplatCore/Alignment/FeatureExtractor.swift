// Image features on measured surfaces, for the pose alignment after a scan
// (BundleAdjuster, SceneAligner).
//
// Ordinary descriptors have to guess scale and orientation from the image.
// Here LiDAR gives depth and normal, and ARKit gives a pose that is off by
// centimeters only. So every corner's surroundings are sampled as a metric
// square on its own surface, with axes fixed in the world: the same spot
// looks the same from every camera, near or far, tilted or not. A gradient
// histogram (SIFT layout, 4 x 4 cells x 8 directions) of that square is the
// descriptor.
//
// Platform independent, tested under Linux.

import Foundation

/// Luma pyramid by 2 x 2 averaging. A continuous position (u, v) of level 0
/// lies at (u, v) / 2^l in level l.
struct ImagePyramid: Sendable {
    struct Level: Sendable {
        var width: Int
        var height: Int
        var values: [Float]
    }
    var levels: [Level]

    init(_ image: GrayImage, levels count: Int = 5) {
        levels = [Level(width: image.width, height: image.height, values: image.values)]
        while levels.count < count, let last = levels.last, last.width >= 32, last.height >= 32 {
            let w = last.width / 2, h = last.height / 2
            var out = [Float](repeating: 0, count: w * h)
            last.values.withUnsafeBufferPointer { s in
                for y in 0..<h {
                    let a = 2 * y * last.width, b = a + last.width
                    for x in 0..<w { out[y * w + x] = 0.25 * (s[a + 2 * x] + s[a + 2 * x + 1] + s[b + 2 * x] + s[b + 2 * x + 1]) }
                }
            }
            levels.append(Level(width: w, height: h, values: out))
        }
    }
}

extension ImagePyramid.Level {
    /// Bilinear sample at a continuous position (pixel centers at +0.5); nil outside.
    @inline(__always)
    static func sample(_ p: UnsafeBufferPointer<Float>, _ w: Int, _ h: Int, _ u: Float, _ v: Float) -> Float? {
        let x = u - 0.5, y = v - 0.5
        guard x >= 0, y >= 0, x < Float(w - 1), y < Float(h - 1) else { return nil }
        let x0 = Int(x), y0 = Int(y)
        let fx = x - Float(x0), fy = y - Float(y0)
        let o = y0 * w + x0
        let top = p[o] + (p[o + 1] - p[o]) * fx
        let bottom = p[o + w] + (p[o + w + 1] - p[o + w]) * fx
        return top + (bottom - top) * fy
    }
}

/// One keyframe as the aligner needs it.
public struct AlignmentFrame: Sendable {
    public var luma: GrayImage
    public var depth: DepthMap
    public var confidence: ConfidenceMap?
    /// Intrinsics of `luma`.
    public var intrinsics: CameraIntrinsics
    public var cameraToWorld: Pose

    public init(luma: GrayImage, depth: DepthMap, confidence: ConfidenceMap?, intrinsics: CameraIntrinsics, cameraToWorld: Pose) {
        self.luma = luma
        self.depth = depth
        self.confidence = confidence
        self.intrinsics = intrinsics
        self.cameraToWorld = cameraToWorld
    }
}

struct Feature: Sendable {
    /// Continuous pixel position in the luma image.
    var pixel: SIMD2<Float>
    /// LiDAR depth (m) and the camera-space surface point and normal.
    var depth: Float
    var point: SIMD3<Float>
    var normal: SIMD3<Float>
}

struct FrameFeatures: Sendable {
    var features: [Feature]
    /// 128 values per feature, unit length.
    var descriptors: [Float]
    var intrinsics: CameraIntrinsics
}

struct FeatureExtractor: Sendable {
    var maxFeatures = 1400
    /// Edge of the metric descriptor square (m).
    var patchMeters: Float = 0.12
    /// Weakest corner kept (smaller eigenvalue of the structure tensor of luma 0...1).
    var minCorner: Float = 2e-5
    var minConfidence: UInt8 = 1

    static let descriptorSize = 128
    private static let grid = 16

    func extract(_ frame: AlignmentFrame, pyramid: ImagePyramid) -> FrameFeatures {
        let k = frame.intrinsics
        let surface = SurfaceMap(frame.depth, confidence: frame.confidence, intrinsics: k, minConfidence: minConfidence)
        var corners: [(SIMD2<Float>, Float)] = []
        for (l, share) in [(0, 0.55), (1, 0.3), (2, 0.15)] where l < pyramid.levels.count {
            corners += Self.corners(pyramid.levels[l], limit: Int(Double(maxFeatures) * share), threshold: minCorner)
                .map { (SIMD2($0.0.x, $0.0.y) * Float(1 << l), $0.1) }
        }
        var out = FrameFeatures(features: [], descriptors: [], intrinsics: k)
        out.descriptors.reserveCapacity(corners.count * Self.descriptorSize)
        let pose = frame.cameraToWorld, view = pose.inverse
        for (pixel, _) in corners {
            guard let s = surface.at(pixel) else { continue }
            let point = k.unproject(u: pixel.x, v: pixel.y, depth: s.depth)
            let (t1, t2) = Self.tangents(pose.rotate(s.normal))
            guard let d = descriptor(pyramid, k, point: point, t1: view.rotate(t1), t2: view.rotate(t2)) else { continue }
            out.features.append(Feature(pixel: pixel, depth: s.depth, point: point, normal: s.normal))
            out.descriptors += d
        }
        return out
    }

    /// The descriptors of the same corners if the world were turned about the
    /// vertical by `angle`: only those on level surfaces change, the others
    /// have the vertical as an axis.
    func turned(_ f: FrameFeatures, pyramid: ImagePyramid, pose: Pose, angle: Float) -> FrameFeatures {
        let turned = Pose.exp(rotation: [0, angle, 0], translation: .zero) * pose, view = turned.inverse
        var out = f
        for (i, x) in f.features.enumerated() where abs(pose.rotate(x.normal).y) >= 0.8 {
            let (t1, t2) = Self.tangents(turned.rotate(x.normal))
            let new = descriptor(pyramid, f.intrinsics, point: x.point, t1: view.rotate(t1), t2: view.rotate(t2)) ?? .init(repeating: 0, count: Self.descriptorSize)
            out.descriptors.replaceSubrange(i * Self.descriptorSize..<(i + 1) * Self.descriptorSize, with: new)
        }
        return out
    }

    /// Tangent axes on a surface that depend on its world normal only.
    static func tangents(_ n: SIMD3<Float>) -> (SIMD3<Float>, SIMD3<Float>) {
        let axis: SIMD3<Float> = abs(n.y) < 0.8 ? [0, 1, 0] : [1, 0, 0]
        let t1 = normalize(axis - n * dot(axis, n))
        return (t1, cross(n, t1))
    }

    // MARK: Corners

    /// Shi-Tomasi corners, best per image cell first, with subpixel peaks.
    static func corners(_ level: ImagePyramid.Level, limit: Int, threshold: Float) -> [(SIMD2<Float>, Float)] {
        let w = level.width, h = level.height
        guard w > 16, h > 16 else { return [] }
        var xx = [Float](repeating: 0, count: w * h), yy = xx, xy = xx, score = xx
        level.values.withUnsafeBufferPointer { p in
            for y in 1..<(h - 1) {
                for x in 1..<(w - 1) {
                    let o = y * w + x
                    // Sobel, scaled to luma per pixel.
                    let nw = p[o - w - 1], ne = p[o - w + 1], sw = p[o + w - 1], se = p[o + w + 1]
                    let gx: Float = (ne - nw + 2 * (p[o + 1] - p[o - 1]) + se - sw) / 8
                    let gy: Float = (sw - nw + 2 * (p[o + w] - p[o - w]) + se - ne) / 8
                    xx[o] = gx * gx; yy[o] = gy * gy; xy[o] = gx * gy
                }
            }
        }
        smooth(&xx, w, h); smooth(&yy, w, h); smooth(&xy, w, h)
        for o in 0..<(w * h) {
            let half = 0.5 * (xx[o] + yy[o]), d = 0.5 * (xx[o] - yy[o])
            score[o] = half - (d * d + xy[o] * xy[o]).squareRoot()
        }
        let cell = max(12, Int((Float(w * h) / Float(max(1, limit)) * 3).squareRoot()))
        let columns = (w + cell - 1) / cell, rows = (h + cell - 1) / cell
        var cells = [[(SIMD2<Float>, Float)]](repeating: [], count: columns * rows)
        let border = 8, radius = 3
        score.withUnsafeBufferPointer { s in
            for y in border..<(h - border) {
                for x in border..<(w - border) {
                    let v = s[y * w + x]
                    guard v > threshold else { continue }
                    var peak = true
                    check: for dy in -radius...radius {
                        for dx in -radius...radius where dx != 0 || dy != 0 {
                            let n = s[(y + dy) * w + x + dx]
                            if n > v || (n == v && (dy < 0 || (dy == 0 && dx < 0))) { peak = false; break check }
                        }
                    }
                    guard peak else { continue }
                    func offset(_ a: Float, _ c: Float) -> Float {
                        let d = a - 2 * v + c
                        return d < 0 ? min(max(0.5 * (a - c) / d, -0.5), 0.5) : 0
                    }
                    let u = Float(x) + 0.5 + offset(s[y * w + x - 1], s[y * w + x + 1])
                    let r = Float(y) + 0.5 + offset(s[(y - 1) * w + x], s[(y + 1) * w + x])
                    cells[(y / cell) * columns + x / cell].append((SIMD2(u, r), v))
                }
            }
        }
        // Round robin over the cells: the best of each, then the second best ...
        for i in cells.indices { cells[i].sort { $0.1 > $1.1 } }
        var out: [(SIMD2<Float>, Float)] = []
        var rank = 0
        while out.count < limit {
            let round = cells.compactMap { rank < $0.count ? $0[rank] : nil }
            if round.isEmpty { break }
            out += round.sorted { $0.1 > $1.1 }.prefix(limit - out.count)
            rank += 1
        }
        return out
    }

    /// Binomial 5-tap smoothing in both directions.
    private static func smooth(_ a: inout [Float], _ w: Int, _ h: Int) {
        var t = [Float](repeating: 0, count: w * h)
        a.withUnsafeMutableBufferPointer { a in
            t.withUnsafeMutableBufferPointer { t in
                for y in 0..<h {
                    for x in 2..<(w - 2) {
                        let o = y * w + x
                        t[o] = (a[o - 2] + a[o + 2] + 4 * (a[o - 1] + a[o + 1]) + 6 * a[o]) / 16
                    }
                }
                for y in 2..<(h - 2) {
                    for x in 0..<w {
                        let o = y * w + x
                        a[o] = (t[o - 2 * w] + t[o + 2 * w] + 4 * (t[o - w] + t[o + w]) + 6 * t[o]) / 16
                    }
                }
            }
        }
    }

    // MARK: Descriptor

    /// Cell and direction weights that do not depend on the feature.
    private static let gaussian: [Float] = (0..<(grid * grid)).map { i in
        let x: Float = Float(i % grid) - 7.5
        let y: Float = Float(i / grid) - 7.5
        let r2: Float = x * x + y * y
        return exp(-r2 / 128)
    }

    private func descriptor(_ pyramid: ImagePyramid, _ k: CameraIntrinsics, point: SIMD3<Float>, t1: SIMD3<Float>, t2: SIMD3<Float>) -> [Float]? {
        let g = Self.grid, n = g + 2
        let step = patchMeters / Float(g)
        // Pyramid level by the sample spacing in pixels.
        guard let c = k.project(point), let a = k.project(point + t1 * step), let b = k.project(point + t2 * step) else { return nil }
        let e1 = a - c, e2 = b - c
        let spacing = max((e1 * e1).sum(), (e2 * e2).sum()).squareRoot()
        let l = min(max(Int(log2(max(spacing, 1)).rounded()), 0), pyramid.levels.count - 1)
        let level = pyramid.levels[l]
        let scale = 1 / Float(1 << l)
        return withUnsafeTemporaryAllocation(of: Float.self, capacity: n * n) { samples -> [Float]? in
            let inside = level.values.withUnsafeBufferPointer { p -> Bool in
                for j in 0..<n {
                    for i in 0..<n {
                        let q = point + t1 * ((Float(i) - Float(n - 1) / 2) * step) + t2 * ((Float(j) - Float(n - 1) / 2) * step)
                        guard let uv = k.project(q),
                              let s = ImagePyramid.Level.sample(p, level.width, level.height, uv.x * scale, uv.y * scale) else { return false }
                        samples[j * n + i] = s
                    }
                }
                return true
            }
            guard inside else { return nil }
            var h = [Float](repeating: 0, count: Self.descriptorSize)
            for j in 0..<g {
                for i in 0..<g {
                    let o = (j + 1) * n + i + 1
                    let dx = samples[o + 1] - samples[o - 1], dy = samples[o + n] - samples[o - n]
                    let magnitude = (dx * dx + dy * dy).squareRoot() * Self.gaussian[j * g + i]
                    guard magnitude > 0 else { continue }
                    var angle = atan2(dy, dx) / (2 * .pi) * 8
                    if angle < 0 { angle += 8 }
                    let a0 = Int(angle) % 8, fa = angle - angle.rounded(.down)
                    // Bilinear over the 4 x 4 cells.
                    let cx = (Float(i) + 0.5) / 4 - 0.5, cy = (Float(j) + 0.5) / 4 - 0.5
                    let x0 = Int(cx.rounded(.down)), y0 = Int(cy.rounded(.down))
                    let fx = cx - Float(x0), fy = cy - Float(y0)
                    for (yy, wy) in [(y0, 1 - fy), (y0 + 1, fy)] where yy >= 0 && yy < 4 {
                        for (xx, wx) in [(x0, 1 - fx), (x0 + 1, fx)] where xx >= 0 && xx < 4 {
                            let base = (yy * 4 + xx) * 8, m = magnitude * wx * wy
                            h[base + a0] += m * (1 - fa)
                            h[base + (a0 + 1) % 8] += m * fa
                        }
                    }
                }
            }
            // SIFT normalization: unit length, clip, unit length.
            for clip in [true, false] {
                var sum: Float = 1e-12
                for v in h { sum += v * v }
                let inverse = 1 / sum.squareRoot()
                for m in h.indices { h[m] = clip ? min(h[m] * inverse, 0.2) : h[m] * inverse }
            }
            return h
        }
    }
}

/// Depth and normal lookup in a LiDAR map, only on continuous surfaces.
struct SurfaceMap: Sendable {
    let width: Int
    let height: Int
    private let scaleX: Float
    private let scaleY: Float
    private let meters: [Float]
    private let k: CameraIntrinsics

    init(_ depth: DepthMap, confidence: ConfidenceMap?, intrinsics: CameraIntrinsics, minConfidence: UInt8) {
        width = depth.width
        height = depth.height
        scaleX = Float(depth.width) / Float(intrinsics.width)
        scaleY = Float(depth.height) / Float(intrinsics.height)
        k = intrinsics.scaled(toWidth: depth.width, height: depth.height)
        var m = depth.meters
        for i in m.indices {
            let ok = m[i].isFinite && m[i] > 0.1 && m[i] < 6 && (confidence.map { $0.values[i] >= minConfidence } ?? true)
            if !ok { m[i] = 0 }
        }
        meters = m
    }

    /// Plane fit in inverse depth over 7 x 7 depth pixels; nil at depth
    /// edges, holes and grazing views.
    func at(_ pixel: SIMD2<Float>) -> (depth: Float, normal: SIMD3<Float>)? {
        let u = pixel.x * scaleX, v = pixel.y * scaleY
        let x = Int(u), y = Int(v)
        guard x >= 0, y >= 0, x < width, y < height, meters[y * width + x] > 0 else { return nil }
        let center = meters[y * width + x]
        var n: Float = 0, su: Float = 0, sv: Float = 0, sq: Float = 0, suu: Float = 0, svv: Float = 0, suv: Float = 0, suq: Float = 0, svq: Float = 0
        var total = 0, near = 0, nearTotal = 0
        for yy in max(0, y - 3)...min(height - 1, y + 3) {
            for xx in max(0, x - 3)...min(width - 1, x + 3) {
                let d = meters[yy * width + xx]
                let close = abs(xx - x) <= 1 && abs(yy - y) <= 1
                total += 1
                if close { nearTotal += 1 }
                guard d > 0, abs(d - center) < 0.06 * center + 0.02 else { continue }
                if close { near += 1 }
                let a = Float(xx) + 0.5 - u, b = Float(yy) + 0.5 - v, q = 1 / d
                n += 1; su += a; sv += b; sq += q; suu += a * a; svv += b * b; suv += a * b; suq += a * q; svq += b * q
            }
        }
        guard near == nearTotal, Float(n) >= 0.6 * Float(total),
              let s = solve3(SIMD3(n, su, sv), SIMD3(su, suu, suv), SIMD3(sv, suv, svv), SIMD3(sq, suq, svq)), s.x > 0 else { return nil }
        let depth = 1 / s.x
        guard abs(depth - center) < 0.05 * center + 0.02 else { return nil }
        // The plane 1/d = s.x + s.y a + s.z b as a camera-space normal.
        let p0 = k.unproject(u: u, v: v, depth: depth)
        let qa = s.x + s.y, qb = s.x + s.z
        guard qa > 0, qb > 0 else { return nil }
        let e1 = k.unproject(u: u + 1, v: v, depth: 1 / qa) - p0, e2 = k.unproject(u: u, v: v + 1, depth: 1 / qb) - p0
        var normal = normalize(cross(e1, e2))
        guard normal.x.isFinite else { return nil }
        if dot(normal, p0) > 0 { normal = -normal }
        guard -dot(normal, normalize(p0)) > 0.2 else { return nil }
        return (depth, normal)
    }
}
