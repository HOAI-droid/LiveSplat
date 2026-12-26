// Photo detail (E92): what the photos show beyond the model.
//
// Splats that were trained for a short time are soft, but the photos of the
// scan lie next to them. For every photo the difference to the model, drawn
// from the same place, is kept. When the model is looked at from elsewhere,
// the differences of the best few photos are carried over with the depth of
// the splats and added to the picture:
//
//   picture = model + sum of w * (photo / brightness - model at the photo) / sum of w
//
// Measured on photos the training never saw: a quarter of the training with
// photo detail is as good as all of it without (`Bench/README.md`). The
// splats stay as they are, so exported files do not contain the detail.
//
// Platform independent and the reference for the Metal version.

import Foundation

/// Difference between one photo and the model, small enough to keep hundreds
/// of them: brightness in full, color in half resolution, 8 bits each.
public struct PhotoDetail: Sendable {
    /// Camera of the photo at `width` x `height`.
    public var camera: RenderCamera
    /// 1 for a sharp photo, less with motion blur.
    public var trust: Float
    public let width: Int, height: Int
    /// Y of the difference; 128 is zero, a step 1/255. Every level has half
    /// the size of the one before, for views from farther away.
    public let luma: [[UInt8]]
    /// Co and Cg in turns, half the size of `luma`.
    public let chroma: [[UInt8]]
    /// Distance along the viewing axis (fp16 meters), 0 where the photo must not be used.
    public let depthWidth: Int, depthHeight: Int
    public let depth: [UInt16]

    /// Motion blur (pixels at 960 px width) at which a photo counts half.
    static let blurHalf: Float = 1
    public static let levels = 4

    /// - Parameters:
    ///   - picture: the model drawn with `camera`, as large as `photo`.
    ///   - depth: surface of the model from `camera`, any size.
    ///   - hidden: people in the photo.
    public init(photo: ColorImage, picture: ColorImage, depth: DepthMap, camera: RenderCamera, blurAt960: Float = 0,
                hidden: PersonMask? = nil) {
        precondition(photo.width == picture.width && photo.height == picture.height)
        let w = photo.width & ~1, h = photo.height & ~1, stride = photo.width
        let gain = picture.brightness(of: photo) { x, y in hidden?.hides(x, y, width: photo.width, height: photo.height) ?? false }
        let scale = SIMD3<Float>(1 / min(max(gain.x, 0.25), 4), 1 / min(max(gain.y, 0.25), 4), 1 / min(max(gain.z, 0.25), 4))
        let blocks = chunks(h / 2, parts: 16)
        let parts = parallelMap(blocks.count) { part -> ([UInt8], [UInt8]) in
            var luma = [UInt8](repeating: 128, count: blocks[part].count * 2 * w), chroma = [UInt8](repeating: 128, count: blocks[part].count * w)
            photo.rgb.withUnsafeBufferPointer { p in
                picture.rgb.withUnsafeBufferPointer { m in
                    for (row, by) in blocks[part].enumerated() {
                        for bx in 0..<(w / 2) {
                            var co: Float = 0, cg: Float = 0
                            for s in 0..<4 {
                                let x = 2 * bx + (s & 1), o = ((2 * by + (s >> 1)) * stride + x) * 3
                                let r = p[o] * scale.x - m[o], g = p[o + 1] * scale.y - m[o + 1], b = p[o + 2] * scale.z - m[o + 2]
                                luma[(2 * row + (s >> 1)) * w + x] = Self.byte(0.25 * r + 0.5 * g + 0.25 * b)
                                co += 0.5 * (r - b)
                                cg += 0.5 * g - 0.25 * (r + b)
                            }
                            chroma[row * w + 2 * bx] = Self.byte(co / 4)
                            chroma[row * w + 2 * bx + 1] = Self.byte(cg / 4)
                        }
                    }
                }
            }
            return (luma, chroma)
        }
        var y = [parts.flatMap(\.0)], c = [parts.flatMap(\.1)]
        for level in 1..<Self.levels {
            y.append(Self.halved(y[level - 1], width: w >> (level - 1), height: h >> (level - 1), channels: 1))
            c.append(Self.halved(c[level - 1], width: w >> level, height: h >> level, channels: 2))
        }
        luma = y
        chroma = c
        width = w
        height = h
        let surface = hidden?.removed(from: depth) ?? depth
        depthWidth = surface.width
        depthHeight = surface.height
        self.depth = surface.meters.map { $0 > 0 && $0.isFinite ? halfBits($0) : 0 }
        self.camera = camera
        if w != photo.width || h != photo.height {
            self.camera.intrinsics.width = w
            self.camera.intrinsics.height = h
        }
        let blur = blurAt960 / Self.blurHalf
        trust = 1 / (1 + blur * blur)
    }

    @inline(__always) private static func byte(_ v: Float) -> UInt8 { UInt8(min(max(v * 255 + 128, 0), 255).rounded()) }

    /// Mean of every 2 x 2 values.
    private static func halved(_ a: [UInt8], width w: Int, height h: Int, channels n: Int) -> [UInt8] {
        let hw = max(1, w / 2), hh = max(1, h / 2), dx = w > 1 ? n : 0, dy = h > 1 ? w * n : 0
        var out = [UInt8](repeating: 0, count: hw * hh * n)
        a.withUnsafeBufferPointer { a in
            out.withUnsafeMutableBufferPointer { out in
                for y in 0..<hh {
                    for x in 0..<(hw * n) {
                        let o: Int = (2 * y * w + 2 * (x / n)) * n + x % n
                        let top: Int = Int(a[o]) + Int(a[o + dx]), low: Int = Int(a[o + dy]) + Int(a[o + dy + dx])
                        out[y * hw * n + x] = UInt8((top + low + 2) / 4)
                    }
                }
            }
        }
        return out
    }

    /// Memory of one photo with all levels and the depth in half resolution.
    public static func bytes(width: Int, height: Int) -> Int { width * height * 2 + (width / 2) * (height / 2) * 2 }

    /// Which of the places the photo shows, one bit each.
    public func sees(_ places: [SIMD3<Float>]) -> [UInt64] {
        Self.sees(places, camera: camera) { u, v in
            floatFromHalf(self.depth[Int(v * Float(self.depthHeight)) * self.depthWidth + Int(u * Float(self.depthWidth))])
        }
    }

    /// `depth`: surface of the model seen from `camera`, any size.
    public static func sees(_ places: [SIMD3<Float>], camera: RenderCamera, depth: DepthMap) -> [UInt64] {
        sees(places, camera: camera) { u, v in depth[Int(u * Float(depth.width)), Int(v * Float(depth.height))] }
    }

    private static func sees(_ places: [SIMD3<Float>], camera: RenderCamera, depth: (Float, Float) -> Float) -> [UInt64] {
        var bits = [UInt64](repeating: 0, count: (places.count + 63) / 64)
        let view = camera.view, k = camera.intrinsics
        for (i, p) in places.enumerated() {
            let q = view.transform(p), z = -q.z
            guard z > camera.near else { continue }
            let u = (k.fx * q.x / z + k.cx) / Float(k.width), v = (k.cy - k.fy * q.y / z) / Float(k.height)
            guard u >= 0, v >= 0, u < 1, v < 1 else { continue }
            let there = depth(u, v)
            if there > 0, abs(there - z) < 0.08 * z + 0.01 { bits[i / 64] |= 1 << UInt64(i % 64) }
        }
        return bits
    }
}

public extension ColorImage {
    /// Brightness of `photo` relative to this picture, per channel: the camera
    /// changes its exposure between photos, the splats cannot know it.
    func brightness(of photo: ColorImage, ignoring hidden: (Int, Int) -> Bool = { _, _ in false }) -> SIMD3<Float> {
        precondition(width == photo.width && height == photo.height)
        var xy = SIMD3<Float>.zero, xx = SIMD3<Float>(repeating: 1e-6)
        for y in 0..<height {
            var rowXY = SIMD3<Float>.zero, rowXX = SIMD3<Float>.zero // sums per row keep fp32 exact enough
            for x in 0..<width where !hidden(x, y) {
                let m = self[x, y]
                rowXY += m * photo[x, y]
                rowXX += m * m
            }
            xy += rowXY
            xx += rowXX
        }
        return xy / xx
    }
}

public enum PhotoDetails {
    /// Angle (radians) between the two directions to a place at which a photo
    /// counts a third: gloss and small errors of the depth grow with it.
    public static let angle: Float = 12 * .pi / 180
    /// How far the surfaces of model and photo may be apart: share of the distance and meters.
    public static let tolerance: Float = 0.02, slack: Float = 0.005
    /// Photos fade out towards their border, in shares of the width.
    public static let border: Float = 0.05
    /// Weight of the best photo from which on the detail counts fully.
    public static let full: Float = 0.1
    /// Photos the shader mixes at a time; some of them may be fading out.
    public static let slots = 8
    /// Photos chosen for a view.
    public static let chosen = 6

    /// How much a photo may say about a place, 0...1, without the comparison of depths.
    /// - Parameters:
    ///   - a: from the viewer to the place.
    ///   - b: from the photo to the place.
    @inline(__always)
    static func weight(_ a: SIMD3<Float>, _ b: SIMD3<Float>, trust: Float) -> Float {
        let la = length(a), lb = length(b)
        // angle² is 2 (1 - cos) for the small angles that matter.
        let turn = 2 * (1 - min(1, dot(a, b) / (la * lb)))
        return exp(-turn / (angle * angle)) * min(1, la / lb) * trust
    }

    /// Half a level finer than the size in the picture asks for: sharper, and still without flicker.
    public static let bias: Float = 0.5

    /// Level of the photo that fits the size in the picture (0: the finest).
    @inline(__always)
    static func level(photoFocal: Float, photoDepth: Float, focal: Float, depth: Float) -> Float {
        min(max(log2(photoFocal * depth / (photoDepth * focal)) - bias, 0), Float(PhotoDetail.levels - 1))
    }

    /// The picture with the detail of the photos; reference for `photo_detail` in the shader.
    /// - Parameters:
    ///   - depth: surface of the model from `camera`, as large as `picture`, 0 = none.
    ///   - photos: with their share while they fade in and out.
    public static func compose(_ picture: ColorImage, depth: DepthMap, camera: RenderCamera, photos: [(photo: PhotoDetail, share: Float)]) -> ColorImage {
        precondition(depth.width == picture.width && depth.height == picture.height)
        let w = picture.width, h = picture.height, k = camera.intrinsics, eye = camera.position, pose = camera.pose
        let views = photos.map { ($0.photo, $0.photo.camera.view, $0.photo.camera.position, $0.share) }
        let rows = parallelMap(h) { y -> [Float] in
            var out = Array(picture.rgb[(y * w * 3)..<((y + 1) * w * 3)])
            for x in 0..<w {
                let z = depth[x, y]
                guard z > 0 else { continue }
                let place = pose.transform(k.unproject(u: Float(x) + 0.5, v: Float(y) + 0.5, depth: z)), a = place - eye
                var sum = SIMD3<Float>.zero, total: Float = 0, best: Float = 0
                for (photo, view, center, share) in views {
                    let q = view.transform(place), d = -q.z, s = photo.camera.intrinsics
                    guard d > photo.camera.near else { continue }
                    let u = (s.fx * q.x / d + s.cx) / Float(photo.width), v = (s.cy - s.fy * q.y / d) / Float(photo.height)
                    let inside = min(min(u, 1 - u), min(v, 1 - v) * Float(photo.height) / Float(photo.width))
                    guard inside > 0 else { continue }
                    let there = floatFromHalf(photo.depth[Int(v * Float(photo.depthHeight)) * photo.depthWidth + Int(u * Float(photo.depthWidth))])
                    let off = abs(there - d) / (tolerance * d + slack)
                    guard there > 0, off < 2 else { continue }
                    let weight = weight(a, place - center, trust: photo.trust) * min(1, inside / border) * exp(-off * off)
                    best = max(best, weight * share)
                    let part = share * weight * weight
                    total += part
                    sum += part * photo.sample(u, v, level: level(photoFocal: s.fx, photoDepth: d, focal: k.fx, depth: z))
                }
                guard total > 1e-7 else { continue }
                let c = sum * (min(1, best / full) / total), t = c.x - c.z // Y, Co, Cg
                out[x * 3] += t + c.y
                out[x * 3 + 1] += c.x + c.z
                out[x * 3 + 2] += t - c.y
            }
            return out
        }
        return ColorImage(width: w, height: h, rgb: rows.flatMap { $0 })
    }

    /// Size and number of photos that fit into the memory: large photos for
    /// small scans, a selection for very large ones.
    public static func plan(photos: Int, width: Int, height: Int, budget: Int) -> (width: Int, height: Int, count: Int) {
        guard photos > 0, width > 0, height > 0 else { return (0, 0, 0) }
        for w in [1920, 1440, 960] where w <= width || w == 960 {
            let used = min(w, width) & ~1, h = (used * height / width) & ~1, fit = budget / max(1, PhotoDetail.bytes(width: used, height: h))
            if fit >= photos { return (used, h, photos) }
            if w == 960 { return (used, h, fit) }
        }
        return (0, 0, 0)
    }

    /// Order in which photos are loaded: `first`, soon a few from everywhere, then the gaps.
    public static func order(_ count: Int, first: [Int] = [], step: Int = 8) -> [Int] {
        var out: [Int] = [], seen = Set<Int>(), step = step
        for i in first where i < count && seen.insert(i).inserted { out.append(i) }
        while step >= 1 {
            for i in stride(from: 0, to: count, by: step) where seen.insert(i).inserted { out.append(i) }
            step /= 2
        }
        return out
    }

    /// Places on the model by which photos are chosen, spread like its splats.
    public static func places(_ cloud: GaussianCloud, count: Int = 6144) -> [SIMD3<Float>] {
        let step = max(1, cloud.count / count)
        return stride(from: 0, to: cloud.count, by: step).filter { cloud.logitOpacities[$0] > 0 }.map { cloud.position($0) }
    }
}

extension PhotoDetail {
    /// Y, Co, Cg at a place in the photo (0...1), as the texture unit reads it.
    @inline(__always)
    func sample(_ u: Float, _ v: Float, level: Float) -> SIMD3<Float> {
        let fine = min(Int(level), Self.levels - 1), t = level - Float(fine)
        let a = read(u, v, fine)
        return ((t > 0 ? a * (1 - t) + read(u, v, fine + 1) * t : a) - 128) / 255
    }

    @inline(__always)
    private func read(_ u: Float, _ v: Float, _ level: Int) -> SIMD3<Float> {
        @inline(__always) func mix(_ w: Int, _ h: Int, _ read: (Int) -> SIMD2<Float>) -> SIMD2<Float> {
            let x = u * Float(w) - 0.5, y = v * Float(h) - 0.5, fx = x.rounded(.down), fy = y.rounded(.down), a = x - fx, b = y - fy
            let x0 = min(max(Int(fx), 0), w - 1), x1 = min(max(Int(fx) + 1, 0), w - 1)
            let y0 = min(max(Int(fy), 0), h - 1), y1 = min(max(Int(fy) + 1, 0), h - 1)
            let top = read(y0 * w + x0) * (1 - a) + read(y0 * w + x1) * a, low = read(y1 * w + x0) * (1 - a) + read(y1 * w + x1) * a
            return top * (1 - b) + low * b
        }
        let l = mix(width >> level, height >> level) { SIMD2(Float(luma[level][$0]), 0) }
        let c = mix(width >> (level + 1), height >> (level + 1)) { SIMD2(Float(chroma[level][2 * $0]), Float(chroma[level][2 * $0 + 1])) }
        return SIMD3(l.x, c.x, c.y)
    }
}

/// Chooses the photos for a view: those that together show most of the
/// visible places from nearby and from a similar direction.
public struct PhotoChooser: Sendable {
    struct Photo: Sendable {
        var center: SIMD3<Float>
        var trust: Float
        var sees: [UInt64]
    }

    public let places: [SIMD3<Float>]
    private(set) var photos: [Photo] = []
    public var count: Int { photos.count }

    public init(places: [SIMD3<Float>]) { self.places = places }

    public mutating func add(center: SIMD3<Float>, trust: Float, sees: [UInt64]) {
        photos.append(Photo(center: center, trust: trust, sees: sees))
    }

    /// Cells along the longer side of the picture; the nearest place in each stands for what is visible there.
    private static let cells = 12

    /// Indices of the best photos. `current` ones have an advantage, so that
    /// the choice does not flip back and forth between equals.
    public func choose(for camera: RenderCamera, current: [Int] = [], count: Int = PhotoDetails.chosen) -> [Int] {
        guard !photos.isEmpty else { return [] }
        let view = camera.view, k = camera.intrinsics, eye = camera.position
        let size = Float(max(k.width, k.height)) / Float(Self.cells)
        let nx = max(1, Int((Float(k.width) / size).rounded(.up))), ny = max(1, Int((Float(k.height) / size).rounded(.up)))
        var nearest = [(place: Int, z: Float)](repeating: (-1, .infinity), count: nx * ny)
        for (i, p) in places.enumerated() {
            let q = view.transform(p), z = -q.z
            guard z > camera.near else { continue }
            let u = k.fx * q.x / z + k.cx, v = k.cy - k.fy * q.y / z
            guard u >= 0, v >= 0, u < Float(k.width), v < Float(k.height) else { continue }
            let cell = min(ny - 1, Int(v / size)) * nx + min(nx - 1, Int(u / size))
            if z < nearest[cell].z { nearest[cell] = (i, z) }
        }
        let visible = nearest.map(\.place).filter { $0 >= 0 }
        let weights = photos.map { photo in
            visible.map { i -> Float in
                guard photo.sees[i / 64] >> UInt64(i % 64) & 1 == 1 else { return 0 }
                return PhotoDetails.weight(places[i] - eye, places[i] - photo.center, trust: photo.trust)
            }
        }
        var have = [Float](repeating: 0, count: visible.count), chosen: [Int] = []
        while chosen.count < count {
            var best = -1, most: Float = 1e-4
            for (i, w) in weights.enumerated() where !chosen.contains(i) {
                var gain: Float = 0
                for j in have.indices { gain += w[j] / (1 + 4 * have[j]) }
                if current.contains(i) { gain *= 1.25 }
                if gain > most { (best, most) = (i, gain) }
            }
            guard best >= 0 else { break }
            chosen.append(best)
            for j in have.indices { have[j] += weights[best][j] }
        }
        return chosen
    }
}

/// Lets photos fade in and out as the choice changes; a sudden change would flicker.
public struct PhotoFader: Hashable, Sendable {
    /// Seconds for a full fade.
    public static let duration: Float = 0.3

    public private(set) var shown: [(photo: Int, share: Float)] = []
    /// Photos to be shown.
    public private(set) var wanted: [Int] = []

    public init() {}

    public static func == (a: PhotoFader, b: PhotoFader) -> Bool {
        a.wanted == b.wanted && a.shown.map(\.photo) == b.shown.map(\.photo) && a.shown.map(\.share) == b.shown.map(\.share)
    }
    public func hash(into hasher: inout Hasher) { hasher.combine(wanted) }

    public var isResting: Bool { shown.count == wanted.count && shown.allSatisfy { $0.share == 1 && wanted.contains($0.photo) } }

    /// Moves on by `seconds`; nil shows the wanted photos at once.
    public mutating func update(wanted: [Int], seconds: Float?) {
        self.wanted = Array(wanted.prefix(PhotoDetails.slots))
        guard let seconds else {
            shown = self.wanted.map { ($0, 1) }
            return
        }
        let step = max(0, seconds) / Self.duration
        for i in shown.indices {
            let target: Float = self.wanted.contains(shown[i].photo) ? 1 : 0
            shown[i].share = target > shown[i].share ? min(target, shown[i].share + step) : max(target, shown[i].share - step)
        }
        shown.removeAll { $0.share <= 0 }
        // The best ones first; the others wait for a free place.
        for photo in self.wanted where shown.count < PhotoDetails.slots && !shown.contains(where: { $0.photo == photo }) {
            shown.append((photo, min(1, max(step, 0.001))))
        }
    }
}

/// Viewer camera and limits as `photo_detail` in the shader reads them.
struct PhotoDetailUniforms {
    var pose: (SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>)
    var intrinsics: SIMD4<Float>
    /// 1 / angle², tolerance, slack, border.
    var limits: SIMD4<Float>
    /// Weight for the full detail, number of photos, bias and last of the levels.
    var more: SIMD4<Float>

    init(camera: RenderCamera, photos: Int) {
        let p = camera.pose, k = camera.intrinsics
        pose = (p.c0, p.c1, p.c2, p.c3)
        intrinsics = SIMD4(k.fx, k.fy, k.cx, k.cy)
        limits = SIMD4(1 / (PhotoDetails.angle * PhotoDetails.angle), PhotoDetails.tolerance, PhotoDetails.slack, PhotoDetails.border)
        more = SIMD4(PhotoDetails.full, Float(photos), PhotoDetails.bias, Float(PhotoDetail.levels - 1))
    }
}

/// One photo as the shader reads it.
struct PhotoDetailView {
    /// World to camera.
    var view: (SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>)
    /// fx, fy, cx, cy in shares of the width and height.
    var lens: SIMD4<Float>
    /// Place of the camera, trust.
    var center: SIMD4<Float>
    /// Share while fading, layer in the textures, height / width, fx in pixels.
    var more: SIMD4<Float>

    init(camera: RenderCamera, trust: Float, share: Float, layer: Int) {
        let v = camera.view, k = camera.intrinsics, w = Float(k.width), h = Float(k.height)
        view = (v.c0, v.c1, v.c2, v.c3)
        lens = SIMD4(k.fx / w, k.fy / h, k.cx / w, k.cy / h)
        center = SIMD4(camera.position, trust)
        more = SIMD4(share, Float(layer), h / w, k.fx)
    }
}
