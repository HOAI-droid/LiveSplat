// Pixels of a keyframe that show a person (E67). They are left out of the
// alignment, the start splats and the training, so people who walked through
// the scan do not end up as ghosts in the model.
//
// Platform independent; the detector is in PersonDetector.swift.

import Foundation

public struct PersonMask: Hashable, Sendable {
    public var width: Int
    public var height: Int
    /// Row-major, true = person, not used.
    public var hidden: [Bool]

    public init(width: Int, height: Int, hidden: [Bool]) {
        precondition(hidden.count == width * height)
        self.width = width
        self.height = height
        self.hidden = hidden
    }

    public var isEmpty: Bool { !hidden.contains(true) }
    public var share: Float { Float(hidden.count { $0 }) / Float(max(1, hidden.count)) }

    /// Nearest pixel of the mask for pixel (x, y) of an image of another size.
    @inline(__always)
    public func hides(_ x: Int, _ y: Int, width w: Int, height h: Int) -> Bool {
        hidden[min(height - 1, (2 * y + 1) * height / (2 * h)) * width + min(width - 1, (2 * x + 1) * width / (2 * w))]
    }

    public func scaled(width w: Int, height h: Int) -> PersonMask {
        if w == width, h == height { return self }
        var out = [Bool](repeating: false, count: w * h)
        for y in 0..<h { for x in 0..<w { out[y * w + x] = hides(x, y, width: w, height: h) } }
        return PersonMask(width: w, height: h, hidden: out)
    }

    /// Grown by `radius` pixels in every direction (square).
    public func grown(by radius: Int) -> PersonMask {
        guard radius > 0 else { return self }
        var rows = hidden, out = hidden
        for y in 0..<height {
            var last = -radius - 1
            for x in 0..<width { if hidden[y * width + x] { last = x }; if x - last <= radius { rows[y * width + x] = true } }
            last = width + radius
            for x in Swift.stride(from: width - 1, through: 0, by: -1) { if hidden[y * width + x] { last = x }; if last - x <= radius { rows[y * width + x] = true } }
        }
        out = rows
        for x in 0..<width {
            var last = -radius - 1
            for y in 0..<height { if rows[y * width + x] { last = y }; if y - last <= radius { out[y * width + x] = true } }
            last = height + radius
            for y in Swift.stride(from: height - 1, through: 0, by: -1) { if rows[y * width + x] { last = y }; if last - y <= radius { out[y * width + x] = true } }
        }
        return PersonMask(width: width, height: height, hidden: out)
    }

    /// Depth without the measurements on people. One depth pixel covers
    /// several of the mask; any hidden one among a few samples counts.
    public func removed(from depth: DepthMap) -> DepthMap {
        var out = depth
        for y in 0..<depth.height {
            for x in 0..<depth.width {
                let hit = hides(2 * x, 2 * y, width: 2 * depth.width, height: 2 * depth.height)
                    || hides(2 * x + 1, 2 * y, width: 2 * depth.width, height: 2 * depth.height)
                    || hides(2 * x, 2 * y + 1, width: 2 * depth.width, height: 2 * depth.height)
                    || hides(2 * x + 1, 2 * y + 1, width: 2 * depth.width, height: 2 * depth.height)
                if hit { out.meters[y * depth.width + x] = 0 }
            }
        }
        return out
    }

    // MARK: From a detector's confidence

    public struct Cleaning: Sendable {
        /// Confidence (0...255) from which a pixel counts as person.
        public var threshold: UInt8 = 100
        /// Smaller regions are noise (share of the image).
        public var minShare: Float = 0.000_5
        /// Safety margin around people (share of the image width): soft edges, hair, motion blur.
        public var margin: Float = 0.012
        /// A region this flat (share of its LiDAR points on one plane) that
        /// lies on the surface around it is a picture, not a person.
        public var flatShare: Float = 0.9
        public var surroundingShare: Float = 0.5
        public init() {}
    }

    /// Turns a detector's confidence into the pixels to leave out. Photos and
    /// posters of people stay: LiDAR sees them as part of the wall.
    public init(confidence: [UInt8], width: Int, height: Int, depth: DepthMap?, cleaning c: Cleaning = .init()) {
        self.init(width: width, height: height, hidden: confidence.map { $0 >= c.threshold })
        var region = [Int32](repeating: 0, count: width * height), next: Int32 = 0
        var queue: [Int32] = []
        for seed in 0..<(width * height) where hidden[seed] && region[seed] == 0 {
            next += 1
            queue = [Int32(seed)]
            region[seed] = next
            var head = 0
            while head < queue.count {
                let i = Int(queue[head]), x = i % width, y = i / width
                head += 1
                func visit(_ j: Int) { if hidden[j], region[j] == 0 { region[j] = next; queue.append(Int32(j)) } }
                if x > 0 { visit(i - 1) }
                if x + 1 < width { visit(i + 1) }
                if y > 0 { visit(i - width) }
                if y + 1 < height { visit(i + width) }
            }
            if Float(queue.count) < c.minShare * Float(width * height) || depth.map({ isPicture(queue, $0, c) }) == true {
                for i in queue { hidden[Int(i)] = false }
            }
        }
        self = grown(by: Int((c.margin * Float(width)).rounded(.up)))
    }

    private func isPicture(_ pixels: [Int32], _ depth: DepthMap, _ c: Cleaning) -> Bool {
        var inside = PersonMask(width: width, height: height, hidden: .init(repeating: false, count: width * height))
        for i in pixels { inside.hidden[Int(i)] = true }
        let around = inside.grown(by: max(2, width / 25))
        // Inverse depth of a plane is linear in the pixel coordinates.
        typealias Sample = (u: Double, v: Double, z: Double)
        var own: [Sample] = [], ring: [Sample] = []
        for y in 0..<depth.height {
            for x in 0..<depth.width {
                let z = depth[x, y]
                guard z.isFinite, z > 0, around.hides(x, y, width: depth.width, height: depth.height) else { continue }
                let s = (Double(x) / Double(depth.width) - 0.5, Double(y) / Double(depth.width) - 0.5, Double(z))
                if inside.hides(x, y, width: depth.width, height: depth.height) { own.append(s) } else { ring.append(s) }
            }
        }
        guard own.count >= 30, ring.count >= 30 else { return false }
        func fit(_ samples: [Sample]) -> SIMD3<Double>? {
            var m = [[Double]](repeating: [0, 0, 0, 0], count: 3)
            for s in samples {
                let row = [s.u, s.v, 1], target = 1 / s.z
                for a in 0..<3 {
                    for b in 0..<3 { m[a][b] += row[a] * row[b] }
                    m[a][3] += row[a] * target
                }
            }
            for a in 0..<3 {
                let p = (a..<3).max { abs(m[$0][a]) < abs(m[$1][a]) }!
                m.swapAt(a, p)
                guard abs(m[a][a]) > 1e-9 else { return nil }
                for b in 0..<3 where b != a {
                    let f = m[b][a] / m[a][a]
                    for k in a..<4 { m[b][k] -= f * m[a][k] }
                }
            }
            return SIMD3(m[0][3] / m[0][0], m[1][3] / m[1][1], m[2][3] / m[2][2])
        }
        func offset(_ s: Sample, _ p: SIMD3<Double>) -> Double {
            let inverse = p.x * s.u + p.y * s.v + p.z
            return inverse > 0.01 ? abs(1 / inverse - s.z) : .infinity
        }
        guard var plane = fit(own) else { return false }
        // Once more without the worst tenth (frame, edge pixels).
        let sorted = own.sorted { offset($0, plane) < offset($1, plane) }
        plane = fit(Array(sorted.prefix(sorted.count * 9 / 10))) ?? plane
        let flat = own.count { offset($0, plane) < 0.012 + 0.008 * $0.z }
        guard Float(flat) >= c.flatShare * Float(own.count) else { return false }
        let level = ring.count { offset($0, plane) < 0.05 + 0.01 * $0.z }
        return Float(level) >= c.surroundingShare * Float(ring.count)
    }

    // MARK: Files

    /// 8-bit PNG as Nerfstudio and COLMAP want it: 0 = ignore, 255 = use.
    public var png: Data { PNGEncoder.gray8(width: width, height: height, pixels: hidden.map { $0 ? 0 : 255 }, compressed: true) }

    public init(png: Data) throws {
        let g = try StoredPNGReader.gray8(png)
        self.init(width: g.width, height: g.height, hidden: g.values.map { $0 < 128 })
    }
}

extension ColorImage {
    /// The image after `turns` clockwise quarter turns.
    func turned(_ turns: Int) -> ColorImage {
        let t = ((turns % 4) + 4) % 4
        if t == 0 { return self }
        var out = ColorImage(width: t == 2 ? width : height, height: t == 2 ? height : width)
        for y in 0..<height {
            for x in 0..<width {
                let (u, v) = Self.turn(x, y, width, height, t)
                out[u, v] = self[x, y]
            }
        }
        return out
    }

    /// Where pixel (x, y) of a w x h image lands after `t` clockwise quarter turns.
    static func turn(_ x: Int, _ y: Int, _ w: Int, _ h: Int, _ t: Int) -> (Int, Int) {
        switch t {
        case 1: (h - 1 - y, x)
        case 2: (w - 1 - x, h - 1 - y)
        case 3: (y, w - 1 - x)
        default: (x, y)
        }
    }
}
