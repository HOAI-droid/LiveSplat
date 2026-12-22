// Cutting tools of the viewer (E74): basic shapes that keep or remove what
// lies inside. Drawn on the picture (circle, rectangle) they reach through
// the whole scene as seen from there; box and cylinder stand in space.
// Cuts are kept as a list next to the scan, the splats stay untouched, so
// every step can be taken back.
//
// Platform independent.

import Foundation

public struct SplatCut: Codable, Equatable, Sendable {
    /// Upright cylinder.
    public struct Cylinder: Codable, Equatable, Sendable {
        /// Middle of the axis at the bottom.
        public var base: SIMD3<Float>
        public var radius: Float
        public var height: Float

        public init(base: SIMD3<Float>, radius: Float, height: Float) {
            self.base = base
            self.radius = radius
            self.height = height
        }
    }

    /// Circle or rectangle on the picture of a camera.
    public struct Outline: Codable, Equatable, Sendable {
        public var eye: SIMD3<Float>
        public var right: SIMD3<Float>
        public var up: SIMD3<Float>
        public var forward: SIMD3<Float>
        /// Middle and half size on the image plane one meter ahead.
        public var center: SIMD2<Float>
        public var half: SIMD2<Float>
        public var isRound: Bool

        /// - Parameters:
        ///   - start: where the finger came down, in pixels of `camera`: the
        ///     middle of a circle, one corner of a rectangle.
        ///   - end: where it is now.
        public init(camera: RenderCamera, from start: SIMD2<Float>, to end: SIMD2<Float>, round: Bool) {
            let pose = camera.pose, k = camera.intrinsics
            eye = pose.translation
            right = pose.rotate(SIMD3(1, 0, 0))
            up = pose.rotate(SIMD3(0, 1, 0))
            forward = pose.rotate(SIMD3(0, 0, -1))
            func plane(_ p: SIMD2<Float>) -> SIMD2<Float> { SIMD2((p.x - k.cx) / k.fx, (k.cy - p.y) / k.fy) }
            let a = plane(start), b = plane(end), d = b - a
            isRound = round
            center = round ? a : (a + b) / 2
            half = round ? SIMD2(repeating: (d * d).sum().squareRoot()) : SIMD2(abs(d.x), abs(d.y)) / 2
        }

        public func contains(_ point: SIMD3<Float>) -> Bool {
            let d = point - eye, ahead = dot(d, forward)
            guard ahead > 0 else { return false }
            let q = (SIMD2(dot(d, right), dot(d, up)) / ahead - center)
            if isRound { return (q * q).sum() <= half.x * half.x }
            return abs(q.x) <= half.x && abs(q.y) <= half.y
        }
    }

    public enum Shape: Codable, Equatable, Sendable {
        case box(ClipBox)
        case cylinder(Cylinder)
        case outline(Outline)
    }

    public var shape: Shape
    /// true: everything outside goes; false: everything inside goes.
    public var keepsInside: Bool

    public init(_ shape: Shape, keepsInside: Bool = true) {
        self.shape = shape
        self.keepsInside = keepsInside
    }

    public func keeps(_ point: SIMD3<Float>) -> Bool {
        let inside = switch shape {
        case .box(let box): box.contains(point)
        case .cylinder(let c): point.y >= c.base.y && point.y <= c.base.y + c.height
            && (point.x - c.base.x) * (point.x - c.base.x) + (point.z - c.base.z) * (point.z - c.base.z) <= c.radius * c.radius
        case .outline(let outline): outline.contains(point)
        }
        return inside == keepsInside
    }
}

public extension GaussianCloud {
    /// The splats whose centers survive the clip box and all cuts, in their original order.
    func clipped(to box: ClipBox?, cuts: [SplatCut]) -> GaussianCloud {
        if box == nil && cuts.isEmpty { return self }
        return subset((0..<count).filter { i in
            let p = position(i)
            return box?.contains(p) ?? true && cuts.allSatisfy { $0.keeps(p) }
        })
    }

    static let removedColor = SIMD3<Float>(0.95, 0.15, 0.15)

    /// What `cut` would remove in red.
    func marked(_ cut: SplatCut) -> GaussianCloud {
        var out = self
        let rest = restCoefficients * 3
        for i in 0..<count where !cut.keeps(position(i)) {
            let dc = SIMD3(shDC[i * 3], shDC[i * 3 + 1], shDC[i * 3 + 2]) * Self.shC0 + 0.5
            let luma = min(max(0.299 * dc.x + 0.587 * dc.y + 0.114 * dc.z, 0), 1)
            let color = (Self.removedColor * (0.3 + 0.7 * luma) - 0.5) / Self.shC0
            for c in 0..<3 { out.shDC[i * 3 + c] = color[c] }
            for r in 0..<rest { out.shRest[i * rest + r] = 0 }
        }
        return out
    }
}
