// Rigid transforms and pinhole intrinsics in LiveSplat's internal convention:
// meters, Y up, right-handed, cameras looking down -Z (ARKit = OpenGL).
//
// Uses the standard library's SIMD types so the code also builds on Linux;
// conversions from the Apple `simd` matrix types are provided where available.

import Foundation
#if canImport(simd)
import simd
#endif

/// 4x4 rigid transform, column-major, last row (0, 0, 0, 1).
/// For cameras: camera-to-world.
public struct Pose: Hashable, Sendable {
    public var c0: SIMD4<Float>
    public var c1: SIMD4<Float>
    public var c2: SIMD4<Float>
    public var c3: SIMD4<Float>

    public init(c0: SIMD4<Float>, c1: SIMD4<Float>, c2: SIMD4<Float>, c3: SIMD4<Float>) {
        self.c0 = c0
        self.c1 = c1
        self.c2 = c2
        self.c3 = c3
    }

    public static let identity = Pose(
        c0: [1, 0, 0, 0], c1: [0, 1, 0, 0], c2: [0, 0, 1, 0], c3: [0, 0, 0, 1]
    )

    /// Rotation about a unit axis by `angle` radians, then translation.
    public init(axis: SIMD3<Float>, angle: Float, translation: SIMD3<Float> = .zero) {
        let a = axis / (axis * axis).sum().squareRoot()
        let c = cos(angle), s = sin(angle), t = 1 - c
        let r0 = SIMD3<Float>(t * a.x * a.x + c, t * a.x * a.y + s * a.z, t * a.x * a.z - s * a.y)
        let r1 = SIMD3<Float>(t * a.x * a.y - s * a.z, t * a.y * a.y + c, t * a.y * a.z + s * a.x)
        let r2 = SIMD3<Float>(t * a.x * a.z + s * a.y, t * a.y * a.z - s * a.x, t * a.z * a.z + c)
        self.init(
            c0: SIMD4(r0, 0), c1: SIMD4(r1, 0), c2: SIMD4(r2, 0), c3: SIMD4(translation, 1)
        )
    }

    public var translation: SIMD3<Float> {
        get { SIMD3(c3.x, c3.y, c3.z) }
        set { c3 = SIMD4(newValue, 1) }
    }

    /// Composition: `a * b` applies b first, then a.
    public static func * (a: Pose, b: Pose) -> Pose {
        func apply(_ c: SIMD4<Float>) -> SIMD4<Float> { a.c0 * c.x + a.c1 * c.y + a.c2 * c.z + a.c3 * c.w }
        return Pose(c0: apply(b.c0), c1: apply(b.c1), c2: apply(b.c2), c3: apply(b.c3))
    }

    /// Small rigid motion from a rotation vector (radians) and a translation.
    public static func exp(rotation w: SIMD3<Float>, translation: SIMD3<Float>) -> Pose {
        let angle = (w * w).sum().squareRoot()
        guard angle > 1e-12 else { return Pose(c0: [1, 0, 0, 0], c1: [0, 1, 0, 0], c2: [0, 0, 1, 0], c3: SIMD4(translation, 1)) }
        return Pose(axis: w / angle, angle: angle, translation: translation)
    }

    /// Applies the transform to a point.
    public func transform(_ p: SIMD3<Float>) -> SIMD3<Float> {
        let r = c0 * p.x + c1 * p.y + c2 * p.z + c3
        return SIMD3(r.x, r.y, r.z)
    }

    /// Angle in radians of the relative rotation between two poses.
    public func rotationAngle(to other: Pose) -> Float {
        // trace(R1^T R2) = sum of dot products of matching columns.
        func dot3(_ a: SIMD4<Float>, _ b: SIMD4<Float>) -> Float { a.x * b.x + a.y * b.y + a.z * b.z }
        let trace = dot3(c0, other.c0) + dot3(c1, other.c1) + dot3(c2, other.c2)
        return acos(min(max((trace - 1) / 2, -1), 1))
    }

    public func distance(to other: Pose) -> Float {
        let d = translation - other.translation
        return (d * d).sum().squareRoot()
    }

    /// Row-major 4x4 array as used by transforms.json.
    public var rows: [[Float]] {
        (0..<4).map { r in [c0[r], c1[r], c2[r], c3[r]] }
    }

    /// Inverse of a rigid transform: (R^T, -R^T t).
    public var inverse: Pose {
        let r0 = SIMD3(c0.x, c1.x, c2.x), r1 = SIMD3(c0.y, c1.y, c2.y), r2 = SIMD3(c0.z, c1.z, c2.z)
        let t = translation
        func d(_ c: SIMD4<Float>) -> Float { c.x * t.x + c.y * t.y + c.z * t.z }
        let it = -SIMD3(d(c0), d(c1), d(c2))
        return Pose(c0: SIMD4(r0, 0), c1: SIMD4(r1, 0), c2: SIMD4(r2, 0), c3: SIMD4(it, 1))
    }

    /// Camera-to-world pose of a camera at `eye` looking at `target`, Y up.
    public static func lookAt(eye: SIMD3<Float>, target: SIMD3<Float>, up: SIMD3<Float> = [0, 1, 0]) -> Pose {
        func normalize(_ v: SIMD3<Float>) -> SIMD3<Float> { v / (v * v).sum().squareRoot() }
        func cross(_ a: SIMD3<Float>, _ b: SIMD3<Float>) -> SIMD3<Float> {
            SIMD3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x)
        }
        let back = normalize(eye - target)        // +Z points away from the view direction
        let right = normalize(cross(up, back))
        let trueUp = cross(back, right)
        return Pose(c0: SIMD4(right, 0), c1: SIMD4(trueUp, 0), c2: SIMD4(back, 0), c3: SIMD4(eye, 1))
    }

    public var isFinite: Bool {
        [c0, c1, c2, c3].allSatisfy { $0.x.isFinite && $0.y.isFinite && $0.z.isFinite && $0.w.isFinite }
    }
}

/// Pinhole intrinsics in pixels for an image of `width` x `height`.
/// Continuous pixel coordinates: the center of pixel (i, j) is (i + 0.5, j + 0.5).
public struct CameraIntrinsics: Hashable, Sendable {
    public var fx: Float
    public var fy: Float
    public var cx: Float
    public var cy: Float
    public var width: Int
    public var height: Int

    public init(fx: Float, fy: Float, cx: Float, cy: Float, width: Int, height: Int) {
        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy
        self.width = width
        self.height = height
    }

    /// Slope up to which the projection of a splat follows its direction: 1.3
    /// times the farther image edge (as 3DGS). Cutouts (E77) lie off the center.
    public var guardSlope: SIMD2<Float> {
        SIMD2(1.3 * max(cx, Float(width) - cx) / fx, 1.3 * max(cy, Float(height) - cy) / fy)
    }

    /// Same camera, resampled to another resolution (e.g. LiDAR depth 256 x 192).
    public func scaled(toWidth newWidth: Int, height newHeight: Int) -> CameraIntrinsics {
        let sx = Float(newWidth) / Float(width)
        let sy = Float(newHeight) / Float(height)
        return CameraIntrinsics(fx: fx * sx, fy: fy * sy, cx: cx * sx, cy: cy * sy, width: newWidth, height: newHeight)
    }

    /// Camera-space point (OpenGL convention: +X right, +Y up, -Z forward)
    /// for the continuous pixel position (u, v) at depth `depth` meters.
    public func unproject(u: Float, v: Float, depth: Float) -> SIMD3<Float> {
        SIMD3((u - cx) / fx * depth, -(v - cy) / fy * depth, -depth)
    }

    /// Inverse of `unproject`; nil for points behind the camera.
    public func project(_ p: SIMD3<Float>) -> SIMD2<Float>? {
        guard p.z < 0 else { return nil }
        let depth = -p.z
        return SIMD2(p.x / depth * fx + cx, -p.y / depth * fy + cy)
    }
}

#if canImport(simd)
public extension Pose {
    init(_ m: simd_float4x4) {
        self.init(c0: m.columns.0, c1: m.columns.1, c2: m.columns.2, c3: m.columns.3)
    }
}

public extension CameraIntrinsics {
    /// From ARKit's `ARCamera.intrinsics` (column-major 3x3) and image size.
    init(_ k: simd_float3x3, width: Int, height: Int) {
        self.init(fx: k.columns.0.x, fy: k.columns.1.y, cx: k.columns.2.x, cy: k.columns.2.y, width: width, height: height)
    }
}
#endif

public extension Pose {
    /// Clockwise quarter turns that show an image of this camera upright. The
    /// sensor image is landscape however the phone was held; in portrait the
    /// camera's x axis points to the ground.
    var uprightQuarterTurns: Int {
        let right = c0.y, up = c1.y
        if abs(right) > abs(up) { return right < 0 ? 1 : 3 }
        return up < 0 ? 2 : 0
    }
}
