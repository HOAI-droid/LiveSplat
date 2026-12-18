// CPU reference of the splat projection (EWA splatting as in 3DGS,
// forward.cu: computeCov3D, computeCov2D, getRect). The Metal kernels in
// Shaders/GaussianSplat.metal implement the same math; these functions are
// their test oracle and run the CPU fallback.
//
// Camera space follows the internal convention: +X right, +Y up, the camera
// looks down -Z. Pixel coordinates are continuous: pixel (i, j) has its
// center at (i + 0.5, j + 0.5).

import Foundation

public struct RenderCamera: Sendable {
    /// Camera-to-world.
    public var pose: Pose
    public var intrinsics: CameraIntrinsics
    public var near: Float = 0.2

    public init(pose: Pose, intrinsics: CameraIntrinsics, near: Float = 0.2) {
        self.pose = pose
        self.intrinsics = intrinsics
        self.near = near
    }

    public var position: SIMD3<Float> { pose.translation }
    public var view: Pose { pose.inverse }
}

public struct ProjectedSplat: Equatable, Sendable {
    /// Center in pixels.
    public var center: SIMD2<Float>
    /// Distance along the viewing axis (positive in front of the camera).
    public var depth: Float
    /// Inverse 2D covariance (a, b, c) of [[a, b], [b, c]].
    public var conic: SIMD3<Float>
    /// 2D covariance (a, b, c) including the 0.3 px² low-pass filter.
    public var covariance: SIMD3<Float>
    /// 3-sigma radius in pixels.
    public var radius: Float
    public var opacity: Float
    public var color: SIMD3<Float>
}

public enum Projection {
    public static let tileSize = 16
    /// Added to the 2D covariance so every splat covers at least about a pixel.
    public static let lowPass: Float = 0.3

    /// Rotation matrix rows from a unit quaternion (x, y, z, w).
    public static func rotationMatrix(_ q: SIMD4<Float>) -> [[Float]] {
        let x = q.x, y = q.y, z = q.z, w = q.w
        return [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    }

    /// Σ = R S Sᵀ Rᵀ.
    public static func covariance3D(scale s: SIMD3<Float>, rotation q: SIMD4<Float>) -> [[Float]] {
        let r = rotationMatrix(q)
        let m = (0..<3).map { i in (0..<3).map { j in r[i][j] * s[j] } } // R S
        return (0..<3).map { i in (0..<3).map { j in (0..<3).reduce(Float(0)) { $0 + m[i][$1] * m[j][$1] } } }
    }

    /// Projects one Gaussian; nil when it is behind the near plane or degenerate.
    public static func project(cloud: GaussianCloud, index i: Int, camera: RenderCamera) -> ProjectedSplat? {
        let view = camera.view
        let t = view.transform(cloud.position(i))
        let depth = -t.z
        guard depth > camera.near else { return nil }
        let k = camera.intrinsics

        // Limit the Jacobian's lever arm to 1.3x the field of view (as 3DGS).
        let limX = 1.3 * Float(k.width) * 0.5 / k.fx
        let limY = 1.3 * Float(k.height) * 0.5 / k.fy
        let tx = min(max(t.x / depth, -limX), limX) * depth
        let ty = min(max(t.y / depth, -limY), limY) * depth

        // J = d(u, v) / d(camera xyz) for u = fx x/d + cx, v = -fy y/d + cy, d = -z.
        let j: [[Float]] = [
            [k.fx / depth, 0, k.fx * tx / (depth * depth)],
            [0, -k.fy / depth, -k.fy * ty / (depth * depth)],
        ]
        let w: [[Float]] = [
            [view.c0.x, view.c1.x, view.c2.x],
            [view.c0.y, view.c1.y, view.c2.y],
            [view.c0.z, view.c1.z, view.c2.z],
        ]
        let jw = (0..<2).map { r in (0..<3).map { c in (0..<3).reduce(Float(0)) { $0 + j[r][$1] * w[$1][c] } } }
        let sigma = covariance3D(scale: cloud.scale(i), rotation: cloud.rotation(i))
        let jws = (0..<2).map { r in (0..<3).map { c in (0..<3).reduce(Float(0)) { $0 + jw[r][$1] * sigma[$1][c] } } }
        func entry(_ r: Int, _ c: Int) -> Float { (0..<3).reduce(Float(0)) { $0 + jws[r][$1] * jw[c][$1] } }
        let a = entry(0, 0) + lowPass, b = entry(0, 1), c = entry(1, 1) + lowPass

        let det = a * c - b * b
        guard det > 0 else { return nil }
        let mid = 0.5 * (a + c)
        let lambda = mid + max(0.1, mid * mid - det).squareRoot()
        let radius = (3 * lambda.squareRoot()).rounded(.up)
        let center = SIMD2<Float>(k.fx * t.x / depth + k.cx, -k.fy * t.y / depth + k.cy)

        return ProjectedSplat(
            center: center,
            depth: depth,
            conic: SIMD3(c / det, -b / det, a / det),
            covariance: SIMD3(a, b, c),
            radius: radius,
            opacity: cloud.opacity(i),
            color: SphericalHarmonics.color(cloud: cloud, index: i, cameraPosition: camera.position)
        )
    }

    /// Tiles touched by a splat: [min, max) in tile units, clamped to the grid.
    public static func tileRect(center: SIMD2<Float>, radius: Float, tilesX: Int, tilesY: Int) -> (min: SIMD2<Int>, max: SIMD2<Int>) {
        let s = Float(tileSize)
        func clampTile(_ v: Float, _ limit: Int) -> Int { min(limit, max(0, Int(v))) }
        let lo = SIMD2(clampTile((center.x - radius) / s, tilesX), clampTile((center.y - radius) / s, tilesY))
        let hi = SIMD2(clampTile((center.x + radius + s - 1) / s, tilesX), clampTile((center.y + radius + s - 1) / s, tilesY))
        return (lo, hi)
    }
}

/// View-dependent color from SH coefficients, constants and basis order of
/// 3DGS (forward.cu, computeColorFromSH).
public enum SphericalHarmonics {
    static let c1: Float = 0.488_602_51
    static let c2: [Float] = [1.092_548_4, -1.092_548_4, 0.315_391_57, -1.092_548_4, 0.546_274_2]
    static let c3: [Float] = [-0.590_043_6, 2.890_611_4, -0.457_045_8, 0.373_176_33, -0.457_045_8, 1.445_305_7, -0.590_043_6]

    public static func color(cloud: GaussianCloud, index i: Int, cameraPosition: SIMD3<Float>, maxDegree: Int = 3) -> SIMD3<Float> {
        var d = cloud.position(i) - cameraPosition
        let length = (d * d).sum().squareRoot()
        if length > 0 { d /= length }
        let n = cloud.restCoefficients
        func sh(_ k: Int) -> SIMD3<Float> {
            let o = (i * n + k) * 3
            return SIMD3(cloud.shRest[o], cloud.shRest[o + 1], cloud.shRest[o + 2])
        }
        var result = SIMD3(cloud.shDC[i * 3], cloud.shDC[i * 3 + 1], cloud.shDC[i * 3 + 2]) * GaussianCloud.shC0
        let degree = min(cloud.shDegree, maxDegree)
        let x = d.x, y = d.y, z = d.z
        if degree > 0 {
            result += -c1 * y * sh(0) + c1 * z * sh(1) - c1 * x * sh(2)
        }
        if degree > 1 {
            let xx = x * x, yy = y * y, zz = z * z
            result += c2[0] * x * y * sh(3) + c2[1] * y * z * sh(4) + c2[2] * (2 * zz - xx - yy) * sh(5)
                + c2[3] * x * z * sh(6) + c2[4] * (xx - yy) * sh(7)
            if degree > 2 {
                let a = c3[0] * y * (3 * xx - yy) * sh(8) + c3[1] * x * y * z * sh(9) + c3[2] * y * (4 * zz - xx - yy) * sh(10)
                let b = c3[3] * z * (2 * zz - 3 * xx - 3 * yy) * sh(11) + c3[4] * x * (4 * zz - xx - yy) * sh(12)
                let c = c3[5] * z * (xx - yy) * sh(13) + c3[6] * x * (xx - 3 * yy) * sh(14)
                result += a + b + c
            }
        }
        return pointwiseMax(result + 0.5, SIMD3(repeating: 0))
    }
}
