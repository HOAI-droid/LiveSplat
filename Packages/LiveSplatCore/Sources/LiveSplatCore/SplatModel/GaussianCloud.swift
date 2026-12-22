// The scene model: a set of 3D Gaussians in the parameterization of 3DGS
// (Kerbl et al. 2023), stored as flat fp32 arrays so they can be copied to
// the GPU unchanged. Internal convention: meters, Y up, right-handed (RUB).
//
// Per Gaussian:
//   position      (x, y, z)
//   logScale      (sx, sy, sz), natural log of the standard deviations
//   rotation      unit quaternion stored as (x, y, z, w)
//   logitOpacity  inverse sigmoid of the opacity
//   shDC          SH band-0 coefficients (r, g, b)
//   shRest        higher SH bands, coefficient-major with color inner:
//                 [coeff 0 r, g, b, coeff 1 r, g, b, ...]

import Foundation

public struct GaussianCloud: Equatable, Sendable {
    public var count: Int
    /// 0...3 for rendering; files may carry up to 4 (spz), kept as read.
    public var shDegree: Int
    public var positions: [Float]
    public var logScales: [Float]
    public var rotations: [Float]
    public var logitOpacities: [Float]
    public var shDC: [Float]
    public var shRest: [Float]
    /// Trained with mip-splatting style antialiasing (spz flag).
    public var antialiased = false

    /// SH band-0 constant, 1 / (2 sqrt(pi)).
    public static let shC0: Float = 0.282_094_79

    public static func restCoefficients(forDegree degree: Int) -> Int {
        (degree + 1) * (degree + 1) - 1
    }

    public var restCoefficients: Int { Self.restCoefficients(forDegree: shDegree) }

    public init(count: Int, shDegree: Int) {
        precondition(count >= 0 && (0...4).contains(shDegree))
        self.count = count
        self.shDegree = shDegree
        positions = .init(repeating: 0, count: count * 3)
        logScales = .init(repeating: 0, count: count * 3)
        rotations = .init(repeating: 0, count: count * 4)
        for i in 0..<count { rotations[i * 4 + 3] = 1 }
        logitOpacities = .init(repeating: 0, count: count)
        shDC = .init(repeating: 0, count: count * 3)
        shRest = .init(repeating: 0, count: count * Self.restCoefficients(forDegree: shDegree) * 3)
    }

    public func position(_ i: Int) -> SIMD3<Float> {
        SIMD3(positions[i * 3], positions[i * 3 + 1], positions[i * 3 + 2])
    }

    public func scale(_ i: Int) -> SIMD3<Float> {
        SIMD3(exp(logScales[i * 3]), exp(logScales[i * 3 + 1]), exp(logScales[i * 3 + 2]))
    }

    /// Quaternion (x, y, z, w).
    public func rotation(_ i: Int) -> SIMD4<Float> {
        SIMD4(rotations[i * 4], rotations[i * 4 + 1], rotations[i * 4 + 2], rotations[i * 4 + 3])
    }

    public func opacity(_ i: Int) -> Float { 1 / (1 + exp(-logitOpacities[i])) }

    /// View-independent color (band 0 only), not clamped.
    public func baseColor(_ i: Int) -> SIMD3<Float> {
        SIMD3(shDC[i * 3], shDC[i * 3 + 1], shDC[i * 3 + 2]) * Self.shC0 + 0.5
    }

    public static func logit(_ p: Float) -> Float { log(p / (1 - p)) }

    /// Axis-aligned bounds of the centers, nil when empty.
    public var bounds: (min: SIMD3<Float>, max: SIMD3<Float>)? {
        guard count > 0 else { return nil }
        var lo = position(0), hi = lo
        for i in 1..<count {
            let p = position(i)
            lo = pointwiseMin(lo, p)
            hi = pointwiseMax(hi, p)
        }
        return (lo, hi)
    }

    /// Unit quaternions (the identity where one has collapsed).
    public mutating func normalizeRotations() {
        for i in 0..<count {
            let q = rotation(i), n = (q * q).sum().squareRoot(), u = n > 1e-12 ? q / n : SIMD4(0, 0, 0, 1)
            for k in 0..<4 { rotations[i * 4 + k] = u[k] }
        }
    }

    /// Checks that all arrays fit `count` and `shDegree`.
    public var isConsistent: Bool {
        positions.count == count * 3 && logScales.count == count * 3 && rotations.count == count * 4
            && logitOpacities.count == count && shDC.count == count * 3
            && shRest.count == count * restCoefficients * 3
    }

    /// Keeps SH bands up to `degree` (e.g. 3 for rendering a degree-4 file).
    public func truncatingSH(to degree: Int) -> GaussianCloud {
        guard degree < shDegree else { return self }
        var copy = self
        let old = restCoefficients, new = Self.restCoefficients(forDegree: degree)
        var rest = [Float](repeating: 0, count: count * new * 3)
        for i in 0..<count {
            for k in 0..<(new * 3) { rest[i * new * 3 + k] = shRest[i * old * 3 + k] }
        }
        copy.shRest = rest
        copy.shDegree = degree
        return copy
    }
}

/// Axis conventions of external files (named like spz: Right/Left, Up/Down, Back/Front).
public enum AxisConvention: String, Codable, Sendable {
    /// LiveSplat, ARKit, OpenGL, spz default.
    case rub
    /// COLMAP and the original 3DGS .ply files (Y down, Z forward).
    case rdf
}

public extension GaussianCloud {
    /// Mirrors the Y and Z axes (a 180° rotation about X), converting between
    /// RUB and RDF. Positions, rotations and SH coefficients are changed
    /// consistently, so the rendered images are identical up to the camera.
    mutating func flipYZ() {
        for i in 0..<count {
            positions[i * 3 + 1] = -positions[i * 3 + 1]
            positions[i * 3 + 2] = -positions[i * 3 + 2]
            // R' = M R M with M = diag(1, -1, -1): quaternion (x, -y, -z, w).
            rotations[i * 4 + 1] = -rotations[i * 4 + 1]
            rotations[i * 4 + 2] = -rotations[i * 4 + 2]
        }
        let n = restCoefficients
        guard n > 0 else { return }
        let signs = Self.shSignsForYZFlip.prefix(n)
        for i in 0..<count {
            for (k, sign) in signs.enumerated() where sign < 0 {
                for c in 0..<3 { shRest[(i * n + k) * 3 + c] = -shRest[(i * n + k) * 3 + c] }
            }
        }
    }

    /// Sign of each SH rest coefficient under (x, y, z) -> (x, -y, -z), in the
    /// basis order of 3DGS/gsplat. Same table as the spz reference
    /// implementation (CoordinateConverter::flipSh with x = 1, y = z = -1).
    static let shSignsForYZFlip: [Float] = {
        let x: Float = 1, y: Float = -1, z: Float = -1
        return [y, z, x, x * y, y * z, 1, x * z, 1, y, x * y * z, y, z, x, z, x,
                x * y, y * z, x * y, y * z, 1, x * z, 1, x * z, y]
    }()

    /// Converts from the given file convention into LiveSplat's (RUB) or back.
    mutating func convert(from convention: AxisConvention) {
        if convention == .rdf { flipYZ() }
    }
}

public extension GaussianCloud {
    /// Turns a colored point cloud (e.g. a scan's start points) into small,
    /// nearly opaque isotropic Gaussians so the viewer can show it.
    static func fromPoints(_ points: [ColoredPoint], radius: Float = 0.006) -> GaussianCloud {
        var cloud = GaussianCloud(count: points.count, shDegree: 0)
        let logRadius = log(radius)
        let logitOpacity = logit(0.95)
        for (i, p) in points.enumerated() {
            cloud.positions[i * 3] = p.position.x
            cloud.positions[i * 3 + 1] = p.position.y
            cloud.positions[i * 3 + 2] = p.position.z
            for a in 0..<3 { cloud.logScales[i * 3 + a] = logRadius }
            cloud.logitOpacities[i] = logitOpacity
            let rgb = SIMD3<Float>(Float(p.color.x), Float(p.color.y), Float(p.color.z)) / 255
            let dc = (rgb - 0.5) / shC0
            cloud.shDC[i * 3] = dc.x
            cloud.shDC[i * 3 + 1] = dc.y
            cloud.shDC[i * 3 + 2] = dc.z
        }
        return cloud
    }
}
