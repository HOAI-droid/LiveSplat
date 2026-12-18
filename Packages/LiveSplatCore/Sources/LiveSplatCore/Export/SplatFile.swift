// Opens splat files by extension: Inria .ply (also LiveSplat start points)
// .spz and .glb with KHR_gaussian_splatting. Everything comes back in the internal convention.

import Foundation

public enum SplatFile {
    public enum LoadError: Error, LocalizedError {
        case unknownExtension(String)
        public var errorDescription: String? {
            switch self {
            case .unknownExtension(let e): return "Unknown file type .\(e); expected .ply, .spz or .glb"
            }
        }
    }

    public static let extensions = ["ply", "spz", "glb"]

    public static func load(contentsOf url: URL) throws -> GaussianCloud {
        let ext = url.pathExtension.lowercased()
        guard extensions.contains(ext) else { throw LoadError.unknownExtension(ext) }
        let data = try Data(contentsOf: url, options: .mappedIfSafe)
        switch ext {
        case "ply": return try GaussianPLY.read(data)
        case "spz": return try SPZ.read(data)
        default: return try GLTFSplat.readGLB(data)
        }
    }
}

/// Orbit camera around a target for the viewer: yaw about +Y, pitch above
/// the horizon, distance in meters.
public struct OrbitCamera: Equatable, Sendable, Codable {
    public var target: SIMD3<Float>
    public var distance: Float
    public var yaw: Float
    public var pitch: Float
    /// Vertical field of view in radians.
    public var fieldOfView: Float = 60 * .pi / 180

    public init(target: SIMD3<Float>, distance: Float, yaw: Float = 0, pitch: Float = 0.3) {
        self.target = target
        self.distance = distance
        self.yaw = yaw
        self.pitch = pitch
    }

    /// Frames the bounding box: the whole cloud fits vertically.
    public static func framing(_ cloud: GaussianCloud) -> OrbitCamera {
        guard let b = cloud.bounds else { return OrbitCamera(target: .zero, distance: 2) }
        let center = (b.min + b.max) / 2
        let size = b.max - b.min
        let radius = max(0.05, (size * size).sum().squareRoot() / 2)
        let camera = OrbitCamera(target: center, distance: 1)
        return OrbitCamera(target: center, distance: radius / sin(camera.fieldOfView / 2))
    }

    public var eye: SIMD3<Float> {
        let horizontal = cos(pitch) * distance
        return target + SIMD3(sin(yaw) * horizontal, sin(pitch) * distance, cos(yaw) * horizontal)
    }

    public var pose: Pose { .lookAt(eye: eye, target: target) }

    public mutating func orbit(deltaYaw: Float, deltaPitch: Float) {
        yaw += deltaYaw
        pitch = min(max(pitch + deltaPitch, -1.5), 1.5)
    }

    public mutating func zoom(factor: Float) {
        distance = min(max(distance / factor, 0.05), 500)
    }

    public func renderCamera(width: Int, height: Int) -> RenderCamera {
        let fy = Float(height) / 2 / tan(fieldOfView / 2)
        let intrinsics = CameraIntrinsics(fx: fy, fy: fy, cx: Float(width) / 2, cy: Float(height) / 2, width: width, height: height)
        return RenderCamera(pose: pose, intrinsics: intrinsics, near: max(0.01, distance * 0.01))
    }
}
