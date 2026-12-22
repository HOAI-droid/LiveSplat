// Camera of the splat viewer: orbits a point, or stands inside a room and
// looks around. Platform independent.

import Foundation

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

    // MARK: Inside a room

    /// Camera at `pose` (any roll), turning around a point `distance` ahead.
    public init(pose: Pose, distance: Float = 1.5) {
        let forward = normalize(pose.rotate(SIMD3(0, 0, -1)))
        self.init(target: pose.translation + forward * distance, distance: distance,
                  yaw: atan2(-forward.x, -forward.z), pitch: min(max(asin(min(max(-forward.y, -1), 1)), -1.5), 1.5))
    }

    /// Unit view direction.
    public var forward: SIMD3<Float> { (target - eye) / distance }

    /// Turns the head: the eye stays where it is.
    public mutating func look(deltaYaw: Float, deltaPitch: Float) {
        let position = eye
        orbit(deltaYaw: deltaYaw, deltaPitch: deltaPitch)
        target += position - eye
    }

    /// Moves eye and target in meters: right, up (image axes) and forward.
    public mutating func move(right: Float = 0, up: Float = 0, forward ahead: Float = 0) {
        let f = forward, r = SIMD3(cos(yaw), 0, -sin(yaw))
        target += r * right + cross(r, f) * up + f * ahead
    }

    /// Meters at the target per point of a view `height` points high.
    public func metersPerPoint(height: Float) -> Float { 2 * distance * tan(fieldOfView / 2) / max(1, height) }

    /// The recorded camera that shows most of the scene between arm's length
    /// and across the room: where the viewer starts a room scan.
    public static func start(in cloud: GaussianCloud, cameras: [Pose], candidates: Int = 40) -> OrbitCamera? {
        guard cloud.count > 0, !cameras.isEmpty else { return nil }
        let every = max(1, cloud.count / 20_000), step = max(1, cameras.count / max(1, candidates))
        let points = stride(from: 0, to: cloud.count, by: every).map(cloud.position)
        var best: (Pose, Int)?
        for i in stride(from: 0, to: cameras.count, by: step) {
            let inverse = cameras[i].inverse
            // About the portrait field of view of the phone, whatever way it was held.
            let seen = points.reduce(0) { n, p in
                let q = inverse.transform(p), d = -q.z
                return d > 0.6 && d < 8 && abs(q.x) < 0.5 * d && abs(q.y) < 0.5 * d ? n + 1 : n
            }
            if seen > best?.1 ?? 0 { best = (cameras[i], seen) }
        }
        guard var camera = best.map({ OrbitCamera(pose: $0.0) }) else { return nil }
        camera.fieldOfView = 75 * .pi / 180 // a portrait screen shows little of the room at 60°
        return camera
    }
}
