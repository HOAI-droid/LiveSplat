// Camera of the splat viewer: orbits a point, or stands inside a room and
// looks around. Platform independent.

import Foundation

/// Orbit camera around a target for the viewer: yaw about +Y, pitch above
/// the horizon, distance in meters.
public struct OrbitCamera: Hashable, Sendable, Codable {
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

    // MARK: Walking (E73)

    /// Walks on the level: the eye keeps its height wherever it looks.
    public mutating func walk(right: Float, ahead: Float) {
        target += SIMD3(cos(yaw), 0, -sin(yaw)) * right + SIMD3(-sin(yaw), 0, -cos(yaw)) * ahead
    }

    /// Meters per second for a joystick (-1...1 per axis, y forward): fine
    /// control near the center, a brisk walk at the rim.
    public static func walkingSpeed(_ stick: SIMD2<Float>, fastest: Float = 1.6) -> SIMD2<Float> {
        let size = (stick * stick).sum().squareRoot()
        guard size > 0.08 else { return .zero } // a resting thumb does not creep
        return stick / size * fastest * min(1, size * size.squareRoot())
    }

    /// Where the eye ends up after a tap on `point`: above the floor at the
    /// same height; short of furniture and walls, which reach up to the eye's level.
    public func standpoint(for point: SIMD3<Float>, clearance: Float = 0.8) -> SIMD3<Float> {
        let eye = self.eye
        var way = point - eye
        way.y = 0
        let far = length(way), isFloor = point.y < eye.y - 1
        guard far > 0.01 else { return eye }
        return eye + way / far * max(0, isFloor ? far : far - clearance)
    }

    /// Moves smoothly towards a standpoint; true on arrival.
    public mutating func glide(to place: SIMD3<Float>, seconds: Float) -> Bool {
        let way = place - eye, far = length(way)
        guard far > 0.01 else { return true }
        let step = min(far, far * min(1, 5 * seconds) + 0.05 * seconds, 5 * seconds)
        target += way / far * step
        return far - step <= 0.01
    }

    /// Where the viewer starts: inside for scans of rooms and facades (nil
    /// otherwise), and outside.
    public static func starts(in cloud: GaussianCloud, mode: ScanMode?, cameras: [Pose]) -> (inside: OrbitCamera?, outside: OrbitCamera) {
        (mode == nil || mode == .component ? nil : start(in: cloud, cameras: cameras), framing(cloud))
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
