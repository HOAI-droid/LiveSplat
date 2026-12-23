// Where a finished model stands in the real room (E83): on a tapped surface,
// in life size, turned about the vertical axis only.
//
// Platform independent; ARKit only delivers the surface and the camera.

import Foundation

public struct ModelPlacement: Equatable, Sendable {
    /// Point of the model that lies on the surface (model coordinates).
    public var pivot: SIMD3<Float>
    /// Horizontal direction of the model that first points towards the viewer.
    public var front: SIMD3<Float>
    /// Where the pivot stands in the room; nil until a surface was tapped.
    public private(set) var anchor: SIMD3<Float>?
    public private(set) var yaw: Float = 0

    public init(pivot: SIMD3<Float>, front: SIMD3<Float> = [0, 0, 1]) {
        self.pivot = pivot
        self.front = front
    }

    /// An object stands on the middle of its underside and shows the side seen from `viewer`.
    public static func object(_ cloud: GaussianCloud, viewer: SIMD3<Float>) -> ModelPlacement? {
        let solid = (0..<cloud.count).filter { cloud.opacity($0) > 0.3 }
        guard solid.count >= 10 else { return nil }
        func at(_ axis: Int, _ share: Float) -> Float {
            let values = solid.map { cloud.positions[$0 * 3 + axis] }.sorted()
            return values[Int(share * Float(values.count - 1))]
        }
        // A few stray splats below must not lift the object off the surface.
        let pivot = SIMD3((at(0, 0.01) + at(0, 0.99)) / 2, at(1, 0.005), (at(2, 0.01) + at(2, 0.99)) / 2)
        return ModelPlacement(pivot: pivot, front: viewer - pivot)
    }

    /// A room stands so that the viewer finds themselves where a photo was taken.
    public static func room(_ cloud: GaussianCloud, start: Pose) -> ModelPlacement {
        let floor = SceneAlignment.estimate(cloud).floorHeight ?? ClipBox.around(cloud).min.y
        let eye = start.translation
        return ModelPlacement(pivot: SIMD3(eye.x, floor, eye.z), front: start.rotate([0, 0, 1]))
    }

    /// Puts the model on a surface point; the first time it turns its front to the viewer.
    public mutating func put(at point: SIMD3<Float>, viewer: SIMD3<Float>) {
        if anchor == nil {
            let to = viewer - point
            yaw = Self.heading(to) - Self.heading(front)
        }
        anchor = point
    }

    /// Slides the model on its surface so that it follows a finger from one ray to the next.
    public mutating func drag(from old: (origin: SIMD3<Float>, direction: SIMD3<Float>), to new: (origin: SIMD3<Float>, direction: SIMD3<Float>)) {
        guard let anchor, let a = Self.meet(old, height: anchor.y), let b = Self.meet(new, height: anchor.y) else { return }
        let step = SIMD3(b.x - a.x, 0, b.z - a.z)
        // Near the horizon a finger's width is many meters.
        guard (step * step).sum() < 1 else { return }
        self.anchor = anchor + step
    }

    public mutating func turn(by angle: Float) {
        yaw = (yaw + angle).remainder(dividingBy: 2 * .pi)
    }

    /// Model to room; nil until placed.
    public var pose: Pose? {
        guard let anchor else { return nil }
        var pose = Pose.exp(rotation: [0, yaw, 0], translation: .zero)
        pose.translation = anchor - pose.rotate(pivot)
        return pose
    }

    /// The room's camera as seen from the model, for drawing it.
    public func camera(_ camera: RenderCamera) -> RenderCamera? {
        guard let pose else { return nil }
        return RenderCamera(pose: pose.inverse * camera.pose, intrinsics: camera.intrinsics, near: camera.near)
    }

    private static func heading(_ d: SIMD3<Float>) -> Float { atan2(d.x, d.z) }

    /// Where a ray meets the horizontal plane at `height`.
    private static func meet(_ ray: (origin: SIMD3<Float>, direction: SIMD3<Float>), height: Float) -> SIMD3<Float>? {
        guard abs(ray.direction.y) > 0.02 else { return nil }
        let t = (height - ray.origin.y) / ray.direction.y
        return t > 0 ? ray.origin + ray.direction * t : nil
    }
}
