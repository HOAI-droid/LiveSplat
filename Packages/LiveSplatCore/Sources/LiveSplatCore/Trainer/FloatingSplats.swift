// Splats that hang in space LiDAR measured as empty (E69).
//
// Training alone leaves some: they explain a detail of one or two photos and
// veil the view from everywhere else. They are taken out during the training,
// not after it, so the splats behind them can take over their color.
//
// Platform independent, tested under Linux.

import Foundation

public struct FloatingSplats: Sendable {
    /// A splat floats if at least `minViews` keyframes, and more than `share`
    /// of those with a measurement there, see a surface behind it.
    public var minViews = 3
    public var share: Float = 0.3
    /// Distance in front of the surface that still belongs to it: constant (m) and per meter.
    public var tolerance: Float = 0.05
    public var toleranceRelative: Float = 0.03

    public init() {}

    /// Measured depth of one keyframe as the nearest value in 3 x 3 pixels:
    /// next to an edge the front side counts.
    public struct Surface: Sendable {
        var view: Pose
        var intrinsics: CameraIntrinsics
        var nearest: [Float]

        /// - Parameter depth: meters, 0 = no measurement.
        public init(camera: RenderCamera, depth: DepthMap) {
            let w = depth.width, h = depth.height
            view = camera.view
            intrinsics = camera.intrinsics.scaled(toWidth: w, height: h)
            nearest = depth.meters
            for y in 0..<h {
                for x in 0..<w where depth.meters[y * w + x] > 0 {
                    for v in max(0, y - 1)...min(h - 1, y + 1) {
                        for u in max(0, x - 1)...min(w - 1, x + 1) where depth.meters[v * w + u] > 0 {
                            nearest[y * w + x] = min(nearest[y * w + x], depth.meters[v * w + u])
                        }
                    }
                }
            }
        }
    }

    /// `positions`: x, y, z per splat.
    public func find(positions: [Float], surfaces: [Surface]) -> [Bool] {
        let parts = chunks(positions.count / 3)
        return parallelMap(parts.count) { part -> [Bool] in
            var seen = [Int32](repeating: 0, count: parts[part].count), front = seen
            for s in surfaces {
                let k = s.intrinsics
                for (j, i) in parts[part].enumerated() {
                    let q = s.view.transform(SIMD3(positions[i * 3], positions[i * 3 + 1], positions[i * 3 + 2])), d = -q.z
                    guard d > 0.05 else { continue }
                    let u = k.fx * q.x / d + k.cx, v = -k.fy * q.y / d + k.cy
                    guard u >= 0, v >= 0, u < Float(k.width), v < Float(k.height) else { continue }
                    let z = s.nearest[Int(v) * k.width + Int(u)]
                    guard z > 0 else { continue }
                    seen[j] += 1
                    if d < z - tolerance - toleranceRelative * z { front[j] += 1 }
                }
            }
            return seen.indices.map { Int(front[$0]) >= minViews && Float(front[$0]) > share * Float(seen[$0]) }
        }.flatMap { $0 }
    }
}
