// Reference rasterizer on the CPU (3DGS forward pass, front to back per tile).
// Slow, but exact: it is the oracle for the Metal renderer and the fallback
// for tests and the benchmark.

import Foundation

public enum CPURasterizer {
    public struct Image: Sendable {
        public var width: Int
        public var height: Int
        /// RGB, row-major, linear in the SH output (as trained).
        public var pixels: [Float]
    }

    public static func project(_ cloud: GaussianCloud, camera: RenderCamera) -> [ProjectedSplat?] {
        (0..<cloud.count).map { Projection.project(cloud: cloud, index: $0, camera: camera) }
    }

    public static func render(_ cloud: GaussianCloud, camera: RenderCamera, background: SIMD3<Float> = .zero) -> Image {
        let w = camera.intrinsics.width, h = camera.intrinsics.height
        // Only those in the picture: a record for every splat of a room would be large.
        var projected: [ProjectedSplat?] = []
        for i in 0..<cloud.count { if let p = Projection.project(cloud: cloud, index: i, camera: camera) { projected.append(p) } }
        let bins = TileBins.build(projected, width: w, height: h)
        var pixels = [Float](repeating: 0, count: w * h * 3)
        let s = Projection.tileSize
        for ty in 0..<bins.tilesY {
            for tx in 0..<bins.tilesX {
                let range = bins.ranges[ty * bins.tilesX + tx]
                for py in (ty * s)..<min(h, (ty + 1) * s) {
                    for px in (tx * s)..<min(w, (tx + 1) * s) {
                        let pixel = SIMD2<Float>(Float(px) + 0.5, Float(py) + 0.5)
                        var transmittance: Float = 1
                        var color = SIMD3<Float>.zero
                        for k in range {
                            let p = projected[Int(bins.splats[k])]!
                            let d = pixel - p.center
                            let power = -0.5 * (p.conic.x * d.x * d.x + p.conic.z * d.y * d.y) - p.conic.y * d.x * d.y
                            guard power <= 0 else { continue }
                            let alpha = min(0.99, p.opacity * exp(power))
                            guard alpha >= 1 / 255 else { continue }
                            let next = transmittance * (1 - alpha)
                            if next < 0.0001 { break }
                            color += p.color * alpha * transmittance
                            transmittance = next
                        }
                        color += background * transmittance
                        let o = (py * w + px) * 3
                        pixels[o] = color.x
                        pixels[o + 1] = color.y
                        pixels[o + 2] = color.z
                    }
                }
            }
        }
        return Image(width: w, height: h, pixels: pixels)
    }
}

public extension CPURasterizer {
    /// Distance along the viewing axis to the surface the splats form (E75),
    /// 0 where they cover less than half. Each splat counts as a small plane.
    /// Reference for `SplatSnapshots.depth`.
    static func depth(_ cloud: GaussianCloud, camera: RenderCamera) -> DepthMap {
        let w = camera.intrinsics.width, h = camera.intrinsics.height, s = Projection.tileSize
        let parts = chunks(cloud.count, parts: 64)
        let found = parallelMap(parts.count) { part -> [(ProjectedSplat, SIMD3<Float>)?] in
            parts[part].map { i in
                Projection.project(cloud: cloud, index: i, camera: camera).map { ($0, SplatPlane.inverseDepth(cloud, i, center: $0.center, depth: $0.depth, camera: camera)) }
            }
        }.flatMap { $0 }
        let projected = found.map { $0?.0 }, bins = TileBins.build(projected, width: w, height: h)
        let rows = parallelMap(bins.tilesY) { ty -> [Float] in
            var out = [Float](repeating: 0, count: w * (min(h, (ty + 1) * s) - ty * s))
            for tx in 0..<bins.tilesX {
                let range = bins.ranges[ty * bins.tilesX + tx]
                for py in (ty * s)..<min(h, (ty + 1) * s) {
                    for px in (tx * s)..<min(w, (tx + 1) * s) {
                        let pixel = SIMD2<Float>(Float(px) + 0.5, Float(py) + 0.5)
                        var light: Float = 1, sum: Float = 0
                        for k in range {
                            let (p, plane) = found[Int(bins.splats[k])]!
                            let d = pixel - p.center
                            let power = -0.5 * (p.conic.x * d.x * d.x + p.conic.z * d.y * d.y) - p.conic.y * d.x * d.y
                            guard power <= 0 else { continue }
                            let alpha = min(0.99, p.opacity * exp(power))
                            guard alpha >= 1 / 255 else { continue }
                            sum += alpha * light * max(0, plane.x + plane.y * d.x + plane.z * d.y)
                            light *= 1 - alpha
                            if light < 0.001 { break }
                        }
                        if light < 0.5, sum > 0 { out[(py - ty * s) * w + px] = (1 - light) / sum }
                    }
                }
            }
            return out
        }
        return DepthMap(width: w, height: h, meters: rows.flatMap { $0 })
    }
}

/// A flat splat as a plane in the picture: 1 / depth is linear there.
enum SplatPlane {
    /// 1 / depth at the splat's center and its change per pixel to the right and down.
    static func inverseDepth(_ cloud: GaussianCloud, _ i: Int, center: SIMD2<Float>, depth: Float, camera: RenderCamera) -> SIMD3<Float> {
        let k = camera.intrinsics, n = camera.view.rotate(SceneAlignment.normalAndArea(cloud, i).0)
        let ray = SIMD3((center.x - k.cx) / k.fx, -(center.y - k.cy) / k.fy, -1), facing = dot(n, ray)
        // Nearly edge-on or round splats say nothing about a slope.
        let s = cloud.scale(i)
        guard abs(facing) > 0.2 * length(ray), s.min() < 0.5 * (s.sum() - s.min() - s.max()) else { return SIMD3(1 / depth, 0, 0) }
        return SIMD3(1 / depth, n.x / k.fx / facing / depth, -n.y / k.fy / facing / depth)
    }
}
