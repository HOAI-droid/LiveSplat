// Small software rasterizer: which triangle a camera sees where (E75).

import Foundation

struct MeshRaster: Sendable {
    let width: Int, height: Int
    /// 1 / depth per pixel, 0 = nothing.
    private(set) var inverse: [Float]
    /// Triangle per pixel, -1 = nothing.
    private(set) var triangle: [Int32]

    /// Draws all triangles, both sides.
    init(_ mesh: TriangleMesh, camera: RenderCamera) {
        let k = camera.intrinsics, w = k.width, h = k.height, view = camera.view, near = camera.near
        width = w
        height = h
        let parts = chunks(mesh.positions.count, parts: 32)
        let points = parallelMap(parts.count) { part -> [SIMD3<Float>] in
            parts[part].map { i in
                let q = view.transform(mesh.positions[i]), d = -q.z
                return d > near ? SIMD3(k.fx * q.x / d + k.cx, k.cy - k.fy * q.y / d, 1 / d) : SIMD3(0, 0, -1)
            }
        }.flatMap { $0 }
        let bands = chunks(h)
        let drawn = parallelMap(bands.count) { band -> ([Float], [Int32]) in
            let rows = bands[band]
            var inverse = [Float](repeating: 0, count: rows.count * w), triangle = [Int32](repeating: -1, count: rows.count * w)
            for (t, f) in mesh.triangles.enumerated() {
                let a = points[Int(f.x)], b = points[Int(f.y)], c = points[Int(f.z)]
                // Triangles reaching behind the camera are left out.
                guard a.z > 0, b.z > 0, c.z > 0 else { continue }
                let lo = pointwiseMin(a, pointwiseMin(b, c)), hi = pointwiseMax(a, pointwiseMax(b, c))
                guard hi.x > 0, lo.x < Float(w), hi.y > Float(rows.lowerBound), lo.y < Float(rows.upperBound) else { continue }
                let area = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)
                guard abs(area) > 1e-9 else { continue }
                let x0 = max(0, Int(lo.x)), x1 = min(w - 1, Int(hi.x)), y0 = max(rows.lowerBound, Int(max(lo.y, 0))), y1 = min(rows.upperBound - 1, Int(hi.y))
                guard x0 <= x1, y0 <= y1 else { continue }
                for y in y0...y1 {
                    let py = Float(y) + 0.5
                    for x in x0...x1 {
                        let px = Float(x) + 0.5
                        let u = ((b.x - px) * (c.y - py) - (b.y - py) * (c.x - px)) / area
                        let v = ((c.x - px) * (a.y - py) - (c.y - py) * (a.x - px)) / area
                        guard u >= 0, v >= 0, u + v <= 1 else { continue }
                        let z = u * a.z + v * b.z + (1 - u - v) * c.z, i = (y - rows.lowerBound) * w + x
                        if z > inverse[i] {
                            inverse[i] = z
                            triangle[i] = Int32(t)
                        }
                    }
                }
            }
            return (inverse, triangle)
        }
        inverse = drawn.flatMap(\.0)
        triangle = drawn.flatMap(\.1)
    }
}

public extension TriangleMesh {
    /// Depth along the viewing axis, 0 where there is nothing.
    func depth(from camera: RenderCamera) -> DepthMap {
        let r = MeshRaster(self, camera: camera)
        return DepthMap(width: r.width, height: r.height, meters: r.inverse.map { $0 > 0 ? 1 / $0 : 0 })
    }

    /// Plain gray picture that shows the shape, lit from the camera; back sides are red.
    func shaded(from camera: RenderCamera) -> ColorImage {
        let r = MeshRaster(self, camera: camera), k = camera.intrinsics
        var image = ColorImage(width: r.width, height: r.height, fill: SIMD3(0.1, 0.1, 0.14))
        for y in 0..<r.height {
            for x in 0..<r.width where r.triangle[y * r.width + x] >= 0 {
                let n = normalize(normal(Int(r.triangle[y * r.width + x])))
                let light = -dot(n, normalize(camera.pose.rotate(k.unproject(u: Float(x) + 0.5, v: Float(y) + 0.5, depth: 1))))
                let side = 0.5 + 0.5 * dot(n, normalize(SIMD3(0.4, 0.8, 0.45)))
                image[x, y] = light >= 0 ? SIMD3(repeating: 0.15 + 0.45 * light + 0.35 * side) : SIMD3(0.6 * -light + 0.1, 0.05, 0.05)
            }
        }
        return image
    }
}
