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
        let projected = project(cloud, camera: camera)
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
