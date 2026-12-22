// Bakes the training resolution into the finished splats (E64).
//
// The rasterizer widens every splat by 0.3 px² in the image, as 3DGS does. A
// splat thinner than a pixel therefore looks fine at the training resolution,
// but turns into a needle when the viewer comes closer or draws at a higher
// resolution. Adding the same width in 3D, taken from the keyframe that saw
// the splat best, keeps the trained look at any distance (the idea of the 3D
// smoothing filter in Mip-Splatting, without its opacity change, because the
// training had none either).

import Foundation

public enum DetailLimit {
    /// Variance in pixels² that the rasterizer adds.
    public static let pixelVariance: Float = 0.3

    public static func bake(_ cloud: inout GaussianCloud, cameras: [RenderCamera], share: Float = 1) {
        guard cloud.count > 0, !cameras.isEmpty else { return }
        let parts = chunks(cloud.count), source = cloud, views = cameras.map { ($0.view, $0) }
        let variance = pixelVariance * share
        let scales = parallelMap(parts.count) { part -> [Float] in
            var out: [Float] = []
            out.reserveCapacity(parts[part].count * 3)
            for i in parts[part] {
                let p = source.position(i)
                var finest: Float = 0 // pixels per meter
                for (view, c) in views {
                    let q = view.transform(p), d = -q.z, k = c.intrinsics
                    guard d > c.near else { continue }
                    let u = k.fx * q.x / d + k.cx, v = -k.fy * q.y / d + k.cy
                    if u >= 0, v >= 0, u < Float(k.width), v < Float(k.height) { finest = max(finest, k.fx / d) }
                }
                for a in 0..<3 {
                    let s = source.logScales[i * 3 + a]
                    out.append(finest > 0 ? 0.5 * log(exp(2 * s) + variance / (finest * finest)) : s)
                }
            }
            return out
        }
        cloud.logScales = scales.flatMap { $0 }
    }
}
