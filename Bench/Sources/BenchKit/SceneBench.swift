// Judges a finished scan (E64, E65) on keyframes the training never saw, or on
// training views: PSNR and SSIM after a fit of each photo's exposure, because
// the camera changes it between keyframes and the splats cannot know it.

import Foundation
import LiveSplatCore

public enum SceneBench {
    public struct Score: Sendable {
        public var psnr = 0.0
        public var ssim = 0.0
        public var worst = 99.0
        public var views = 0
    }

    /// Rendered image times the best gain per channel.
    public static func exposed(_ rendered: [Float], to photo: [Float]) -> [Float] {
        var xy = SIMD3<Double>.zero, xx = SIMD3<Double>(repeating: 1e-9)
        for i in rendered.indices {
            let x = Double(rendered[i]), y = Double(photo[i])
            xy[i % 3] += x * y
            xx[i % 3] += x * x
        }
        var out = rendered
        for i in out.indices { out[i] = min(max(out[i] * Float(xy[i % 3] / xx[i % 3]), 0), 1) }
        return out
    }

    public static func score(_ cloud: GaussianCloud, frames: [ScanFrameInfo], reconstructor: ScanReconstructor, width: Int) throws -> Score {
        var s = Score()
        for f in frames {
            let photo = try reconstructor.image(f, width: width)
            let camera = RenderCamera(pose: f.cameraToWorld, intrinsics: f.intrinsics.scaled(toWidth: photo.width, height: photo.height), near: 0.05)
            let pixels = exposed(CPURasterizer.render(cloud, camera: camera).pixels, to: photo.rgb)
            let a = RGBImage(width: photo.width, height: photo.height, pixels: pixels), b = RGBImage(width: photo.width, height: photo.height, pixels: photo.rgb)
            let psnr = Metrics.psnr(a, b)
            s.psnr += psnr
            s.ssim += Metrics.ssim(a, b)
            s.worst = min(s.worst, psnr)
            s.views += 1
        }
        let n = Double(max(1, s.views))
        s.psnr /= n
        s.ssim /= n
        return s
    }

    /// Photos above, renders below, side by side for several keyframes.
    public static func sheet(_ clouds: [GaussianCloud], frames: [ScanFrameInfo], reconstructor: ScanReconstructor, width: Int) throws -> Data {
        let first = try reconstructor.image(frames[0], width: width), w = first.width, h = first.height, rows = clouds.count + 1
        var pixels = [UInt8](repeating: 0, count: w * frames.count * h * rows * 3)
        for (n, f) in frames.enumerated() {
            let photo = try reconstructor.image(f, width: width)
            let camera = RenderCamera(pose: f.cameraToWorld, intrinsics: f.intrinsics.scaled(toWidth: w, height: h), near: 0.05)
            for (r, panel) in ([photo.rgb] + clouds.map { exposed(CPURasterizer.render($0, camera: camera).pixels, to: photo.rgb) }).enumerated() {
                for y in 0..<h {
                    for i in 0..<(w * 3) { pixels[((r * h + y) * w * frames.count + n * w) * 3 + i] = UInt8(min(max(panel[y * w * 3 + i], 0), 1) * 255) }
                }
            }
        }
        return try PNGEncoder.rgb8(width: w * frames.count, height: h * rows, pixels: pixels)
    }
}
