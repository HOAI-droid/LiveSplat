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
        /// Fine detail of the photo that the render reproduces, 0...1.
        public var detail = 0.0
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

    /// How much of the photo's fine detail is in the render: both without
    /// everything coarser than a 3 x 3 mean, regression of the render on the
    /// photo. 1 = as sharp, lower = softer; noise and misplaced detail do not
    /// count, unlike in a plain comparison of edge strength.
    public static func detail(_ render: [Float], _ photo: [Float], width w: Int, height h: Int) -> Double {
        func fine(_ p: [Float]) -> [Float] {
            var luma = [Float](repeating: 0, count: w * h)
            for i in luma.indices {
                let r: Float = p[i * 3], g: Float = p[i * 3 + 1], b: Float = p[i * 3 + 2]
                luma[i] = 0.299 * r + 0.587 * g + 0.114 * b
            }
            var out = [Float](repeating: 0, count: w * h)
            for y in 1..<(h - 1) {
                for x in 1..<(w - 1) {
                    var sum: Float = 0
                    for v in (y - 1)...(y + 1) { for u in (x - 1)...(x + 1) { sum += luma[v * w + u] } }
                    out[y * w + x] = luma[y * w + x] - sum / 9
                }
            }
            return out
        }
        let a = fine(render), b = fine(photo)
        var ab = 0.0, bb = 1e-12
        for i in a.indices { ab += Double(a[i] * b[i]); bb += Double(b[i] * b[i]) }
        return ab / bb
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
            s.detail += detail(pixels, photo.rgb, width: photo.width, height: photo.height)
            s.worst = min(s.worst, psnr)
            s.views += 1
        }
        let n = Double(max(1, s.views))
        s.psnr /= n
        s.ssim /= n
        s.detail /= n
        return s
    }

    /// Share of the measured image area veiled by splats floating in front of
    /// the LiDAR surface (more than 5 cm + 5 %): mean opacity of those alone.
    public static func veil(_ cloud: GaussianCloud, frames: [ScanFrameInfo], reconstructor: ScanReconstructor, width: Int) throws -> Double {
        var sum = 0.0, n = 0.0
        for f in frames where f.depthPath != nil {
            let (lidar, confidence) = try reconstructor.depth(f, maxDepth: 5)
            let camera = RenderCamera(pose: f.cameraToWorld, intrinsics: f.intrinsics.scaled(toWidth: width, height: width * f.intrinsics.height / f.intrinsics.width), near: 0.05)
            let k = camera.intrinsics, view = camera.view
            func surface(_ u: Float, _ v: Float) -> Float? {
                let x = Int(u / Float(k.width) * Float(lidar.width)), y = Int(v / Float(k.height) * Float(lidar.height))
                guard u >= 0, v >= 0, x < lidar.width, y < lidar.height, (confidence?.values[y * lidar.width + x] ?? 2) >= 2 else { return nil }
                let z = lidar.meters[y * lidar.width + x]
                return z > 0 ? z : nil
            }
            let front = (0..<cloud.count).filter { i in
                let q = view.transform(cloud.position(i)), d = -q.z
                guard d > camera.near, let z = surface(k.fx * q.x / d + k.cx, -k.fy * q.y / d + k.cy) else { return false }
                return d < 0.95 * z - 0.05
            }
            var white = cloud.subset(front)
            for i in white.shDC.indices { white.shDC[i] = 0.5 / 0.282_094_8 }
            for i in white.shRest.indices { white.shRest[i] = 0 }
            let image = CPURasterizer.render(white, camera: camera).pixels
            for y in 0..<k.height { for x in 0..<k.width where surface(Float(x) + 0.5, Float(y) + 0.5) != nil {
                sum += Double(min(max(image[(y * k.width + x) * 3], 0), 1))
                n += 1
            } }
        }
        return n > 0 ? sum / n : 0
    }

    /// The half of the frames with the least motion blur: a blurred photo is no
    /// fair reference. All of them if the scan does not know its blur.
    public static func calm(_ frames: [ScanFrameInfo]) -> [ScanFrameInfo] {
        guard frames.count > 1, frames.allSatisfy({ $0.blurPixels != nil }) else { return frames }
        return Array(frames.sorted { $0.blurPixels! < $1.blurPixels! }.prefix((frames.count + 1) / 2))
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
