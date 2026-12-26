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
        let a = fine(render, w, h), b = fine(photo, w, h)
        var ab = 0.0, bb = 1e-12
        for i in a.indices { ab += Double(a[i] * b[i]); bb += Double(b[i] * b[i]) }
        return ab / bb
    }

    /// Luma without everything coarser than a 3 x 3 mean.
    private static func fine(_ p: [Float], _ w: Int, _ h: Int) -> [Float] {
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

    /// Do the colors of the scan dots (E78) say how good the model will be there?
    /// Dots from the photos of the training, judged on the calm ones it never saw.
    public static func coverage(_ cloud: GaussianCloud, frames: [ScanFrameInfo], holdout: Int, reconstructor: ScanReconstructor, width: Int,
                                parameters: CoverageMap.Parameters) throws -> String {
        var map = CoverageMap(parameters: parameters), seconds = 0.0, slowest = 0.0
        for (i, f) in frames.enumerated() where i % holdout != holdout / 2 && f.depthPath != nil {
            let (depth, confidence) = try reconstructor.depth(f, maxDepth: 5), began = ContinuousClock.now
            map.add(depth: depth, confidence: confidence, intrinsics: f.intrinsics, cameraToWorld: f.cameraToWorld, maxDepth: 5, blurPixels: f.blurPixels ?? 0)
            _ = map.dots
            let s = InstantBench.milliseconds(began.duration(to: .now)) / 1000
            seconds += s
            slowest = max(slowest, s)
        }
        struct Sum {
            var ab = 0.0, bb = 1e-12, error = 0.0, n = 0.0
            mutating func add(_ b: Sum) { ab += b.ab; bb += b.bb; error += b.error; n += b.n }
        }
        var sums = [Sum](repeating: Sum(), count: CoverageMap.State.allCases.count)
        // By how much closer (or calmer) the test photo is than the second best one of the training.
        let steps: [Float] = [0.5, 0.71, 1, 1.41, 2, .infinity]
        var close = [Sum](repeating: Sum(), count: steps.count)
        let held = calm(frames.enumerated().filter { $0.offset % holdout == holdout / 2 }.map(\.element))
        for f in held where f.depthPath != nil {
            let photo = try reconstructor.image(f, width: width), w = photo.width, h = photo.height, k = f.intrinsics.scaled(toWidth: w, height: h)
            let render = exposed(CPURasterizer.render(cloud, camera: RenderCamera(pose: f.cameraToWorld, intrinsics: k, near: 0.05)).pixels, to: photo.rgb)
            let a = fine(render, w, h), b = fine(photo.rgb, w, h), (depth, confidence) = try reconstructor.depth(f, maxDepth: 5)
            for dy in 0..<depth.height { for dx in 0..<depth.width where depth[dx, dy] > 0 && (confidence?.values[dy * depth.width + dx] ?? 2) >= 2 {
                let u = (Float(dx) + 0.5) * Float(w) / Float(depth.width), v = (Float(dy) + 0.5) * Float(h) / Float(depth.height)
                let place = f.cameraToWorld.transform(k.unproject(u: u, v: v, depth: depth[dx, dy]))
                guard let state = map.state(at: place), let trained = map.detail(at: place) else { continue }
                var here = Sum()
                for y in (dy * h / depth.height)..<((dy + 1) * h / depth.height) { for x in (dx * w / depth.width)..<((dx + 1) * w / depth.width) {
                    let i = y * w + x
                    here.ab += Double(a[i] * b[i])
                    here.bb += Double(b[i] * b[i])
                    here.n += 1
                    for c in 0..<3 { here.error += Double((render[i * 3 + c] - photo.rgb[i * 3 + c]) * (render[i * 3 + c] - photo.rgb[i * 3 + c])) / 3 }
                } }
                let ratio = trained / (depth[dx, dy] * CoverageMap.detail(f.intrinsics, blurPixels: f.blurPixels ?? 0, trainingWidth: width))
                sums[state.rawValue].add(here)
                close[steps.firstIndex { ratio <= $0 } ?? steps.count - 1].add(here)
            } }
        }
        let total = sums.reduce(0) { $0 + $1.n }, near = close.reduce(0) { $0 + $1.n }
        var lines = [String(format: "%d Punkte im Raster %.0f mm, %.0f %% grün; je Foto %.1f ms, höchstens %.1f ms", map.count, map.parameters.cellSize * 1000,
                            map.share * 100, seconds * 1000 / Double(frames.count), slowest * 1000),
                     "| Punkte | Anteil der Bildfläche | PSNR | feine Kanten |", "| --- | ---: | ---: | ---: |"]
        for (state, name) in [(CoverageMap.State.open, "orange"), (.coarse, "gelb"), (.good, "grün")] {
            let s = sums[state.rawValue]
            lines.append(String(format: "| %@ | %.0f %% | %.2f dB | %.0f %% |", name, 100 * s.n / max(1, total), -10 * log10(max(1e-10, s.error / max(1, s.n))), 100 * s.ab / s.bb))
        }
        lines += ["", "| feinstes Detail im Training zu dem im Testfoto | Anteil | PSNR | feine Kanten |", "| --- | ---: | ---: | ---: |"]
        for (i, s) in close.enumerated() where s.n > 0 {
            let name = i == steps.count - 1 ? "über 2 (Testfoto viel näher)" : String(format: "bis %.2f", steps[i])
            lines.append(String(format: "| %@ | %.0f %% | %.2f dB | %.0f %% |", name, 100 * s.n / max(1, near), -10 * log10(max(1e-10, s.error / s.n)), 100 * s.ab / s.bb))
        }
        return lines.joined(separator: "\n")
    }

    /// `photos`: the detail of these photos is added as in the viewer (E92).
    public static func score(_ cloud: GaussianCloud, frames: [ScanFrameInfo], reconstructor: ScanReconstructor, width: Int, box: ClipBox? = nil,
                             photos: [ScanFrameInfo] = [], photoWidth: Int? = nil) throws -> Score {
        var s = Score()
        let scene = photos.isEmpty ? nil : try PhotoDetailScene(cloud, photos: photos, reconstructor: reconstructor, width: photoWidth ?? width, views: frames)
        for f in frames {
            var photo = try reconstructor.image(f, width: width)
            var camera = RenderCamera(pose: f.cameraToWorld, intrinsics: f.intrinsics.scaled(toWidth: photo.width, height: photo.height), near: 0.05)
            if let box { // only the part that shows this
                let part = PhotoCrop.around(box, camera: camera, depth: nil, margin: 0)
                (photo, camera) = (part.applied(to: photo), part.applied(to: camera))
            }
            var picture = CPURasterizer.render(cloud, camera: camera).pixels
            if let scene { picture = scene.detailed(ColorImage(width: photo.width, height: photo.height, rgb: picture), cloud, camera: camera).rgb }
            let pixels = exposed(picture, to: photo.rgb)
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

    /// Photos above, renders below, side by side for several keyframes. Only
    /// the first `matched` clouds get the photo's exposure (not heat maps).
    public static func sheet(_ clouds: [GaussianCloud], frames: [ScanFrameInfo], reconstructor: ScanReconstructor, width: Int,
                             matched: Int = .max) throws -> Data {
        let first = try reconstructor.image(frames[0], width: width), w = first.width, h = first.height, rows = clouds.count + 1
        var pixels = [UInt8](repeating: 0, count: w * frames.count * h * rows * 3)
        for (n, f) in frames.enumerated() {
            let photo = try reconstructor.image(f, width: width)
            let camera = RenderCamera(pose: f.cameraToWorld, intrinsics: f.intrinsics.scaled(toWidth: w, height: h), near: 0.05)
            let renders = clouds.enumerated().map { n, cloud -> [Float] in
                let pixels = CPURasterizer.render(cloud, camera: camera).pixels
                return n < matched ? exposed(pixels, to: photo.rgb) : pixels
            }
            for (r, panel) in ([photo.rgb] + renders).enumerated() {
                for y in 0..<h {
                    for i in 0..<(w * 3) { pixels[((r * h + y) * w * frames.count + n * w) * 3 + i] = UInt8(min(max(panel[y * w * 3 + i], 0), 1) * 255) }
                }
            }
        }
        return PNGEncoder.rgb8(width: w * frames.count, height: h * rows, pixels: pixels)
    }

    // MARK: Scan quality view (E72)

    /// Shares of the surface as the app shows them, and the rank correlation
    /// with the difference on held-out photos (splats both judge).
    public static func quality(_ cloud: GaussianCloud, frames: [ScanFrameInfo], holdout: Int, reconstructor: ScanReconstructor, preview: URL?,
                               parameters: ScanQuality.Parameters = .init()) throws -> String {
        let held = frames.enumerated().filter { $0.offset % holdout == holdout / 2 }.map(\.element)
        let known = frames.enumerated().filter { $0.offset % holdout != holdout / 2 }.map(\.element)
        let render: ScanQuality.Render = { camera in
            let image = CPURasterizer.render(cloud, camera: camera)
            return ColorImage(width: image.width, height: image.height, rgb: image.pixels)
        }
        let begin = ContinuousClock.now
        guard let map = try ScanQuality(cloud: cloud, scan: reconstructor, frames: known, parameters: parameters, render: render) else { return "" }
        let seconds = InstantBench.milliseconds(begin.duration(to: .now)) / 1000
        var once = parameters
        once.minViews = 1
        once.photos = 24
        guard let truth = try ScanQuality(cloud: cloud, scan: reconstructor, frames: held, parameters: once, render: render) else { return "" }
        let both = stride(from: 0, to: cloud.count, by: 7).filter { map.difference[$0] >= 0 && truth.difference[$0] >= 0 }
        let a = both.map { map.difference[$0] }, b = both.map { truth.difference[$0] }
        let order = a.indices.sorted { a[$0] < a[$1] }, fifth = max(1, order.count / 5)
        let fifths = (0..<5).map { n -> String in
            let part = order[min(order.count, n * fifth)..<min(order.count, (n + 1) * fifth)]
            return String(format: "%.3f", part.reduce(0) { $0 + b[$1] } / Float(max(1, part.count)))
        }
        if let preview {
            let picks = [1, 3, 5, 7].map { frames[$0 * frames.count / 8] }
            try sheet([cloud, map.painted(cloud)], frames: picks, reconstructor: reconstructor, width: 480, matched: 1).write(to: preview)
        }
        return String(format: "Scan-Qualität: gut %.0f %%, mittel %.0f %%, schwach %.0f %%, kaum fotografiert %.0f %% (%.0f s); Rangkorrelation mit nie gesehenen Fotos %.2f, Abweichung dort je Fünftel ",
                      map.good * 100, map.medium * 100, map.weak * 100, map.unseen * 100, seconds, correlation(ranks(a), ranks(b))) + fifths.joined(separator: " ")
    }

    private static func ranks(_ v: [Float]) -> [Double] {
        var out = [Double](repeating: 0, count: v.count)
        for (rank, i) in v.indices.sorted(by: { v[$0] < v[$1] }).enumerated() { out[i] = Double(rank) }
        return out
    }

    private static func correlation(_ a: [Double], _ b: [Double]) -> Double {
        let n = Double(max(1, a.count)), ma = a.reduce(0, +) / n, mb = b.reduce(0, +) / n
        var ab = 0.0, aa = 1e-12, bb = 1e-12
        for i in a.indices {
            let x = a[i] - ma, y = b[i] - mb
            ab += x * y
            aa += x * x
            bb += y * y
        }
        return ab / (aa * bb).squareRoot()
    }

    // MARK: Cutting out an object (E74)

    /// ARKitScenes rooms have z up; the app's scans have y up. View-dependent color is dropped.
    public static func leveled(_ cloud: GaussianCloud) -> GaussianCloud {
        var out = cloud
        out.shDegree = 0
        out.shRest = []
        let s = Float(0.5).squareRoot()
        for i in 0..<cloud.count {
            let p = cloud.position(i), q = cloud.rotation(i)
            out.positions[i * 3 + 1] = p.z
            out.positions[i * 3 + 2] = -p.y
            // Quarter turn (-s, 0, 0, s) times q.
            let turned = SIMD4(s * (q.x - q.w), s * (q.y + q.z), s * (q.z - q.y), s * (q.w + q.x))
            for a in 0..<4 { out.rotations[i * 4 + a] = turned[a] }
        }
        return out
    }

    public static func cutout(_ cloud: GaussianCloud, frames: [ScanFrameInfo], around: [Float], arc: Float, preview: URL?) throws -> String {
        guard let first = frames.first else { return "keine Fotos" }
        var cameras = frames.map { $0.camera(width: 480, height: 480 * $0.intrinsics.height / $0.intrinsics.width) }
        if around.count == 4 {
            let place = SIMD3(around[0], around[1], around[2]), k = cameras[0].intrinsics
            cameras = (0..<90).map { i in
                // A hand-held circle: height and aim sway.
                let a = Float(i) / 90 * arc * .pi / 180, h: Float = 0.45 + 0.35 * sin(3 * a)
                let eye = place + SIMD3(cos(a), h, sin(a)) * around[3]
                let sway = SIMD3<Float>(sin(5 * a), 0.7 * cos(7 * a), cos(4 * a)) * 0.12 * around[3]
                return RenderCamera(pose: .lookAt(eye: eye, target: place + sway), intrinsics: k, near: 0.05)
            }
        }
        let begin = ContinuousClock.now
        let found = ObjectProposal.find(in: cloud, cameras: cameras)
        let ms = InstantBench.milliseconds(begin.duration(to: .now))
        guard let found else { return String(format: "%@: kein Objekt gefunden (%.0f ms)", first.imagePath, ms) }
        let own = cloud.clipped(to: found.box), lo = found.box.min, size = found.box.max - lo
        if let preview {
            let picks = [0, 1, 2, 3].map { cameras[$0 * cameras.count / 4] }, w = picks[0].intrinsics.width, h = picks[0].intrinsics.height
            var pixels = [UInt8](repeating: 0, count: w * h * 4 * 3 * 3)
            for (r, shown) in [cloud, cloud.marked(SplatCut(.box(found.box))), own].enumerated() {
                for (n, camera) in picks.enumerated() {
                    let image = CPURasterizer.render(shown, camera: camera).pixels
                    for y in 0..<h {
                        for i in 0..<(w * 3) { pixels[((r * h + y) * w * 4 + n * w) * 3 + i] = UInt8(min(max(image[y * w * 3 + i], 0), 1) * 255) }
                    }
                }
            }
            try PNGEncoder.rgb8(width: w * 4, height: h * 3, pixels: pixels).write(to: preview)
        }
        return String(format: "Objekt %.2f x %.2f x %.2f m ab (%.2f, %.2f, %.2f), Unterlage %@, %d von %d Splats (%.0f ms)",
                      size.x, size.y, size.z, lo.x, lo.y, lo.z, found.support.map { String(format: "bei %.2f m", $0) } ?? "keine", own.count, cloud.count, ms)
    }
}
