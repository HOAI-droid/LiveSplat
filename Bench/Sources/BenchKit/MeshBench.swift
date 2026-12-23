// Textured mesh of a scan (E75): shape and texture against held-out photos.

import Foundation
import LiveSplatCore

public enum MeshBench {
    public struct Options: Sendable {
        public var parameters = ScanMesher.Parameters()
        /// Where the depth comes from: splats, lidar, both.
        public var source = "both"
        public var cache: URL?
        public var texture = true
        public var evalWidth = 480
        /// Box around a part of the scene.
        public var box: ClipBox?
        public init() {}
    }

    public static func run(_ scan: ScanReconstructor, cloud: GaussianCloud, options o: Options, preview: URL?) throws -> String {
        let views = try ScanMesher.views(scan), all = try ScanDatasetReader.frames(root: scan.scan)
        let used = Set(views.map(\.frame.imagePath)), held = all.filter { !used.contains($0.imagePath) }
        var lines = ["\(views.count) Fotos, \(held.count) zurückgehalten, Tiefe: \(o.source)"]
        let splats = surface(cloud, cache: o.cache)
        var parameters = o.parameters
        if o.source != "both" { parameters.agree = (0, 0) }
        let byPose = Dictionary(views.map { ($0.frame.cameraToWorld, $0.frame) }, uniquingKeysWith: { a, _ in a })
        let filter = DepthEdgeFilter()
        let depth: ScanMesher.Depth = { camera in
            guard o.source == "lidar" else { return splats(camera) }
            let (map, confidence) = try scan.depth(byPose[camera.pose]!, maxDepth: 5)
            var out = filter.apply(map, confidence: confidence).0
            if let confidence { for i in out.meters.indices where confidence.values[i] < 2 { out.meters[i] = 0 } }
            return out
        }
        var keep: (@Sendable (SIMD3<Float>) -> Bool)?, bounds: (min: SIMD3<Float>, max: SIMD3<Float>)?
        if let box = o.box {
            keep = { box.contains($0) }
            bounds = (box.min, box.max)
        }
        guard let (mesh, report) = try ScanMesher(parameters: parameters).shape(scan,
            views: views, bounds: bounds, keep: keep, maxDepth: 5, depth: depth) else { return "keine Fläche" }
        lines.append(String(format: "Voxel %.1f mm, %d Dreiecke roh, %d nach dem Vereinfachen, %.1f m²", report.voxel * 1000, report.rawTriangles, mesh.triangles.count, mesh.area))
        lines.append(String(format: "glatte Flächen: %d mit %.1f m², Dellen bis %.1f mm, Neigung der Dreiecke %.1f -> %.1f Grad, %d Reste entfernt, %d Dreiecke verdreht",
                            report.flat.regions, report.flat.area, report.flat.noise * 1000, report.flat.tiltBefore, report.flat.tiltAfter, report.flat.islands, report.flat.flipped))
        lines.append("Zeit: " + report.seconds.map { "\($0.key.rawValue) \(String(format: "%.1f", $0.value)) s" }.sorted().joined(separator: ", "))
        // Shape against the LiDAR of photos that did not take part.
        var errors: [Float] = [], missing = 0
        for f in held where f.depthPath != nil {
            let (lidar, confidence) = try scan.depth(f, maxDepth: 4)
            let k = f.intrinsics.scaled(toWidth: lidar.width, height: lidar.height)
            let seen = mesh.depth(from: RenderCamera(pose: f.cameraToWorld, intrinsics: k, near: 0.05))
            for i in stride(from: 0, to: lidar.meters.count, by: 3) where lidar.meters[i] > 0 && (confidence?.values[i] ?? 2) >= 2 {
                if seen.meters[i] > 0 { errors.append(abs(seen.meters[i] - lidar.meters[i])) } else { missing += 1 }
            }
        }
        errors.sort()
        if !errors.isEmpty {
            func at(_ q: Double) -> Double { Double(errors[Int(q * Double(errors.count - 1))]) * 1000 }
            lines.append(String(format: "gegen LiDAR nie genutzter Bilder: Mitte %.1f mm, 90 %% unter %.1f mm, Löcher %.1f %%", at(0.5), at(0.9),
                                100 * Double(missing) / Double(missing + errors.count)))
        }
        var textured: TexturedMesh?
        if o.texture {
            let begin = ContinuousClock.now
            guard let (mesh, report) = try MeshTexturer(parameters: o.parameters.texture).texture(mesh, views: views, scan: scan, voxel: report.voxel) else { return "abgebrochen" }
            textured = mesh
            lines.append(String(format: "Textur: %d x %d Pixel, %d Stücke aus %d Fotos, Bildpunkt %.2f mm, %.1f %% ohne Foto, %.1f s", mesh.pages.count, mesh.pages[0].size, report.patches,
                                report.photos, report.pixel * 1000, report.unseen * 100, InstantBench.milliseconds(begin.duration(to: .now)) / 1000))
            var psnr = 0.0, ssim = 0.0, detail = 0.0
            let calm = held.sorted { $0.blurAt960 < $1.blurAt960 }.prefix((held.count + 1) / 2)
            for f in calm {
                let photo = try scan.image(f, width: o.evalWidth), w = photo.width, h = photo.height
                let (image, covered) = mesh.render(f.camera(width: w, height: h))
                var fair = image.exposed(like: photo) { x, y in !covered[y * w + x] }
                for y in 0..<h { for x in 0..<w where !covered[y * w + x] { fair[x, y] = photo[x, y] } }
                let a = RGBImage(width: w, height: h, pixels: fair.rgb), b = RGBImage(width: w, height: h, pixels: photo.rgb)
                psnr += Metrics.psnr(a, b)
                ssim += Metrics.ssim(a, b)
                detail += SceneBench.detail(fair.rgb, photo.rgb, width: w, height: h)
            }
            if !calm.isEmpty {
                let n = Double(calm.count)
                lines.append(String(format: "nie gesehene ruhige Fotos (%d px, wo Fläche ist): %.2f dB, SSIM %.3f, feine Kanten %.0f %%", o.evalWidth, psnr / n, ssim / n, detail / n * 100))
            }
        }
        if let preview {
            var picks = held.isEmpty ? all : held
            if o.box != nil { // the photos that show most of the part
                func seen(_ f: ScanFrameInfo) -> Int { mesh.depth(from: f.camera(width: 64, height: 48)).meters.filter { $0 > 0 }.count }
                picks = Array(all.map { ($0, seen($0)) }.sorted { $0.1 > $1.1 }.prefix(24).map(\.0))
            }
            let step = max(1, picks.count / 4)
            try sheet(mesh, textured, frames: (0..<4).map { picks[min(picks.count - 1, $0 * step + (o.box == nil ? step / 2 : 0))] }, scan: scan).write(to: preview)
        }
        return lines.joined(separator: "\n")
    }

    /// Depth of the splats. The CPU needs about a second per picture; `cache` keeps them between runs.
    static func surface(_ cloud: GaussianCloud, cache: URL?) -> (RenderCamera) -> DepthMap {
        { camera in
            let k = camera.intrinsics, p = camera.position
            let file = cache?.appendingPathComponent(String(format: "%d-%d-%.5f-%.5f-%.5f.depth", cloud.count, k.width, p.x, p.y, p.z))
            if let file, let data = try? Data(contentsOf: file), data.count == k.width * k.height * 4 {
                return DepthMap(width: k.width, height: k.height, meters: data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) })
            }
            let map = CPURasterizer.depth(cloud, camera: camera)
            if let file { try? map.meters.withUnsafeBytes { Data($0) }.write(to: file) }
            return map
        }
    }

    /// The file as the app writes it.
    public static func export(_ scan: ScanReconstructor, cloud: GaussianCloud, to directory: URL, options: MeshExportOptions, cache: URL?) throws -> String {
        let begin = ContinuousClock.now, name = "netz-\(options.detail.rawValue)"
        guard let r = try MeshExporter.export(scan, cloud: cloud, name: name, to: directory, options: options, depth: surface(cloud, cache: cache)) else { return "abgebrochen" }
        return String(format: "%@: %.1f MB, %d Dreiecke, Voxel %.1f mm, Bildpunkt %.2f mm, %.1f %% ohne Foto, %.0f s", r.url.lastPathComponent, Double(r.bytes) / 1e6, r.triangles,
                      r.voxel * 1000, (r.pixel ?? 0) * 1000, r.unseen * 100, InstantBench.milliseconds(begin.duration(to: .now)) / 1000)
    }

    /// Photos on top, the shaded shape below, then with texture.
    static func sheet(_ mesh: TriangleMesh, _ textured: TexturedMesh?, frames: [ScanFrameInfo], scan: ScanReconstructor) throws -> Data {
        let w = 720, h = w * frames[0].intrinsics.height / frames[0].intrinsics.width
        var pixels = [UInt8](repeating: 0, count: w * h * 3 * frames.count * (textured == nil ? 2 : 3))
        func put(_ image: ColorImage, _ column: Int, _ row: Int) {
            for y in 0..<min(h, image.height) { for x in 0..<min(w, image.width) {
                let c = image[x, y], o = ((row * h + y) * w * frames.count + column * w + x) * 3
                for a in 0..<3 { pixels[o + a] = UInt8(min(max(c[a], 0), 1) * 255) }
            }}
        }
        for (n, f) in frames.enumerated() {
            let photo = try scan.image(f, width: 960), camera = f.camera(width: w, height: h)
            var small = ColorImage(width: w, height: h)
            for y in 0..<h { for x in 0..<w { small[x, y] = photo[x * photo.width / w, y * photo.height / h] } }
            put(small, n, 0)
            put(mesh.shaded(from: camera), n, 1)
            if let textured { put(textured.render(camera).image.exposed(like: small), n, 2) }
        }
        return PNGEncoder.rgb8(width: w * frames.count, height: pixels.count / (w * frames.count * 3), pixels: pixels)
    }
}
