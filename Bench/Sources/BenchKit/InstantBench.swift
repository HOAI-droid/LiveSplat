// Instant splats (M3): time to the first splats, time per keyframe and the
// quality of the start value on held-out views.
//
// Two sources:
//   - a synthetic room (ray cast, runs everywhere, deterministic);
//   - a scan from the capture app (needs ImageIO for the JPEGs, so macOS).
// Every `holdoutEvery`-th keyframe is not given to the splatter and only
// used to measure PSNR of the CPU reference render.

import Foundation
import LiveSplatCore

public struct InstantBench: Sendable {
    public struct Frame: Sendable {
        public var color: ColorImage
        public var depth: DepthMap
        public var confidence: ConfidenceMap?
        public var intrinsics: CameraIntrinsics
        public var pose: Pose
    }

    public struct Result: Sendable {
        public var source: String
        public var workingSize: (Int, Int)
        public var depthSize: (Int, Int)
        public var keyframes: Int
        public var heldOut: Int
        public var firstKeyframeMs: Double
        public var upsampleMs: [Double]
        public var splatMs: [Double]
        public var splats: Int
        public var splatsAfterFirst: Int
        public var carved: Int
        public var pruned: Int
        public var edgeRemoved: Int = 0
        public var psnr: Double?
        /// Per held-out view: keyframe index, PSNR (dB), coverage (0...1).
        public var views: [(index: Int, psnr: Double, coverage: Double)] = []
        public var coverage: Double?
        public var peakMemoryBytes: UInt64?

        public func markdown(platform: String) -> String {
            func median(_ a: [Double]) -> Double { a.isEmpty ? 0 : a.sorted()[a.count / 2] }
            let rows: [(String, String)] = [
                ("Quelle", source),
                ("Arbeitsauflösung", "\(workingSize.0) × \(workingSize.1), Tiefe \(depthSize.0) × \(depthSize.1)"),
                ("Keyframes (davon zurückgehalten)", "\(keyframes) (\(heldOut))"),
                ("**Erste Splats nach erstem Keyframe**", String(format: "**%.1f ms** (%d Splats)", firstKeyframeMs, splatsAfterFirst)),
                ("Tiefe verdichten pro Keyframe (Median / Max)", String(format: "%.1f / %.1f ms", median(upsampleMs), upsampleMs.max() ?? 0)),
                ("Splats setzen pro Keyframe (Median / Max)", String(format: "%.1f / %.1f ms", median(splatMs), splatMs.max() ?? 0)),
                ("Splats am Ende", "\(splats)"),
                ("Freiraum: gesenkt / entfernt", "\(carved) / \(pruned)"),
                ("Kantenfilter: entfernte Tiefenwerte", "\(edgeRemoved)"),
                ("PSNR zurückgehaltene Ansichten", psnr.map { String(format: "%.2f dB", $0) } ?? "–"),
                ("Abdeckung zurückgehaltene Ansichten", coverage.map { String(format: "%.1f %%", $0 * 100) } ?? "–"),
                ("Spitzenspeicher", peakMemoryBytes.map { String(format: "%.0f MB", Double($0) / 1_048_576) } ?? "–"),
            ]
            var text = "| Messgröße | Wert |\n| --- | ---: |\n"
            for (k, v) in rows { text += "| \(k) | \(v) |\n" }
            text += "\nCPU-Referenz, ein Thread. Messplatz: \(platform)"
            return text
        }
    }

    // MARK: Running

    public static func run(frames: [Frame], source: String, holdoutEvery: Int = 8, workingWidth: Int = 480,
                           parameters: InstantSplatter.Parameters = .init(), maxDepth: Float = .infinity,
                           edgeFilter: DepthEdgeFilter? = nil) -> (Result, GaussianCloud) {
        precondition(!frames.isEmpty)
        var upsampler = DepthUpsampler()
        upsampler.parameters.maxDepth = maxDepth
        var splatter = InstantSplatter(parameters: parameters)
        var upsampleMs: [Double] = [], splatMs: [Double] = []
        var first: Double?
        var afterFirst = 0
        var carved = 0, pruned = 0, edgeRemoved = 0
        var heldOut: [(Frame, ColorImage, CameraIntrinsics, Int)] = []
        var views: [(index: Int, psnr: Double, coverage: Double)] = []
        var working = (0, 0)

        for (index, frame) in frames.enumerated() {
            let factor = max(1, frame.color.width / workingWidth)
            let start = ContinuousClock.now
            let color = frame.color.downsampled(by: factor)
            let k = frame.intrinsics.scaled(toWidth: color.width, height: color.height)
            working = (color.width, color.height)
            if index % holdoutEvery == holdoutEvery - 1 {
                heldOut.append((frame, color, k, index))
                continue
            }
            var raw = frame.depth
            if let edgeFilter {
                let (filtered, r) = edgeFilter.apply(frame.depth, confidence: frame.confidence)
                raw = filtered
                edgeRemoved += r.removed
            }
            let dense = upsampler.upsample(depth: raw, confidence: frame.confidence, guide: color.luma)
            let mid = ContinuousClock.now
            let report = splatter.add(InstantKeyframe(color: color, depth: dense, intrinsics: k, cameraToWorld: frame.pose))
            let end = ContinuousClock.now
            upsampleMs.append(milliseconds(start.duration(to: mid)))
            splatMs.append(milliseconds(mid.duration(to: end)))
            carved += report.carved
            pruned += report.pruned
            if first == nil {
                first = milliseconds(start.duration(to: end))
                afterFirst = report.totalSplats
            }
        }

        var psnrSum = 0.0, coverageSum = 0.0
        // Evaluate held-out views (rendered against black and white to get coverage).
        for (frame, color, k, index) in heldOut {
            let camera = RenderCamera(pose: frame.pose, intrinsics: k, near: 0.05)
            let black = CPURasterizer.render(splatter.cloud, camera: camera, background: .zero)
            let white = CPURasterizer.render(splatter.cloud, camera: camera, background: .one)
            var mse = 0.0, covered = 0.0
            let n = color.width * color.height
            for i in 0..<n {
                let alpha = 1 - Double(white.pixels[i * 3 + 1] - black.pixels[i * 3 + 1])
                if alpha > 0.5 { covered += 1 }
                for c in 0..<3 {
                    let d = Double(min(max(black.pixels[i * 3 + c], 0), 1) - color.rgb[i * 3 + c])
                    mse += d * d
                }
            }
            mse /= Double(n * 3)
            let psnr = 10 * log10(1 / max(mse, 1e-12))
            psnrSum += psnr
            coverageSum += covered / Double(n)
            views.append((index, psnr, covered / Double(n)))
        }
        let first0 = frames[0]
        let result = Result(
            source: source,
            workingSize: working,
            depthSize: (first0.depth.width, first0.depth.height),
            keyframes: frames.count,
            heldOut: heldOut.count,
            firstKeyframeMs: first ?? 0,
            upsampleMs: upsampleMs,
            splatMs: splatMs,
            splats: splatter.cloud.count,
            splatsAfterFirst: afterFirst,
            carved: carved,
            pruned: pruned,
            psnr: heldOut.isEmpty ? nil : psnrSum / Double(heldOut.count),
            coverage: heldOut.isEmpty ? nil : coverageSum / Double(heldOut.count),
            peakMemoryBytes: MemoryFootprint.sample()?.peakBytes
        )
        var withEdges = result
        withEdges.edgeRemoved = edgeRemoved
        withEdges.views = views
        return (withEdges, splatter.cloud)
    }

    public static func milliseconds(_ d: Duration) -> Double {
        Double(d.components.seconds) * 1000 + Double(d.components.attoseconds) / 1e15
    }

    // MARK: Scans from the capture app

    public enum ScanError: Error, CustomStringConvertible {
        case malformed(String)
        public var description: String {
            switch self { case .malformed(let why): return "scan not readable: \(why)" }
        }
    }

    /// Reads a Nerfstudio dataset written by the capture app (M1).
    /// `maxWidth` decodes each color image at the largest integer reduction
    /// not narrower than it (intrinsics scaled along), so a long scan does not
    /// hold every 1920 x 1440 image in fp32 (115 frames = 3.8 GB).
    public static func loadScan(_ root: URL, limit: Int? = nil, maxWidth: Int? = nil) throws -> [Frame] {
        let json = try JSONSerialization.jsonObject(with: Data(contentsOf: root.appendingPathComponent("transforms.json")))
        guard let object = json as? [String: Any], var raw = object["frames"] as? [[String: Any]] else {
            throw ScanError.malformed("transforms.json without frames")
        }
        raw.sort { ($0["file_path"] as? String ?? "") < ($1["file_path"] as? String ?? "") }
        if let limit { raw = Array(raw.prefix(limit)) }
        func number(_ entry: [String: Any], _ key: String) -> Double? {
            (entry[key] as? Double) ?? (object[key] as? Double) ?? (entry[key] as? Int).map(Double.init) ?? (object[key] as? Int).map(Double.init)
        }
        return try raw.map { entry in
            guard let path = entry["file_path"] as? String,
                  let depthPath = entry["depth_file_path"] as? String,
                  // ARKit's poses even after `refine`/`poses` wrote corrected ones (E61), so every
                  // measurement starts from the same capture.
                  let rows = (entry["arkit_transform_matrix"] ?? entry["transform_matrix"]) as? [[Double]], rows.count == 4,
                  let fx = number(entry, "fl_x"), let fy = number(entry, "fl_y"),
                  let cx = number(entry, "cx"), let cy = number(entry, "cy"),
                  let w = number(entry, "w"), let h = number(entry, "h") else {
                throw ScanError.malformed("frame without image, depth, pose or intrinsics")
            }
            let image = try RGBImage.load(contentsOf: root.appendingPathComponent(path))
            var color = ColorImage(width: image.width, height: image.height, rgb: image.pixels)
            if let maxWidth, image.width / maxWidth > 1 { color = color.downsampled(by: image.width / maxWidth) }
            let depth16 = try StoredPNGReader.gray16(Data(contentsOf: root.appendingPathComponent(depthPath)))
            let depth = DepthMap(width: depth16.width, height: depth16.height, meters: depth16.values.map { Float($0) * 0.001 })
            var confidence: ConfidenceMap?
            if let confidencePath = entry["confidence_file_path"] as? String {
                let c = try StoredPNGReader.gray8(Data(contentsOf: root.appendingPathComponent(confidencePath)))
                confidence = ConfidenceMap(width: c.width, height: c.height, values: c.values)
            }
            let m = rows.map { $0.map(Float.init) }
            let pose = Pose(c0: SIMD4(m[0][0], m[1][0], m[2][0], m[3][0]), c1: SIMD4(m[0][1], m[1][1], m[2][1], m[3][1]),
                            c2: SIMD4(m[0][2], m[1][2], m[2][2], m[3][2]), c3: SIMD4(m[0][3], m[1][3], m[2][3], m[3][3]))
            let k = CameraIntrinsics(fx: Float(fx), fy: Float(fy), cx: Float(cx), cy: Float(cy), width: Int(w), height: Int(h))
                .scaled(toWidth: color.width, height: color.height)
            return Frame(color: color, depth: depth, confidence: confidence, intrinsics: k, pose: pose)
        }
    }
}

// MARK: - Synthetic room

/// A 5 x 2.6 x 4 m room with textured walls, floor and ceiling and a table,
/// seen by a camera that walks a loop through it. LiDAR-like depth is point
/// sampled at 256 x 192 (exact, no sensor noise); the color image is ray
/// cast directly at the working size with the intrinsics of a 1920 x 1440
/// frame scaled down.
public enum SyntheticRoom {
    struct Box {
        var lo: SIMD3<Float>
        var hi: SIMD3<Float>
        var inside: Bool
    }

    static let room = Box(lo: [-2.5, 0, -2], hi: [2.5, 2.6, 2], inside: true)
    static let table = Box(lo: [-0.6, 0, -0.4], hi: [0.6, 0.75, 0.4], inside: false)
    /// Optional cabinet in front of a wall: silhouettes with depth jumps (edge filter, E59).
    static let cabinet = Box(lo: [1.7, 0, -0.3], hi: [2.1, 1.2, 0.3], inside: false)

    /// Distance along the ray to the nearest surface and the point there.
    static func hit(origin: SIMD3<Float>, direction: SIMD3<Float>, cabinet withCabinet: Bool = false) -> (Float, SIMD3<Float>)? {
        var best: Float = .infinity
        for box in withCabinet ? [room, table, cabinet] : [room, table] {
            var tNear: Float = -.infinity, tFar: Float = .infinity
            for a in 0..<3 {
                let inv = 1 / direction[a]
                var t0 = (box.lo[a] - origin[a]) * inv, t1 = (box.hi[a] - origin[a]) * inv
                if t0 > t1 { swap(&t0, &t1) }
                tNear = max(tNear, t0)
                tFar = min(tFar, t1)
            }
            guard tNear <= tFar else { continue }
            let t = box.inside ? tFar : tNear
            if t > 0.01, t < best { best = t }
        }
        return best.isFinite ? (best, origin + direction * best) : nil
    }

    /// Surface color: plaster with a soft gradient, a tiled floor, a wooden
    /// table, striped posters with sharp edges, fine grain everywhere.
    static func color(_ p: SIMD3<Float>, cabinet withCabinet: Bool = false) -> SIMD3<Float> {
        if withCabinet, p.x > 1.699, p.x < 2.101, p.y < 1.201, abs(p.z) < 0.301 {
            let panel = abs(p.z) < 0.01 || abs(p.y - 0.6) < 0.01
            return panel ? [0.2, 0.2, 0.22] : [0.3, 0.45, 0.4]
        }
        func hash(_ x: Int, _ y: Int) -> Float {
            var h = UInt32(truncatingIfNeeded: x &* 73_856_093 ^ y &* 19_349_663)
            h = (h ^ (h >> 13)) &* 0x5bd1_e995
            return Float(h & 0xFFFF) / 65535
        }
        let grain = hash(Int((p.x * 400).rounded(.down)) &+ Int((p.z * 400).rounded(.down)) &* 7, Int((p.y * 400).rounded(.down))) * 0.04
        if p.y < 0.001 { // floor tiles of 30 cm with dark joints
            let u = p.x / 0.3, v = p.z / 0.3
            let joint = min(abs(u - u.rounded()), abs(v - v.rounded())) < 0.03
            let tone = hash(Int(u.rounded(.down)), Int(v.rounded(.down))) * 0.08
            return joint ? [0.25, 0.24, 0.22] : SIMD3(0.62, 0.58, 0.52) + tone + grain
        }
        if abs(p.y - 0.75) < 0.001, abs(p.x) <= 0.6, abs(p.z) <= 0.4 { // table top
            let ring = (sin(p.x * 60 + sin(p.z * 9) * 3) + 1) * 0.06
            return SIMD3(0.45, 0.3, 0.18) + ring + grain
        }
        if p.y < 0.75, abs(p.x) <= 0.6, abs(p.z) <= 0.4 { return SIMD3(0.35, 0.22, 0.13) + grain }
        if p.y > 2.59 { return SIMD3(0.92, 0.92, 0.9) + grain * 0.5 }
        // Walls: plaster and two posters.
        let along = abs(p.z) > 1.99 ? p.x : p.z
        if p.y > 1.1, p.y < 1.9, abs(along) < 0.6 {
            let stripes = Int(((along + 0.6) / 0.15).rounded(.down)) % 3
            let palette: [SIMD3<Float>] = [[0.75, 0.2, 0.15], [0.15, 0.35, 0.6], [0.9, 0.8, 0.3]]
            return palette[stripes] + grain
        }
        return SIMD3(0.8, 0.78, 0.74) - (p.y / 2.6) * 0.1 + grain
    }

    /// Camera walk: a loop of radius 1.2 m at eye height, looking outward
    /// and slightly down, 4 to 5 cm between keyframes.
    public static func frames(count: Int = 120, colorWidth: Int = 480, colorHeight: Int = 360,
                              depthWidth: Int = 256, depthHeight: Int = 192, cabinet: Bool = false) -> [InstantBench.Frame] {
        // iPhone 16 Pro main camera at 1920 x 1440: fx about 1440.
        let full = CameraIntrinsics(fx: 1440, fy: 1440, cx: 960, cy: 720, width: 1920, height: 1440)
        let k = full.scaled(toWidth: colorWidth, height: colorHeight)
        let kd = full.scaled(toWidth: depthWidth, height: depthHeight)
        return (0..<count).map { i in
            let a = Float(i) / Float(count) * 2 * .pi
            let eye = SIMD3<Float>(cos(a) * 1.2, 1.5, sin(a) * 1.2)
            let look = SIMD3<Float>(cos(a + 0.9) * 3, 1.1, sin(a + 0.9) * 3)
            let pose = Pose.lookAt(eye: eye, target: look)
            var color = ColorImage(width: colorWidth, height: colorHeight)
            cast(pose: pose, k: k, cabinet: cabinet) { x, y, t, p in color[x, y] = Self.color(p, cabinet: cabinet); _ = t }
            var meters = [Float](repeating: 0, count: depthWidth * depthHeight)
            cast(pose: pose, k: kd, cabinet: cabinet) { x, y, t, _ in meters[y * depthWidth + x] = t }
            return InstantBench.Frame(color: color, depth: DepthMap(width: depthWidth, height: depthHeight, meters: meters),
                                      confidence: nil, intrinsics: k, pose: pose)
        }
    }

    /// Splats whose center lies more than `tolerance` from every surface of
    /// the room (floaters, e.g. disks from flying pixels at edges).
    public static func offSurface(_ cloud: GaussianCloud, tolerance: Float = 0.03, cabinet withCabinet: Bool = false) -> Int {
        func distance(_ p: SIMD3<Float>, _ b: Box) -> Float {
            if b.inside {
                return min(p.x - b.lo.x, b.hi.x - p.x, p.y - b.lo.y, b.hi.y - p.y, p.z - b.lo.z, b.hi.z - p.z)
            }
            let q = SIMD3<Float>(max(b.lo.x - p.x, 0, p.x - b.hi.x), max(b.lo.y - p.y, 0, p.y - b.hi.y), max(b.lo.z - p.z, 0, p.z - b.hi.z))
            let outside = (q * q).sum().squareRoot()
            if outside > 0 { return outside }
            return min(p.x - b.lo.x, b.hi.x - p.x, p.y - b.lo.y, b.hi.y - p.y, p.z - b.lo.z, b.hi.z - p.z)
        }
        var count = 0
        for i in 0..<cloud.count {
            let p = cloud.position(i)
            var d = min(abs(distance(p, room)), abs(distance(p, table)))
            if withCabinet { d = min(d, abs(distance(p, cabinet))) }
            if d > tolerance { count += 1 }
        }
        return count
    }

    /// LiDAR-like edges: depth averaged over the 3 x 3 sensor footprint
    /// where it jumps (flying pixels between foreground and background), and
    /// medium confidence there, high elsewhere, as ARKit reports it.
    public static func mixEdges(_ frames: [InstantBench.Frame], jump: Float = 0.05) -> [InstantBench.Frame] {
        frames.map { frame in
            let d = frame.depth, w = d.width, h = d.height
            var meters = d.meters
            var confidence = [UInt8](repeating: 2, count: w * h)
            for y in 0..<h {
                for x in 0..<w {
                    var lo = Float.infinity, hi: Float = 0, sum: Float = 0, n: Float = 0
                    for ny in max(0, y - 1)...min(h - 1, y + 1) {
                        for nx in max(0, x - 1)...min(w - 1, x + 1) {
                            let v = d.meters[ny * w + nx]
                            guard v > 0 else { continue }
                            lo = min(lo, v); hi = max(hi, v); sum += v; n += 1
                        }
                    }
                    if n > 0, hi - lo > jump * lo {
                        meters[y * w + x] = sum / n
                        confidence[y * w + x] = 1
                    }
                }
            }
            var mixed = frame
            mixed.depth = DepthMap(width: w, height: h, meters: meters)
            mixed.confidence = ConfidenceMap(width: w, height: h, values: confidence)
            return mixed
        }
    }

    static func cast(pose: Pose, k: CameraIntrinsics, cabinet: Bool = false, _ body: (Int, Int, Float, SIMD3<Float>) -> Void) {
        let origin = pose.translation
        for y in 0..<k.height {
            for x in 0..<k.width {
                let camera = k.unproject(u: Float(x) + 0.5, v: Float(y) + 0.5, depth: 1)
                let world = pose.transform(camera) - origin
                guard let (t, p) = hit(origin: origin, direction: world, cabinet: cabinet) else { continue }
                body(x, y, t, p) // camera ray has view depth 1, so t is the view depth
            }
        }
    }
}
