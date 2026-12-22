import Foundation
@testable import LiveSplatCore

/// A box room with textured walls, rendered exactly by ray casting: photos,
/// LiDAR depth and a scan folder as the capture app writes it.
struct TestRoom: Sendable {
    static let lo = SIMD3<Float>(-2, 0, -1.5), hi = SIMD3<Float>(2, 2.4, 1.5)
    static let full = CameraIntrinsics(fx: 1440, fy: 1440, cx: 960, cy: 720, width: 1920, height: 1440)

    var poses: [Pose]

    /// Cameras on a circle, looking outwards and slightly down; the last ones revisit the first.
    init(count: Int = 20, turns: Float = 1.15) {
        poses = (0..<count).map { i in
            let a = Float(i) / Float(count - 1) * 2 * .pi * turns
            let eye = SIMD3<Float>(0.5 * cos(a), 1.3 + 0.1 * sin(3 * a), 0.4 * sin(a))
            return Pose.lookAt(eye: eye, target: eye + SIMD3(cos(a + 0.4), -0.15, sin(a + 0.4)))
        }
    }

    static func hit(_ origin: SIMD3<Float>, _ d: SIMD3<Float>) -> (t: Float, axis: Int) {
        var best: (Float, Int) = (.infinity, 0)
        for a in 0..<3 where abs(d[a]) > 1e-9 {
            let t = ((d[a] > 0 ? hi[a] : lo[a]) - origin[a]) / d[a]
            if t < best.0 { best = (t, a) }
        }
        return best
    }

    /// Random blobs per wall: corners at several scales, no repetition.
    static func color(_ p: SIMD3<Float>, axis: Int) -> SIMD3<Float> {
        let u = axis == 0 ? p.z : p.x, v = axis == 1 ? p.z : p.y
        let side = p[axis] > 0.5 * (lo[axis] + hi[axis]) ? 1 : 0
        func noise(_ x: Float, _ y: Float, _ seed: Int) -> Float {
            let x0 = Int(x.rounded(.down)), y0 = Int(y.rounded(.down))
            func value(_ i: Int, _ j: Int) -> Float {
                var h = UInt64(truncatingIfNeeded: i &* 73_856_093 ^ j &* 19_349_663 ^ seed &* 83_492_791 ^ (axis * 2 + side) &* 7_919)
                h = (h ^ (h >> 30)) &* 0xBF58_476D_1CE4_E5B9
                h = (h ^ (h >> 27)) &* 0x94D0_49BB_1331_11EB
                return Float((h ^ (h >> 31)) >> 40) / Float(1 << 24)
            }
            let fx = x - Float(x0), fy = y - Float(y0), a = fx * fx * (3 - 2 * fx), b = fy * fy * (3 - 2 * fy)
            return (value(x0, y0) * (1 - a) + value(x0 + 1, y0) * a) * (1 - b) + (value(x0, y0 + 1) * (1 - a) + value(x0 + 1, y0 + 1) * a) * b
        }
        let coarse = noise(u * 6, v * 6, 1), fine = noise(u * 22, v * 22, 2)
        let base: Float = coarse > 0.5 ? 0.75 : 0.3
        let l = base + 0.35 * (fine - 0.5)
        return SIMD3(l, l * 0.9 + 0.05, l * 0.8 + 0.1)
    }

    static func photo(_ pose: Pose, width: Int) -> ColorImage {
        let h = width * 3 / 4, k = full.scaled(toWidth: width, height: h)
        var image = ColorImage(width: width, height: h)
        for y in 0..<h {
            for x in 0..<width {
                var sum = SIMD3<Float>.zero
                for (dx, dy) in [(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)] as [(Float, Float)] {
                    let d = pose.rotate(k.unproject(u: Float(x) + dx, v: Float(y) + dy, depth: 1))
                    let (t, axis) = hit(pose.translation, d)
                    sum += color(pose.translation + d * t, axis: axis)
                }
                image[x, y] = sum / 4
            }
        }
        return image
    }

    static func depth(_ pose: Pose, width: Int = 128) -> DepthMap {
        let h = width * 3 / 4, k = full.scaled(toWidth: width, height: h)
        return DepthMap(width: width, height: h, meters: (0..<(width * h)).map { i in
            hit(pose.translation, pose.rotate(k.unproject(u: Float(i % width) + 0.5, v: Float(i / width) + 0.5, depth: 1))).t
        })
    }

    /// The poses with ARKit-like drift: a slow walk of a few centimeters plus jitter.
    func drifted(centimeters: Float, seed: UInt64 = 3) -> [Pose] {
        var rng = SplitMix(seed: seed), offset = SIMD3<Float>.zero, turn = SIMD3<Float>.zero
        let step = centimeters / 100 / Float(poses.count).squareRoot() * 2
        return poses.enumerated().map { i, p in
            if i > 0 {
                offset += SIMD3(rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1)) * step
                turn += SIMD3(rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1)) * step * 0.3
            }
            var out = p * Pose.exp(rotation: turn, translation: .zero)
            out.translation = p.translation + offset
            return out
        }
    }

    /// Scan folder with the given (wrong) poses; the loader renders photos from the true ones.
    func scan(poses written: [Pose]) throws -> (URL, ScanReconstructor.ImageLoader) {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("room-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory.appendingPathComponent("depth"), withIntermediateDirectories: true)
        var frames: [[String: Any]] = [], truth: [String: Pose] = [:]
        for (i, pose) in poses.enumerated() {
            let name = String(format: "frame_%03d", i), d = Self.depth(pose)
            truth[name] = pose
            try PNGEncoder.gray16(width: d.width, height: d.height, pixels: d.millimeters()).write(to: directory.appendingPathComponent("depth/\(name).png"))
            frames.append(["file_path": "images/\(name).jpg", "depth_file_path": "depth/\(name).png",
                           "transform_matrix": written[i].rows.map { $0.map(Double.init) }])
        }
        let k = Self.full
        let object: [String: Any] = ["fl_x": Double(k.fx), "fl_y": Double(k.fy), "cx": Double(k.cx), "cy": Double(k.cy), "w": k.width, "h": k.height,
                                     "frames": frames, "livesplat": ["mode": "room"]]
        try JSONSerialization.data(withJSONObject: object).write(to: directory.appendingPathComponent("transforms.json"))
        let known = truth
        return (directory, { url, width in Self.photo(known[url.deletingPathExtension().lastPathComponent]!, width: width / 2) })
    }

    /// Largest and median distance of the cameras from the truth after the best rigid fit.
    func error(_ estimate: [Pose]) -> (median: Float, max: Float) {
        // Points in front of every camera pin rotation as well as position.
        let local: [SIMD3<Float>] = [.zero, [0, 0, -1], [0.5, 0, -1]]
        let a = estimate.flatMap { p in local.map { p.transform($0) } }, b = poses.flatMap { p in local.map { p.transform($0) } }
        let t = SceneAligner.rigid(a, b)!
        let e = zip(a, b).map { length(t.transform($0) - $1) }.sorted()
        return (e[e.count / 2], e.last!)
    }
}
