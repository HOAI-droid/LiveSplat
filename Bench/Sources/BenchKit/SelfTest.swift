// Synthetic dataset to check the benchmark pipeline without real scans.

import Foundation

public enum SyntheticDataset {
    public static let frameCount = 16
    public static let width = 96
    public static let height = 64
    /// Standard deviation-free offset added by the "offset" method; its PSNR
    /// is exactly -10 log10(offset^2) wherever no clipping occurs.
    public static let offset: Float = 0.05

    /// Writes `<root>/synthetic/` with transforms.json, images and three
    /// method folders under `<root>/renders/synthetic/`. Returns both paths.
    @discardableResult
    public static func write(to root: URL) throws -> (dataset: URL, renders: URL) {
        let fm = FileManager.default
        let dataset = root.appendingPathComponent("synthetic")
        let images = dataset.appendingPathComponent("images")
        let renders = root.appendingPathComponent("renders/synthetic")
        try fm.createDirectory(at: images, withIntermediateDirectories: true)

        var frames: [[String: Any]] = []
        var truths: [(String, RGBImage)] = []
        for i in 0..<frameCount {
            let name = String(format: "frame_%05d", i)
            let image = RGBImage(width: width, height: height) { x, y, c in
                // Smooth gradients plus a checker pattern, kept inside [0.1, 0.9]
                // so the offset method never clips.
                let checker: Float = ((x / 8 + y / 8 + i) % 2 == 0) ? 0.15 : 0
                let gradient = Float(x + c * 13) / Float(width + 26) * 0.5 + Float(y) / Float(height) * 0.15
                return 0.1 + gradient + checker
            }
            try image.encodePPM().write(to: images.appendingPathComponent("\(name).ppm"))
            frames.append(["file_path": "images/\(name).ppm", "transform_matrix": identity])
            truths.append((name, image))
        }
        let transforms: [String: Any] = ["camera_model": "OPENCV", "fl_x": 80.0, "fl_y": 80.0, "cx": 48.0, "cy": 32.0, "w": width, "h": height, "frames": frames]
        try JSONSerialization.data(withJSONObject: transforms, options: [.prettyPrinted, .sortedKeys])
            .write(to: dataset.appendingPathComponent("transforms.json"))

        let methods: [(String, (RGBImage) -> RGBImage)] = [
            ("perfect", { $0 }),
            ("offset", { image in RGBImage(width: image.width, height: image.height, pixels: image.pixels.map { $0 + offset }) }),
            ("blurred", { image in boxBlur(image) }),
        ]
        for (method, transform) in methods {
            let dir = renders.appendingPathComponent(method)
            try fm.createDirectory(at: dir, withIntermediateDirectories: true)
            for (index, (name, truth)) in truths.enumerated() where index % BenchDataset.defaultHoldoutEvery == 0 {
                try transform(truth).encodePPM().write(to: dir.appendingPathComponent("\(name).ppm"))
            }
            let meta = MethodMeta(method: method, device: "synthetic", trainSeconds: 1, peakMemoryBytes: 1 << 30, numSplats: 1000)
            try JSONEncoder().encode(meta).write(to: dir.appendingPathComponent("meta.json"))
        }
        return (dataset, renders)
    }

    private static let identity: [[Double]] = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]

    private static func boxBlur(_ image: RGBImage) -> RGBImage {
        RGBImage(width: image.width, height: image.height) { x, y, c in
            var sum: Float = 0
            var n: Float = 0
            for dy in -1...1 {
                for dx in -1...1 {
                    let sx = x + dx, sy = y + dy
                    guard sx >= 0, sx < image.width, sy >= 0, sy < image.height else { continue }
                    sum += image.pixels[(sy * image.width + sx) * 3 + c]
                    n += 1
                }
            }
            return sum / n
        }
    }
}
