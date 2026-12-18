// Refinement after the scan (M4 in the app): loads the keyframes of a saved
// scan at the working resolution, starts from its instant splats and trains
// within a time budget, then writes trained_splats.ply next to the dataset.
//
// The GPU trainer is used where available, but only after a self-check: one
// patch rendered on the GPU must match the CPU reference. Otherwise the CPU
// trainer runs (slower, same math). Reading transforms.json and the training
// loop are platform independent; decoding JPEG needs ImageIO (Apple).

import Foundation
#if canImport(ImageIO)
import CoreGraphics
import ImageIO
#endif

/// One keyframe as listed in transforms.json.
public struct ScanFrameInfo: Sendable {
    public var imagePath: String
    public var cameraToWorld: Pose
    /// Intrinsics of the stored image (full resolution).
    public var intrinsics: CameraIntrinsics
}

public enum ScanDatasetReader {
    public enum ReadError: Error, CustomStringConvertible {
        case malformed(String)
        public var description: String {
            switch self { case .malformed(let why): return "scan not readable: \(why)" }
        }
    }

    /// Frames of a Nerfstudio dataset written by the capture app, sorted by path.
    public static func frames(root: URL) throws -> [ScanFrameInfo] {
        let json = try JSONSerialization.jsonObject(with: Data(contentsOf: root.appendingPathComponent("transforms.json")))
        guard let object = json as? [String: Any], let raw = object["frames"] as? [[String: Any]] else {
            throw ReadError.malformed("transforms.json without frames")
        }
        func number(_ entry: [String: Any], _ key: String) -> Float? {
            for source in [entry, object] {
                if let d = source[key] as? Double { return Float(d) }
                if let i = source[key] as? Int { return Float(i) }
            }
            return nil
        }
        return try raw.map { entry -> ScanFrameInfo in
            guard let path = entry["file_path"] as? String,
                  let rows = entry["transform_matrix"] as? [[Double]], rows.count == 4, rows.allSatisfy({ $0.count == 4 }),
                  let fx = number(entry, "fl_x"), let fy = number(entry, "fl_y"),
                  let cx = number(entry, "cx"), let cy = number(entry, "cy"),
                  let w = number(entry, "w"), let h = number(entry, "h") else {
                throw ReadError.malformed("frame without image, pose or intrinsics")
            }
            let m = rows.map { $0.map(Float.init) }
            let pose = Pose(c0: SIMD4(m[0][0], m[1][0], m[2][0], m[3][0]), c1: SIMD4(m[0][1], m[1][1], m[2][1], m[3][1]),
                            c2: SIMD4(m[0][2], m[1][2], m[2][2], m[3][2]), c3: SIMD4(m[0][3], m[1][3], m[2][3], m[3][3]))
            return ScanFrameInfo(imagePath: path, cameraToWorld: pose,
                                 intrinsics: CameraIntrinsics(fx: fx, fy: fy, cx: cx, cy: cy, width: Int(w), height: Int(h)))
        }
        .sorted { $0.imagePath < $1.imagePath }
    }
}

public final class ScanRefiner: @unchecked Sendable {
    public enum Backend: String, Codable, Sendable {
        case cpu, metal
    }

    public struct Parameters: Sendable {
        /// Training time budget (the concept's target: at most 60 to 90 s).
        public var seconds: Double = 60
        public var maxSteps = 5000
        public var workingWidth = 480
        /// Prefer the GPU (after the self-check).
        public var useGPU = true
        public var training = SplatTrainer.Parameters()
        public init() {}
    }

    public struct Progress: Sendable {
        public var step: Int
        public var seconds: Double
        /// 0...1 of the time budget (or of maxSteps, whichever is nearer).
        public var fraction: Double
        public var loss: Float
        public var backend: Backend
    }

    public struct Summary: Codable, Sendable {
        public var steps: Int
        public var seconds: Double
        public var backend: Backend
        public var keyframes: Int
        public var splatsBefore: Int
        public var splatsAfter: Int
        public var finalLoss: Float
        /// Why the GPU was not used, if it was not.
        public var gpuNote: String?
        public var cancelled: Bool
    }

    public enum RefineError: Error, CustomStringConvertible {
        case noInstantSplats, noFrames, imageUnreadable(String), unsupported
        public var description: String {
            switch self {
            case .noInstantSplats: return "Der Scan hat keine Instant-Splats."
            case .noFrames: return "Der Scan hat keine Keyframes."
            case .imageUnreadable(let path): return "Bild nicht lesbar: \(path)"
            case .unsupported: return "Bilder können auf dieser Plattform nicht gelesen werden."
            }
        }
    }

    public static let resultFile = "trained_splats.ply"
    public static let summaryFile = "refinement.json"

    /// Decodes an image file to the given width (height follows the aspect ratio).
    public typealias ImageLoader = @Sendable (URL, Int) throws -> ColorImage

    public let scan: URL
    public var parameters: Parameters
    private let loadImage: ImageLoader

    public init(scan: URL, parameters: Parameters = .init(), loadImage: ImageLoader? = nil) {
        self.scan = scan
        self.parameters = parameters
        self.loadImage = loadImage ?? Self.decode
    }

    /// Trained splats of a scan, if refined before.
    public static func result(in scan: URL) -> URL? {
        let url = scan.appendingPathComponent(resultFile)
        return FileManager.default.fileExists(atPath: url.path) ? url : nil
    }

    /// Keyframes at the working resolution as training views.
    public func views() throws -> [TrainingView] {
        let frames = try ScanDatasetReader.frames(root: scan)
        guard !frames.isEmpty else { throw RefineError.noFrames }
        return try frames.map { frame in
            let image = try loadImage(scan.appendingPathComponent(frame.imagePath), parameters.workingWidth)
            let k = frame.intrinsics.scaled(toWidth: image.width, height: image.height)
            return TrainingView(image: image, camera: RenderCamera(pose: frame.cameraToWorld, intrinsics: k, near: 0.05))
        }
    }

    /// Trains and writes the result. `progress` is called after each chunk of
    /// steps on the calling thread; returning false stops early (the result
    /// so far is still written).
    @discardableResult
    public func run(progress: (Progress) -> Bool = { _ in true }) throws -> Summary {
        let startURL = scan.appendingPathComponent(NerfstudioDatasetWriter.instantSplatsFile)
        guard FileManager.default.fileExists(atPath: startURL.path) else { throw RefineError.noInstantSplats }
        let start = try GaussianPLY.read(contentsOf: startURL)
        let views = try self.views()
        var trainer = try makeTrainer(start: start, views: views)
        let p = parameters
        let clock = ContinuousClock()
        let began = clock.now
        var seconds = 0.0, loss: Float = 0, cancelled = false
        var chunk = 5
        while trainer.step < p.maxSteps && seconds < p.seconds {
            let t0 = clock.now
            loss = try trainer.train(steps: min(chunk, p.maxSteps - trainer.step))
            let dt = Self.seconds(t0.duration(to: clock.now))
            seconds = Self.seconds(began.duration(to: clock.now))
            // About two progress reports per second.
            chunk = max(1, min(50, Int(Double(chunk) * 0.5 / max(dt, 1e-3))))
            let fraction = min(1, max(seconds / p.seconds, Double(trainer.step) / Double(p.maxSteps)))
            if !progress(Progress(step: trainer.step, seconds: seconds, fraction: fraction, loss: loss, backend: trainer.backend)) {
                cancelled = true
                break
            }
        }
        let cloud = try trainer.cloud()
        try GaussianPLY.write(cloud).write(to: scan.appendingPathComponent(Self.resultFile), options: .atomic)
        let summary = Summary(steps: trainer.step, seconds: seconds, backend: trainer.backend, keyframes: views.count,
                              splatsBefore: start.count, splatsAfter: cloud.count, finalLoss: loss,
                              gpuNote: trainer.gpuNote, cancelled: cancelled)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(summary).write(to: scan.appendingPathComponent(Self.summaryFile), options: .atomic)
        return summary
    }

    static func seconds(_ d: Duration) -> Double {
        Double(d.components.seconds) + Double(d.components.attoseconds) / 1e18
    }

    // MARK: Backends

    /// CPU or GPU trainer behind one interface.
    struct Trainer {
        var backend: Backend
        var gpuNote: String?
        var cpu: SplatTrainer?
        #if canImport(Metal)
        var gpu: MetalSplatTrainer?
        #endif

        var step: Int {
            #if canImport(Metal)
            if let gpu { return gpu.step }
            #endif
            return cpu?.step ?? 0
        }

        /// Returns the loss of the last step (CPU) or 0 (GPU, not read back).
        mutating func train(steps: Int) throws -> Float {
            #if canImport(Metal)
            if let gpu {
                try gpu.train(steps: steps)
                return 0
            }
            #endif
            return cpu!.train(steps: steps).loss
        }

        func cloud() throws -> GaussianCloud {
            #if canImport(Metal)
            if let gpu { return gpu.cloud }
            #endif
            return cpu!.cloud
        }
    }

    func makeTrainer(start: GaussianCloud, views: [TrainingView]) throws -> Trainer {
        var note: String? = parameters.useGPU ? nil : "GPU abgeschaltet"
        #if canImport(Metal)
        if parameters.useGPU {
            do {
                let gpu = try MetalSplatTrainer(cloud: start, views: views, parameters: parameters.training)
                let deviation = try Self.selfCheck(gpu, start: start, views: views)
                if deviation < 1e-2 {
                    return Trainer(backend: .metal, gpuNote: nil, cpu: nil, gpu: gpu)
                }
                note = "GPU weicht von der CPU ab (\(deviation))"
            } catch {
                note = "GPU nicht verfügbar: \(error)"
            }
        }
        #else
        if parameters.useGPU { note = "kein Metal" }
        #endif
        return Trainer(backend: .cpu, gpuNote: note, cpu: SplatTrainer(cloud: start, views: views, parameters: parameters.training))
    }

    #if canImport(Metal)
    /// Largest difference between a GPU and a CPU render of one patch.
    static func selfCheck(_ gpu: MetalSplatTrainer, start: GaussianCloud, views: [TrainingView]) throws -> Float {
        let view = views.count / 2
        let k = views[view].camera.intrinsics
        let patch = DifferentiableRasterizer.Patch(x0: max(0, k.width / 2 - 48), y0: max(0, k.height / 2 - 48),
                                                   x1: min(k.width, k.width / 2 + 48), y1: min(k.height, k.height / 2 + 48))
        let rendered = try gpu.render(view: view, patch: patch)
        var normalized = start
        SplatTrainer.normalizeRotations(&normalized)
        let projected = DifferentiableRasterizer.project(normalized, camera: views[view].camera)
        let cpu = DifferentiableRasterizer.forward(projected, camera: views[view].camera, patch: patch)
        return zip(rendered, cpu.image).map { abs($0 - $1) }.max() ?? 0
    }
    #endif

    // MARK: Images

    /// JPEG or PNG via ImageIO, decoded directly at the working width.
    static func decode(_ url: URL, width: Int) throws -> ColorImage {
        #if canImport(ImageIO)
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
              let props = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
              let fullWidth = props[kCGImagePropertyPixelWidth] as? Int,
              let fullHeight = props[kCGImagePropertyPixelHeight] as? Int else {
            throw RefineError.imageUnreadable(url.lastPathComponent)
        }
        let factor = max(1, fullWidth / width)
        let w = fullWidth / factor, h = fullHeight / factor
        let options: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceThumbnailMaxPixelSize: max(w, h),
            kCGImageSourceCreateThumbnailWithTransform: false,
        ]
        guard let image = CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary),
              let space = CGColorSpace(name: CGColorSpace.sRGB) else {
            throw RefineError.imageUnreadable(url.lastPathComponent)
        }
        var bytes = [UInt8](repeating: 0, count: w * h * 4)
        let drawn = bytes.withUnsafeMutableBytes { buffer -> Bool in
            guard let context = CGContext(data: buffer.baseAddress, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
                                          space: space, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { return false }
            context.interpolationQuality = .high
            context.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
            return true
        }
        guard drawn else { throw RefineError.imageUnreadable(url.lastPathComponent) }
        var rgb = [Float](repeating: 0, count: w * h * 3)
        for i in 0..<(w * h) {
            rgb[i * 3] = Float(bytes[i * 4]) / 255
            rgb[i * 3 + 1] = Float(bytes[i * 4 + 1]) / 255
            rgb[i * 3 + 2] = Float(bytes[i * 4 + 2]) / 255
        }
        return ColorImage(width: w, height: h, rgb: rgb)
        #else
        throw RefineError.unsupported
        #endif
    }
}
