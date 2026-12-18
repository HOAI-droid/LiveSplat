// Compares the renders of one method with the held-out images of a dataset.
//
// Layout of a method directory (see Bench/README.md):
//   <method>/<stem of test image>.png   one render per held-out image
//   <method>/meta.json                  optional: time, memory, splat count

import Foundation
import LiveSplatCore

/// Information a method reports about its own run. All fields optional.
public struct MethodMeta: Codable, Hashable, Sendable {
    public var method: String?
    public var device: String?
    public var iterations: Int?
    public var trainSeconds: Double?
    public var peakMemoryBytes: UInt64?
    public var numSplats: Int?
    public var notes: String?

    enum CodingKeys: String, CodingKey {
        case method, device, iterations, notes
        case trainSeconds = "train_seconds"
        case peakMemoryBytes = "peak_memory_bytes"
        case numSplats = "num_splats"
    }

    public init(method: String? = nil, device: String? = nil, iterations: Int? = nil, trainSeconds: Double? = nil, peakMemoryBytes: UInt64? = nil, numSplats: Int? = nil, notes: String? = nil) {
        self.method = method
        self.device = device
        self.iterations = iterations
        self.trainSeconds = trainSeconds
        self.peakMemoryBytes = peakMemoryBytes
        self.numSplats = numSplats
        self.notes = notes
    }
}

public struct ImageScore: Codable, Hashable, Sendable {
    public var image: String
    public var psnr: Double
    public var ssim: Double
}

public struct MethodResult: Codable, Sendable {
    public var dataset: String
    public var method: String
    public var splitSource: BenchDataset.SplitSource
    public var images: [ImageScore]
    public var meanPSNR: Double
    public var meanSSIM: Double
    public var meta: MethodMeta?
    /// Wall clock time of this evaluation (not of the training).
    public var evaluationSeconds: Double
}

public enum EvaluationError: Error, CustomStringConvertible {
    case missingRender(dataset: String, method: String, stem: String)
    case sizeMismatch(image: String, expected: (Int, Int), got: (Int, Int))

    public var description: String {
        switch self {
        case .missingRender(let dataset, let method, let stem):
            return "\(dataset)/\(method): no render for held-out image '\(stem)'"
        case .sizeMismatch(let image, let expected, let got):
            return "\(image): render is \(got.0)x\(got.1), ground truth is \(expected.0)x\(expected.1)"
        }
    }
}

public enum Evaluator {
    public static func evaluate(dataset: BenchDataset, rendersDirectory: URL, methodName: String? = nil) throws -> MethodResult {
        let clock = ContinuousClock()
        let start = clock.now
        let method = methodName ?? rendersDirectory.lastPathComponent

        var meta: MethodMeta?
        let metaURL = rendersDirectory.appendingPathComponent("meta.json")
        if FileManager.default.fileExists(atPath: metaURL.path) {
            meta = try JSONDecoder().decode(MethodMeta.self, from: Data(contentsOf: metaURL))
        }

        var scores: [ImageScore] = []
        for frame in dataset.testFrames {
            guard let renderURL = findRender(stem: frame.stem, in: rendersDirectory) else {
                throw EvaluationError.missingRender(dataset: dataset.name, method: method, stem: frame.stem)
            }
            let truth = try RGBImage.load(contentsOf: frame.url)
            let render = try RGBImage.load(contentsOf: renderURL)
            guard truth.width == render.width, truth.height == render.height else {
                throw EvaluationError.sizeMismatch(image: frame.filePath, expected: (truth.width, truth.height), got: (render.width, render.height))
            }
            scores.append(ImageScore(image: frame.filePath, psnr: Metrics.psnr(render, truth), ssim: Metrics.ssim(render, truth)))
        }
        let count = Double(scores.count)
        let elapsed = clock.now - start
        return MethodResult(
            dataset: dataset.name,
            method: meta?.method ?? method,
            splitSource: dataset.splitSource,
            images: scores,
            meanPSNR: scores.map(\.psnr).reduce(0, +) / count,
            meanSSIM: scores.map(\.ssim).reduce(0, +) / count,
            meta: meta,
            evaluationSeconds: Double(elapsed.components.seconds) + Double(elapsed.components.attoseconds) * 1e-18
        )
    }

    static func findRender(stem: String, in directory: URL) -> URL? {
        for ext in RGBImage.supportedExtensions {
            let url = directory.appendingPathComponent(stem).appendingPathExtension(ext)
            if FileManager.default.fileExists(atPath: url.path) { return url }
        }
        return nil
    }
}
