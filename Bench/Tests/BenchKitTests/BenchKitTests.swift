import Foundation
import Testing
@testable import BenchKit

func temporaryDirectory() throws -> URL {
    let url = FileManager.default.temporaryDirectory.appendingPathComponent("benchkit-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
    return url
}

@Suite struct MetricsTests {
    /// Fine detail: 1 for the photo itself, less for a softened copy, 0 for detail elsewhere.
    @Test func detailMeasuresSharpness() {
        let w = 64, h = 48
        func image(_ value: (Int, Int) -> Float) -> [Float] {
            var out: [Float] = []
            for y in 0..<h { for x in 0..<w { let v = value(x, y); out += [v, v, v] } }
            return out
        }
        /// Hash without a linear pattern, or a shifted copy would correlate.
        func noise(_ x: Int, _ y: Int, _ seed: Int) -> Float {
            var v = UInt64(x &* 7919 &+ y &* 104_729 &+ seed) &* 0x9E37_79B9_7F4A_7C15
            v = (v ^ (v >> 30)) &* 0xBF58_476D_1CE4_E5B9
            v = (v ^ (v >> 27)) &* 0x94D0_49BB_1331_11EB
            return Float((v ^ (v >> 31)) % 1000) / 1000
        }
        let photo = image { noise($0, $1, 1) }
        let soft = image { x, y in 0.5 * noise(x, y, 1) + 0.25 }
        #expect(abs(SceneBench.detail(photo, photo, width: w, height: h) - 1) < 1e-6)
        #expect(abs(SceneBench.detail(soft, photo, width: w, height: h) - 0.5) < 1e-3)
        #expect(abs(SceneBench.detail(image { noise($0 + 13, $1 + 5, 1) }, photo, width: w, height: h)) < 0.2)
        #expect(abs(SceneBench.detail(image { _, _ in 0.5 }, photo, width: w, height: h)) < 1e-3)
    }

    /// Same formulas as the NumPy reference used to produce the expected values
    /// (direct 11x11 window, zero padding, as in graphdeco-inria/gaussian-splatting).
    static let width = 23
    static let height = 17
    static func base(_ x: Int, _ y: Int, _ c: Int) -> Double {
        0.5 + 0.4 * sin(0.37 * Double(x) + 0.11 * Double(y) + Double(c))
    }
    static let a = RGBImage(width: width, height: height) { x, y, c in Float(base(x, y, c)) }
    static let b = RGBImage(width: width, height: height) { x, y, c in
        Float(min(max(base(x, y, c) + 0.15 * cos(0.21 * Double(x) * Double(c + 1) - 0.17 * Double(y)), 0), 1))
    }

    @Test func ssimMatchesInriaReference() {
        #expect(abs(Metrics.ssim(Self.a, Self.b) - 0.8954829319257499) < 1e-6)
    }

    @Test func psnrMatchesReference() {
        #expect(abs(Metrics.psnr(Self.a, Self.b) - 19.642115825197077) < 1e-4)
    }

    @Test func identicalImages() {
        #expect(Metrics.psnr(Self.a, Self.a) == .infinity)
        #expect(abs(Metrics.ssim(Self.a, Self.a) - 1) < 1e-12)
    }

    @Test func psnrOfConstantOffset() {
        let shifted = RGBImage(width: Self.width, height: Self.height, pixels: Self.a.pixels.map { $0 + 0.1 })
        #expect(abs(Metrics.psnr(Self.a, shifted) - 20) < 1e-4)
    }

    @Test func ssimIsSymmetricAndBounded() {
        let ab = Metrics.ssim(Self.a, Self.b)
        #expect(abs(ab - Metrics.ssim(Self.b, Self.a)) < 1e-12)
        #expect(ab < 1 && ab > -1)
    }

    @Test func gaussianWindowIsNormalized() {
        #expect(abs(Metrics.gaussian.reduce(0, +) - 1) < 1e-12)
        #expect(Metrics.gaussian.count == 11)
    }
}

@Suite struct ImageTests {
    @Test func ppmRoundTrip() throws {
        let image = RGBImage(width: 5, height: 3) { x, y, c in Float((x * 3 + y * 7 + c * 11) % 256) / 255 }
        let decoded = try RGBImage.decodePPM(image.encodePPM(), url: URL(fileURLWithPath: "/x.ppm"))
        #expect(decoded == image)
    }

    @Test func ppmWithComment() throws {
        var data = Data("P6\n# comment\n1 1\n255\n".utf8)
        data.append(contentsOf: [255, 0, 51])
        let image = try RGBImage.decodePPM(data, url: URL(fileURLWithPath: "/x.ppm"))
        #expect(image.pixels == [1, 0, 0.2])
    }

    @Test func truncatedPPMThrows() {
        #expect(throws: ImageLoadError.self) {
            try RGBImage.decodePPM(Data("P6\n2 2\n255\n\u{0}".utf8), url: URL(fileURLWithPath: "/x.ppm"))
        }
    }
}

@Suite struct DatasetTests {
    func writeTransforms(_ root: URL, _ object: [String: Any]) throws {
        try JSONSerialization.data(withJSONObject: object).write(to: root.appendingPathComponent("transforms.json"))
    }

    @Test func everyEighthFrameIsHeldOut() throws {
        let root = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        // Unsorted on purpose: the split must not depend on file order.
        let frames = (0..<20).reversed().map { ["file_path": String(format: "images/%03d.png", $0)] }
        try writeTransforms(root, ["frames": frames])
        let dataset = try BenchDataset.load(root: root)
        #expect(dataset.splitSource == .everyNth)
        #expect(dataset.testFrames.map(\.stem) == ["000", "008", "016"])
    }

    @Test func explicitTestListWins() throws {
        let root = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let frames = (0..<10).map { ["file_path": "images/\($0).png"] }
        try writeTransforms(root, ["frames": frames, "test_filenames": ["./images/3.png", "images/7.png"]])
        let dataset = try BenchDataset.load(root: root)
        #expect(dataset.splitSource == .explicit)
        #expect(dataset.testFrames.map(\.stem) == ["3", "7"])
    }

    @Test func unknownTestFileIsRejected() throws {
        let root = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        try writeTransforms(root, ["frames": [["file_path": "a.png"]], "test_filenames": ["b.png"]])
        #expect(throws: BenchDataset.LoadError.self) { try BenchDataset.load(root: root) }
    }

    @Test func missingTransformsIsReported() throws {
        let root = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        #expect(throws: BenchDataset.LoadError.self) { try BenchDataset.load(root: root) }
    }
}

@Suite struct EvaluationTests {
    @Test func syntheticPipeline() throws {
        let root = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let paths = try SyntheticDataset.write(to: root)
        let dataset = try BenchDataset.load(root: paths.dataset)
        #expect(dataset.testFrames.count == 2)

        let perfect = try Evaluator.evaluate(dataset: dataset, rendersDirectory: paths.renders.appendingPathComponent("perfect"))
        #expect(perfect.meanPSNR == .infinity)
        #expect(perfect.meta?.numSplats == 1000)

        let offset = try Evaluator.evaluate(dataset: dataset, rendersDirectory: paths.renders.appendingPathComponent("offset"))
        let expected = -10 * log10(Double(SyntheticDataset.offset * SyntheticDataset.offset))
        #expect(abs(offset.meanPSNR - expected) < 0.05) // 8-bit quantization

        let blurred = try Evaluator.evaluate(dataset: dataset, rendersDirectory: paths.renders.appendingPathComponent("blurred"))
        #expect(blurred.meanSSIM < offset.meanSSIM)

        let markdown = BenchReport(results: [perfect, offset, blurred]).markdown()
        #expect(markdown.contains("| synthetic | offset |"))
        #expect(markdown.contains("1.00 GB"))
    }

    @Test func missingRenderIsAnError() throws {
        let root = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let paths = try SyntheticDataset.write(to: root)
        let dataset = try BenchDataset.load(root: paths.dataset)
        let empty = root.appendingPathComponent("empty")
        try FileManager.default.createDirectory(at: empty, withIntermediateDirectories: true)
        #expect(throws: EvaluationError.self) { try Evaluator.evaluate(dataset: dataset, rendersDirectory: empty) }
    }

    @Test func sizeMismatchIsAnError() throws {
        let root = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let paths = try SyntheticDataset.write(to: root)
        let dataset = try BenchDataset.load(root: paths.dataset)
        let wrong = root.appendingPathComponent("wrong")
        try FileManager.default.createDirectory(at: wrong, withIntermediateDirectories: true)
        for frame in dataset.testFrames {
            try RGBImage(width: 4, height: 4) { _, _, _ in 0 }.encodePPM()
                .write(to: wrong.appendingPathComponent("\(frame.stem).ppm"))
        }
        #expect(throws: EvaluationError.self) { try Evaluator.evaluate(dataset: dataset, rendersDirectory: wrong) }
    }

    @Test func reportJSONRoundTrips() throws {
        let report = BenchReport(results: [])
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        let decoded = try decoder.decode(BenchReport.self, from: report.json())
        #expect(decoded.platform == report.platform)
    }
}

@Suite struct ViewerTimingTests {
    @Test func smallRunHasAllSteps() throws {
        let timing = try ViewerTiming.measure(splats: 2000, width: 320, height: 240, repeats: 1)
        #expect(timing.splats == 2000)
        #expect(timing.rows.count == 6)
        #expect(timing.rows.allSatisfy { $0.milliseconds >= 0 })
    }
}
