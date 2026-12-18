// livesplat-bench: quality, time and memory of splat reconstructions on
// held-out images. See Bench/README.md for the protocol.

import BenchKit
import Foundation
import LiveSplatCore

let usage = """
usage:
  livesplat-bench eval --dataset <dir> --renders <method-dir> [--holdout-every 8] [--out <dir>]
  livesplat-bench run [--data Bench/data] [--renders Bench/results/raw] [--holdout-every 8] [--out <dir>]
  livesplat-bench selftest
  livesplat-bench inspect --dataset <scan-dir>
  livesplat-bench overlay --dataset <scan-dir> --frame <n> --out <file.png>
  livesplat-bench viewer [--splats 1000000] [--file <splats.ply|.spz>]

eval      one method on one dataset
run       every method folder <renders>/<dataset>/<method> for every dataset in <data>
selftest  synthetic dataset, checks the pipeline end to end
inspect   checks a scan from the capture app (completeness, spacing, blur)
overlay   LiDAR depth over the color image of one keyframe (registration check)
viewer    CPU reference times of the viewer: loading, projection, radix sort, tiles
"""

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data("error: \(message)\n".utf8))
    exit(1)
}

func parseOptions(_ arguments: ArraySlice<String>) -> [String: String] {
    var options: [String: String] = [:]
    var rest = arguments
    while let key = rest.popFirst() {
        guard key.hasPrefix("--"), let value = rest.popFirst() else { fail("bad arguments\n\(usage)") }
        options[String(key.dropFirst(2))] = value
    }
    return options
}

func directory(_ path: String) -> URL {
    URL(fileURLWithPath: path, isDirectory: true).standardizedFileURL
}

func subdirectories(of url: URL) -> [URL] {
    let entries = (try? FileManager.default.contentsOfDirectory(at: url, includingPropertiesForKeys: [.isDirectoryKey])) ?? []
    return entries
        .filter { (try? $0.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true }
        .filter { !$0.lastPathComponent.hasPrefix(".") }
        .sorted { $0.lastPathComponent < $1.lastPathComponent }
}

func publish(_ report: BenchReport, out: String?) throws {
    print(report.markdown())
    print("")
    print("Messplatz: \(report.platform); Spitzenspeicher Benchmark: \(report.benchPeakMemoryBytes.map { String(format: "%.0f MB", Double($0) / 1_048_576) } ?? "–")")
    guard let out else { return }
    let dir = directory(out)
    try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    let formatter = DateFormatter()
    formatter.dateFormat = "yyyy-MM-dd-HHmmss"
    let stem = formatter.string(from: report.date)
    try report.json().write(to: dir.appendingPathComponent("\(stem).json"))
    try Data((report.markdown() + "\n").utf8).write(to: dir.appendingPathComponent("\(stem).md"))
    print("written: \(dir.appendingPathComponent(stem).path).{json,md}")
}

let arguments = CommandLine.arguments.dropFirst()
guard let command = arguments.first else { fail(usage) }
let options = parseOptions(arguments.dropFirst())
let holdoutEvery = Int(options["holdout-every"] ?? "") ?? BenchDataset.defaultHoldoutEvery

do {
    switch command {
    case "eval":
        guard let datasetPath = options["dataset"], let rendersPath = options["renders"] else { fail(usage) }
        let dataset = try BenchDataset.load(root: directory(datasetPath), holdoutEvery: holdoutEvery)
        let result = try Evaluator.evaluate(dataset: dataset, rendersDirectory: directory(rendersPath))
        try publish(BenchReport(results: [result]), out: options["out"])

    case "run":
        let dataRoot = directory(options["data"] ?? "Bench/data")
        let rendersRoot = directory(options["renders"] ?? "Bench/results/raw")
        let datasetDirs = subdirectories(of: dataRoot)
        guard !datasetDirs.isEmpty else { fail("no datasets in \(dataRoot.path)") }
        var results: [MethodResult] = []
        var missing: [String] = []
        for datasetDir in datasetDirs {
            let dataset = try BenchDataset.load(root: datasetDir, holdoutEvery: holdoutEvery)
            let methods = subdirectories(of: rendersRoot.appendingPathComponent(dataset.name))
            if methods.isEmpty { missing.append(dataset.name) }
            for methodDir in methods {
                results.append(try Evaluator.evaluate(dataset: dataset, rendersDirectory: methodDir))
            }
        }
        if !missing.isEmpty {
            FileHandle.standardError.write(Data("warning: no renders for \(missing.joined(separator: ", "))\n".utf8))
        }
        guard !results.isEmpty else { fail("no method renders found under \(rendersRoot.path)") }
        try publish(BenchReport(results: results), out: options["out"])

    case "selftest":
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("livesplat-selftest-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let paths = try SyntheticDataset.write(to: root)
        let dataset = try BenchDataset.load(root: paths.dataset)
        let results = try subdirectories(of: paths.renders).map {
            try Evaluator.evaluate(dataset: dataset, rendersDirectory: $0)
        }
        try publish(BenchReport(results: results), out: nil)
        let expectedOffsetPSNR = -10 * log10(Double(SyntheticDataset.offset) * Double(SyntheticDataset.offset))
        let perfect = results.first { $0.method == "perfect" }
        let offset = results.first { $0.method == "offset" }
        guard let perfect, perfect.meanPSNR.isInfinite, abs(perfect.meanSSIM - 1) < 1e-9,
              let offset, abs(offset.meanPSNR - expectedOffsetPSNR) < 0.05 else {
            fail("self test failed")
        }
        print("self test passed (offset PSNR \(String(format: "%.2f", offset.meanPSNR)) dB, expected \(String(format: "%.2f", expectedOffsetPSNR)) dB)")

    case "inspect":
        guard let path = options["dataset"] else { fail(usage) }
        let report = try CaptureInspection.inspect(directory(path))
        print(report.text())
        if !report.problems.isEmpty { exit(2) }

    case "overlay":
        guard let path = options["dataset"], let frameText = options["frame"], let index = Int(frameText),
              let out = options["out"] else { fail(usage) }
        let root = directory(path)
        let name = String(format: "frame_%05d", index)
        let images = try FileManager.default.contentsOfDirectory(atPath: root.appendingPathComponent("images").path)
        guard let imageFile = images.first(where: { $0.hasPrefix(name + ".") }) else { fail("no image \(name) in \(root.path)/images") }
        let image = try RGBImage.load(contentsOf: root.appendingPathComponent("images/\(imageFile)"))
        let depth = try StoredPNGReader.gray16(Data(contentsOf: root.appendingPathComponent("depth/\(name).png")))
        let pixels = DepthOverlay.render(image: image, depthMillimeters: depth)
        try PNGEncoder.rgb8(width: image.width, height: image.height, pixels: pixels).write(to: URL(fileURLWithPath: out))
        print("written: \(out)")

    case "viewer":
        let splats = Int(options["splats"] ?? "") ?? 1_000_000
        let timing = try ViewerTiming.measure(splats: splats, file: options["file"].map { URL(fileURLWithPath: $0) })
        print(timing.markdown(platform: BenchReport.currentPlatform()))

    default:
        fail(usage)
    }
} catch {
    fail("\(error)")
}
