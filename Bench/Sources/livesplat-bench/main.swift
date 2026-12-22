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
  livesplat-bench instant [--dataset <scan-dir>] [--frames 120] [--holdout-every 8]
                          [--sigma 0.65] [--opacity 0.95] [--min-tile 2] [--lift 0] [--out <file.ply>] [--preview <file.png>]
  livesplat-bench train [--dataset <scan-dir>] [--frames 120] [--steps 1000] [--seconds <s>] [--eval-every 100]
                        [--eval-views <n>] [--patches 16] [--patch-size 64] [--flatness 0] [--threads <n>]
                        [--compare full] [--color-passes 0] [--error-sampling 0] [--coarse-steps 0] [--coarse-factor 2]
                        [--pose-noise <m>] [--angle-noise <deg>] [--exposure-noise <log>] [--optimize poses,exposure]
                        [--pose-lr 0.0001] [--exposure-lr 0.001] [--correction-warmup 500]
                        [--out <file.ply>]
  livesplat-bench colors [--dataset <scan-dir>] [--passes 5] [--omega 1] [--adam-lr 0.025] [--eval-views <n>]
  livesplat-bench chunks [--size 1]
  livesplat-bench live [--rate 4] [--shares 0.4] [--threads 2] [--colors 0,1]
  livesplat-bench pick [--picks 200] [--padding <n>]
  livesplat-bench align --dataset <scan-dir>
  livesplat-bench refine --dataset <scan-dir> [--seconds 300 | --steps <n>] [--width 960] [--splats <n>] [--align 0]
                         [--holdout 8] [--eval-width 480] [--preview <file.png>] [--view <n>] [--set name=value,...]
  livesplat-bench export [--file <splats.ply|.spz|.glb>] [--splats <n>] [--budget <n>] [--out <dir>]

eval      one method on one dataset
run       every method folder <renders>/<dataset>/<method> for every dataset in <data>
selftest  synthetic dataset, checks the pipeline end to end
inspect   checks a scan from the capture app (completeness, spacing, blur)
overlay   LiDAR depth over the color image of one keyframe (registration check)
viewer    CPU reference times of the viewer: loading, projection, radix sort, tiles
instant   instant splats (M3): time to first splats, time per keyframe, held-out PSNR;
          synthetic room without --dataset, a capture app scan with it (macOS)
train     trainer (M4) from the instant splats: held-out PSNR/SSIM against steps and time;
          --patches 0 trains on one full image per step, --compare full adds that run
colors    color solver (T3, M5) against Adam on the base color, geometry fixed
live      live training during a simulated scan (M6): keyframes at --rate per second,
          training with each share of the time in --shares (comma separated), against none
pick      measuring tool (M8): surface hits on the synthetic room against the true distance;
          --padding adds n splats behind the walls for timing at scene size
align     camera poses from image features and LiDAR depth (E63), written to the scan's transforms.json
          (ARKit's kept as arkit_transform_matrix), e.g. before training with Brush
refine    what the app does after a scan: align, start splats, training on the GPU (macOS); result in
          <scan>/trained_splats.ply; --holdout n keeps every n-th keyframe out and judges on it
export    export (M8): alignment, thinning, time and size per format; instant splats of the
          synthetic room without --file, random splats with --splats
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

    case "instant":
        let count = Int(options["frames"] ?? "")
        var frames: [InstantBench.Frame]
        let source: String
        if let path = options["dataset"] {
            frames = try InstantBench.loadScan(directory(path), limit: count, maxWidth: 480)
            source = directory(path).lastPathComponent
        } else {
            let mixed = options["edges"] == "mixed"
            // Mixed LiDAR edges need silhouettes: the room gets a cabinet.
            let exact = SyntheticRoom.frames(count: count ?? 120, cabinet: mixed || options["cabinet"] == "1")
            frames = mixed ? SyntheticRoom.mixEdges(exact) : exact
            source = "synthetischer Raum (\(frames.count) Bilder\(mixed ? ", Schrank, LiDAR-Kanten gemischt" : options["cabinet"] == "1" ? ", Schrank" : ""))"
        }
        // --drift <mm>: ARKit-like drift per keyframe on the synthetic room (plus 0.05° yaw per mm).
        let truthPoses = frames.map(\.pose)
        if let mm = options["drift"].flatMap(Float.init), mm > 0 {
            var drift = Pose.identity
            for i in frames.indices.dropFirst() {
                drift = Pose(axis: [0, 1, 0], angle: 0.05 * mm * .pi / 180, translation: [mm * 0.001, 0, mm * 0.0005]) * drift
                frames[i].pose = drift * frames[i].pose
            }
        }
        // --refine-poses 1: loop closure on the LiDAR depth before setting splats (E61).
        var poseParameters = PoseRefiner.Parameters()
        if let v = options["odo-cm"].flatMap(Float.init) { poseParameters.odometrySigma.meters = v / 100 }
        if let v = options["odo-deg"].flatMap(Float.init) { poseParameters.odometrySigma.radians = v * .pi / 180 }
        if let v = options["loop-gate"].flatMap(Float.init) { poseParameters.outlierGate = v }
        if let v = options["robust"].flatMap(Float.init) { poseParameters.robustScale = v > 0 ? v : nil }
        let poseInputs = frames.map {
            PoseRefiner.Input(depth: $0.depth, confidence: $0.confidence, intrinsics: $0.intrinsics, cameraToWorld: $0.pose)
        }
        if options["pose-sweep"] == "1" {
            // Settings side by side, judged by the pose check (depth agreement of revisits and neighbors).
            print("| Nachbar σ | Gate | robust | Schleifen | verworfen | Nachbarn Median / Max | Wiederbesuche Median / Max | über 3 cm |")
            print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
            for (cm, deg) in [(Float(0.5), Float(0.17)), (1, 0.5), (2, 1)] {
                for gate in [Float(3), 5, 10] {
                    for robust in [Float(0), 2] {
                        var q = poseParameters
                        q.odometrySigma = (cm / 100, deg * .pi / 180)
                        q.outlierGate = gate
                        q.robustScale = robust > 0 ? robust : nil
                        let r = PoseRefiner(parameters: q).refine(poseInputs)
                        var moved = frames
                        for i in moved.indices { moved[i].pose = r.poses[i] }
                        let check = PoseConsistency.check(moved)
                        func med(_ a: [Float]) -> Float { a.isEmpty ? 0 : a.sorted()[a.count / 2] }
                        let c = check.consecutive.map(\.median), v = check.revisits.map(\.median)
                        print(String(format: "| %.1f cm / %.2f° | %.0f | %@ | %d | %d | %.1f / %.1f cm | %.1f / %.1f cm | %d von %d |",
                                     cm, deg, gate, robust > 0 ? "an" : "aus", r.loops.count, r.rejected,
                                     med(c) * 100, (c.max() ?? 0) * 100, med(v) * 100, (v.max() ?? 0) * 100,
                                     v.filter { $0 > 0.03 }.count, v.count))
                    }
                }
            }
            print("")
        }
        if options["pose-sweep"] == "2" {
            // Fewer settings, judged by held-out PSNR of the instant splats (independent of the loops themselves).
            print("| Einstellung | Schleifen | verworfen | Wiederbesuche Median / Max | PSNR | Freiraum gesenkt |")
            print("| --- | ---: | ---: | ---: | ---: | ---: |")
            let settings: [(String, Float, Float, Float, Float)?] = [nil, ("0,5 cm / 0,17°, Gate 3, robust", 0.5, 0.17, 3, 2),
                ("0,5 cm / 0,17°, Gate 10, robust", 0.5, 0.17, 10, 2), ("1 cm / 0,5°, Gate 5, robust", 1, 0.5, 5, 2),
                ("1 cm / 0,5°, Gate 10, robust", 1, 0.5, 10, 2), ("2 cm / 1°, Gate 3, ohne", 2, 1, 3, 0)]
            for setting in settings {
                var moved = frames
                var loops = "–", rejected = "–"
                if let (_, cm, deg, gate, robust) = setting {
                    var q = poseParameters
                    q.odometrySigma = (cm / 100, deg * .pi / 180)
                    q.outlierGate = gate
                    q.robustScale = robust > 0 ? robust : nil
                    let r = PoseRefiner(parameters: q).refine(poseInputs)
                    for i in moved.indices { moved[i].pose = r.poses[i] }
                    loops = "\(r.loops.count)"
                    rejected = "\(r.rejected)"
                }
                let v = PoseConsistency.check(moved).revisits.map(\.median).sorted()
                let (res, _) = InstantBench.run(frames: moved, source: "", holdoutEvery: holdoutEvery,
                                                edgeFilter: options["edge-filter"] == "0" ? nil : DepthEdgeFilter())
                print(String(format: "| %@ | %@ | %@ | %.1f / %.1f cm | %.2f dB | %d |", setting?.0 ?? "ARKit, ohne Korrektur", loops, rejected,
                             (v.isEmpty ? 0 : v[v.count / 2]) * 100, (v.last ?? 0) * 100, res.psnr ?? 0, res.carved))
            }
            print("")
        }
        if options["refine-poses"] == "1" {
            let refined = PoseRefiner(parameters: poseParameters).refine(poseInputs)
            func meanError(_ poses: [Pose]) -> Float { zip(poses, truthPoses).map { $0.distance(to: $1) }.reduce(0, +) / Float(poses.count) }
            let before = meanError(frames.map(\.pose))
            for i in frames.indices { frames[i].pose = refined.poses[i] }
            print(String(format: "Posen-Korrektur: %d von %d Schleifen angenommen, %d verworfen, Kamera verschoben max %.1f cm / Median %.1f cm, %.1f s",
                         refined.loops.count, refined.candidates, refined.rejected, refined.maxShift * 100, refined.medianShift * 100, refined.seconds))
            if options["dataset"] == nil {
                print(String(format: "Posenfehler gegen Wahrheit: vorher %.2f cm, nachher %.2f cm", before * 100, meanError(frames.map(\.pose)) * 100))
            }
            print("")
        }
        // Edge filter on by default, as in the app (E59); --edge-filter 0 turns it off.
        var edgeParameters = DepthEdgeFilter.Parameters()
        if let v = options["edge-share"].flatMap(Float.init) { edgeParameters.flyingShare = v }
        if let v = options["edge-confidence"].flatMap(UInt8.init) { edgeParameters.minEdgeConfidence = v }
        if let v = options["edge-jump"].flatMap(Float.init) { edgeParameters.jumpRelative = v }
        let edgeFilter: DepthEdgeFilter? = options["edge-filter"] == "0" ? nil : DepthEdgeFilter(parameters: edgeParameters)
        var parameters = InstantSplatter.Parameters()
        if let v = options["sigma"].flatMap(Float.init) { parameters.sigmaFactor = v }
        if let v = options["opacity"].flatMap(Float.init) { parameters.initialOpacity = v }
        if let v = options["min-tile"].flatMap(Int.init) { parameters.minTile = v }
        if let v = options["lift"].flatMap(Float.init) { parameters.detailLift = v }
        let (result, cloud) = InstantBench.run(frames: frames, source: source, holdoutEvery: holdoutEvery, parameters: parameters,
                                               edgeFilter: edgeFilter)
        print(result.markdown(platform: BenchReport.currentPlatform()))
        if options["dataset"] != nil {
            // Per held-out view, worst first, and whether poses agree with depth.
            print("\nZurückgehaltene Ansichten (schlechteste zuerst):")
            for v in result.views.sorted(by: { $0.psnr < $1.psnr }) {
                print(String(format: "- Keyframe %d: %.2f dB, Abdeckung %.1f %%", v.index, v.psnr, v.coverage * 100))
            }
            print("")
            print(PoseConsistency.check(frames).markdown())
        }
        if options["dataset"] == nil {
            let cabinet = options["edges"] == "mixed" || options["cabinet"] == "1"
            print("Splats mehr als 3 cm neben einer Fläche: \(SyntheticRoom.offSurface(cloud, cabinet: cabinet))")
        }
        print("Kantenfilter: \(edgeFilter == nil ? "aus" : "an")")
        print(String(format: "Parameter: sigma %.2f, Deckkraft %.2f, kleinste Kachel %d px, Anhebung %.4f",
                     parameters.sigmaFactor, parameters.initialOpacity, parameters.minTile, parameters.detailLift))
        if let out = options["out"] {
            try GaussianPLY.write(cloud).write(to: URL(fileURLWithPath: out))
            print("written: \(out)")
        }
        if let preview = options["preview"] {
            // First held-out view: camera image left, instant splats right.
            let frame = frames[holdoutEvery - 1]
            let color = frame.color.downsampled(by: max(1, frame.color.width / 480))
            let k = frame.intrinsics.scaled(toWidth: color.width, height: color.height)
            let render = CPURasterizer.render(cloud, camera: RenderCamera(pose: frame.pose, intrinsics: k, near: 0.05))
            var pixels = [UInt8](repeating: 255, count: (color.width * 2 + 8) * color.height * 3)
            for y in 0..<color.height {
                for x in 0..<color.width {
                    for c in 0..<3 {
                        let o = (y * color.width + x) * 3 + c
                        pixels[(y * (color.width * 2 + 8) + x) * 3 + c] = UInt8(min(max(color.rgb[o], 0), 1) * 255)
                        pixels[(y * (color.width * 2 + 8) + color.width + 8 + x) * 3 + c] = UInt8(min(max(render.pixels[o], 0), 1) * 255)
                    }
                }
            }
            try PNGEncoder.rgb8(width: color.width * 2 + 8, height: color.height, pixels: pixels).write(to: URL(fileURLWithPath: preview))
            print("written: \(preview)")
        }

    case "train":
        let count = Int(options["frames"] ?? "")
        // Working width of instant splats and training (E60), and the width
        // the held-out views are judged at (default: the working width).
        let width = Int(options["width"] ?? "") ?? 480
        let evalWidth = Int(options["eval-width"] ?? "") ?? width
        let truth: [InstantBench.Frame]
        if let path = options["dataset"] {
            truth = try InstantBench.loadScan(directory(path), limit: count, maxWidth: max(width, evalWidth))
        } else {
            let w = max(width, evalWidth)
            truth = SyntheticRoom.frames(count: count ?? 120, colorWidth: w, colorHeight: w * 3 / 4)
        }
        var noise = TrainBench.Noise()
        if let v = options["pose-noise"].flatMap(Float.init) { noise.translation = v }
        if let v = options["angle-noise"].flatMap(Float.init) { noise.angleDegrees = v }
        if let v = options["exposure-noise"].flatMap(Float.init) { noise.exposure = v }
        let frames = TrainBench.perturb(truth, holdoutEvery: holdoutEvery, noise: noise)
        var instantParameters = InstantSplatter.Parameters()
        if let v = options["max-tile"].flatMap(Int.init) { instantParameters.maxTile = v }
        if let v = options["min-tile"].flatMap(Int.init) { instantParameters.minTile = v }
        var (instant, start) = InstantBench.run(frames: frames, source: "", holdoutEvery: holdoutEvery, workingWidth: width,
                                                parameters: instantParameters, edgeFilter: DepthEdgeFilter())
        var views = TrainBench.views(frames: frames, holdoutEvery: holdoutEvery, workingWidth: width)
        if evalWidth != width {
            views.heldOut = TrainBench.views(frames: frames, holdoutEvery: holdoutEvery, workingWidth: evalWidth).heldOut
            instant.psnr = TrainBench.evaluate(start, on: views.heldOut).psnr
        }
        print(String(format: "Start: %d Instant-Splats, %.2f dB (Arbeitsbreite %d px, Bewertung %d px)",
                     start.count, instant.psnr ?? 0, width, evalWidth))
        if let passes = options["color-passes"].flatMap(Int.init), passes > 0 {
            var p = ColorSolver.Parameters()
            p.passes = passes
            let begin = ContinuousClock.now
            ColorSolver.solve(&start, views: views.training, parameters: p)
            let seconds = InstantBench.milliseconds(begin.duration(to: .now)) / 1000
            instant.psnr = TrainBench.evaluate(start, on: views.heldOut).psnr
            print(String(format: "Farb-Löser: %d Durchgänge, %.1f s, danach %.2f dB", passes, seconds, instant.psnr ?? 0))
        }
        var parameters = SplatTrainer.Parameters()
        if let v = options["patches"].flatMap(Int.init) { parameters.patchesPerStep = v }
        if let v = options["patch-size"].flatMap(Int.init) { parameters.patchSize = v }
        if let v = options["flatness"].flatMap(Float.init) { parameters.flatness = v }
        if let v = options["error-sampling"].flatMap(Float.init) { parameters.errorSampling = v }
        if let v = options["coarse-steps"].flatMap(Int.init) { parameters.coarseSteps = v }
        if let v = options["coarse-factor"].flatMap(Int.init) { parameters.coarseFactor = v }
        if let v = options["optimize"] {
            parameters.optimizePoses = v.contains("poses")
            parameters.optimizeExposure = v.contains("exposure")
        }
        if let v = options["pose-lr"].flatMap(Float.init) { parameters.poseRotation = v; parameters.poseTranslation = v }
        if let v = options["exposure-lr"].flatMap(Float.init) { parameters.exposure = v }
        if let v = options["correction-warmup"].flatMap(Int.init) { parameters.correctionWarmup = v }
        if let v = options["threads"].flatMap(Int.init) { parameters.threads = v }
        if let v = options["luma"].flatMap(Float.init) { parameters.lumaWeight = v }
        if let v = options["densify-every"].flatMap(Int.init) { parameters.densifyEvery = v }
        if let v = options["densify-error"].flatMap(Float.init) { parameters.densifyError = v }
        if let v = options["densify-max"].flatMap(Int.init) { parameters.densifyMax = v }
        if let v = options["freeze-after"].flatMap(Int.init) { parameters.freezeAfter = v }
        if let v = options["freeze-ratio"].flatMap(Float.init) { parameters.freezeRatio = v }
        let steps = Int(options["steps"] ?? "") ?? 1000
        let seconds = Double(options["seconds"] ?? "") ?? .infinity
        let evalEvery = Int(options["eval-every"] ?? "") ?? 100
        let evalViews = options["eval-views"].flatMap(Int.init)
        var runs: [(String, SplatTrainer.Parameters)] = [(parameters.patchesPerStep == 0 ? "Vollbilder" : "Kachel-Batches (T5)", parameters)]
        if options["compare"] == "full" && parameters.patchesPerStep > 0 {
            var full = parameters
            full.patchesPerStep = 0
            runs.append(("Vollbilder (3DGS)", full))
        }
        var results: [TrainBench.Result] = []
        for (label, p) in runs {
            let r = TrainBench.run(start: start, views: views, parameters: p, label: label, steps: steps,
                                   seconds: seconds, evalEvery: evalEvery, evalViews: evalViews)
            results.append(r)
            print(TrainBench.markdown([r], platform: BenchReport.currentPlatform()))
            if !noise.isZero {
                let before = TrainBench.poseError(views: views.training, corrections: nil, truth: truth, holdoutEvery: holdoutEvery)
                let after = TrainBench.poseError(views: views.training, corrections: r.corrections, truth: truth, holdoutEvery: holdoutEvery)
                print(String(format: "Posenfehler Training: vorher %.2f cm / %.3f°, nachher %.2f cm / %.3f°",
                             before.centimeters, before.degrees, after.centimeters, after.degrees))
            }
            print("")
        }
        if let out = options["out"] {
            try GaussianPLY.write(results[0].cloud).write(to: URL(fileURLWithPath: out))
            print("written: \(out)")
        }

    case "align":
        // Pose alignment on image features (E63), written to the scan's transforms.json.
        guard let path = options["dataset"] else { fail("align needs --dataset <scan-dir>") }
        var p = ScanReconstructor.Parameters()
        if let v = options["motion-sigma"].flatMap(Double.init) { p.aligner.motionSigma = v }
        if let v = options["intrinsics"] { p.aligner.refineIntrinsics = v != "0" }
        guard let r = try ScanReconstructor(scan: directory(path), parameters: p).align() else { fail("too few matches") }
        print(String(format: "Bildabgleich: %d Bildpaare, %d Punkte, %d Beobachtungen, %d von %d Bildern gebunden", r.pairs, r.tracks, r.observations, r.constrained, r.poses.count))
        print(String(format: "Reprojektionsfehler (Median, 960 px): ARKit %.2f px, danach %.2f px", r.pixelsBefore, r.pixelsAfter))
        print(String(format: "Kamera verschoben: Median %.1f cm, max %.1f cm; Brennweite × %.4f, Verzeichnung %.4f; %.1f s",
                     r.medianShift * 100, r.maxShift * 100, r.focalScale, r.radial, r.seconds))

    case "refine":
        // What the app does after a scan: align, place start splats, train on the GPU.
        guard let path = options["dataset"] else { fail("refine needs --dataset <scan-dir>") }
        var p = ScanReconstructor.Parameters()
        p.seconds = Double(options["seconds"] ?? "") ?? 300
        if let v = options["steps"].flatMap(Int.init) { p.maxSteps = v; if options["seconds"] == nil { p.seconds = 1e9 } }
        p.workingWidth = options["width"].flatMap(Int.init)
        p.align = options["align"] != "0"
        if let v = options["place-width"].flatMap(Int.init) { p.placementWidth = v }
        p.maxSplats = options["splats"].flatMap(Int.init)
        p.holdoutEvery = Int(options["holdout"] ?? "") ?? 0
        #if canImport(Metal)
        try tune(&p.training, options)
        #endif
        let reconstructor = ScanReconstructor(scan: directory(path), parameters: p)
        var lastPrint = -100.0, lastPhase: ScanReconstructor.Phase?
        let every = Double(options["print-every"] ?? "") ?? 15
        let summary = try reconstructor.run { q in
            if q.phase != lastPhase || (q.phase == .training && q.seconds - lastPrint >= every) {
                lastPhase = q.phase
                lastPrint = q.seconds
                let memory = MemoryFootprint.sample().map { Double($0.currentBytes) / 1_048_576 } ?? 0
                switch q.phase {
                case .aligning: print("Kamerapositionen aus den Bildern bestimmen …")
                case .placing: print("Start-Splats setzen …")
                case .training: print(String(format: "Training %3.0f %%: Schritt %d, %.0f s, %d Splats, %.2f dB, Speicher %.0f MB",
                                             q.fraction * 100, q.step, q.seconds, q.splats, q.psnr ?? 0, memory))
                }
                fflush(nil)
            }
            return true
        }
        print("")
        print("| Berechnung | Wert |\n| --- | ---: |")
        if let a = summary.pixelsBefore, let b = summary.pixelsAfter, let m = summary.maxShift {
            print(String(format: "| Bildabgleich | %.2f → %.2f px, Kamera bis %.1f cm verschoben (%.0f s) |", a, b, m * 100, summary.alignSeconds ?? 0))
        }
        print(String(format: "| Schritte / Zeit | %d / %.0f s (%.1f je s) |", summary.steps, summary.seconds, Double(summary.steps) / max(summary.seconds, 0.01)))
        print("| Keyframes, Breite | \(summary.keyframes), \(summary.width) px |")
        print("| Splats vorher / nachher | \(summary.splatsBefore) / \(summary.splatsAfter) |")
        print("| Spitzenspeicher | \(MemoryFootprint.sample().map { String(format: "%.0f MB", Double($0.peakBytes) / 1_048_576) } ?? "–") |")
        let result = directory(path).appendingPathComponent(ScanReconstructor.resultFile)
        let trained = try GaussianPLY.read(contentsOf: result)
        let all = try ScanDatasetReader.frames(root: directory(path))
        let evalWidth = Int(options["eval-width"] ?? "") ?? 480
        if options["eval"] != "0" {
            let h = p.holdoutEvery
            let held = h > 1 ? all.enumerated().filter { $0.offset % h == h / 2 }.map(\.element) : []
            let seen = stride(from: 0, to: all.count, by: max(1, all.count / 16)).filter { h <= 1 || $0 % h != h / 2 }.map { all[$0] }
            for (name, frames) in [("nie gesehene Bilder", held), ("Trainingsbilder", seen)] where !frames.isEmpty {
                let s = try SceneBench.score(trained, frames: frames, reconstructor: reconstructor, width: evalWidth)
                print(String(format: "| PSNR / SSIM, %@ (%d, %d px) | %.2f dB / %.3f, schlechtestes %.2f dB |", name, s.views, evalWidth, s.psnr, s.ssim, s.worst))
            }
        }
        print("written: \(result.path)")
        if let preview = options["preview"] {
            // Photos above, renders below; --view n shows one keyframe in full width.
            var picks: [ScanFrameInfo] = []
            if let n = options["view"].flatMap(Int.init) { picks = [all[min(n, all.count - 1)]] } else {
                for q in [1, 3, 5, 7] { picks.append(all[q * all.count / 8]) }
            }
            try SceneBench.sheet([trained], frames: picks, reconstructor: reconstructor, width: 960).write(to: URL(fileURLWithPath: preview))
            print("written: \(preview) (Foto oben, Splats unten)")
        }

    case "colors":
        let count = Int(options["frames"] ?? "")
        let frames = try options["dataset"].map { try InstantBench.loadScan(directory($0), limit: count, maxWidth: 480) }
            ?? SyntheticRoom.frames(count: count ?? 120)
        let (_, start) = InstantBench.run(frames: frames, source: "", holdoutEvery: holdoutEvery)
        let views = TrainBench.views(frames: frames, holdoutEvery: holdoutEvery)
        let rows = TrainBench.colorComparison(
            start: start, views: views, passes: Int(options["passes"] ?? "") ?? 5,
            omega: Float(options["omega"] ?? "") ?? 1, adamLearningRate: Float(options["adam-lr"] ?? "") ?? 0.025,
            evalViews: options["eval-views"].flatMap(Int.init))
        print(TrainBench.colorMarkdown(rows, platform: BenchReport.currentPlatform()))

    case "live":
        let frames = SyntheticRoom.frames(count: 120)
        let rate = Double(options["rate"] ?? "") ?? 4
        let threads = Int(options["threads"] ?? "") ?? 2
        let shares = (options["shares"] ?? "0.4").split(separator: ",").compactMap { Float($0) }
        let colorPasses = (options["colors"] ?? "0").split(separator: ",").compactMap { Int($0) }
        var rows: [LiveBench.Row] = []
        for passes in colorPasses {
            rows.append(LiveBench.run(frames: frames, holdoutEvery: holdoutEvery, rate: rate, share: nil, threads: threads, colorPasses: passes))
            for share in shares {
                rows.append(LiveBench.run(frames: frames, holdoutEvery: holdoutEvery, rate: rate, share: share, threads: threads, colorPasses: passes))
            }
        }
        print(LiveBench.markdown(rows, rate: rate, platform: BenchReport.currentPlatform()))

    case "chunks":
        // R3: share of splats the viewer still projects and sorts after chunk
        // culling, for the camera path of the synthetic room (inside view).
        let frames = SyntheticRoom.frames(count: 120)
        let cloud = InstantBench.run(frames: frames, source: "", holdoutEvery: holdoutEvery).1
        let size = Float(options["size"] ?? "") ?? 1
        let begin = ContinuousClock.now
        let (_, chunks) = SplatChunks.build(cloud, size: size)
        let buildMs = InstantBench.milliseconds(begin.duration(to: .now))
        var shares: [Double] = []
        var cullMs = 0.0
        for frame in frames {
            let k = frame.intrinsics.scaled(toWidth: 1179, height: 884)
            let camera = RenderCamera(pose: frame.pose, intrinsics: k, near: 0.05)
            let t = ContinuousClock.now
            let visible = chunks.visibleRanges(camera: camera).visible
            cullMs += InstantBench.milliseconds(t.duration(to: .now))
            shares.append(Double(visible) / Double(cloud.count))
        }
        shares.sort()
        print(String(format: "Chunks %.1f m: %d Chunks für %d Splats, Aufbau %.0f ms; sichtbar im Mittel %.0f %% (Median %.0f %%, max %.0f %%), Auswahl %.3f ms je Bild",
                     size, chunks.chunks.count, cloud.count, buildMs, shares.reduce(0, +) / Double(shares.count) * 100,
                     shares[shares.count / 2] * 100, shares.last! * 100, cullMs / Double(frames.count)))

    case "pick":
        let frames = SyntheticRoom.frames(count: 120)
        var cloud = InstantBench.run(frames: frames, source: "", holdoutEvery: holdoutEvery).1
        if let padding = options["padding"].flatMap(Int.init), padding > 0 {
            var extra = ViewerTiming.syntheticCloud(count: padding, shDegree: 0)
            for i in 0..<padding {
                // Push every extra splat into a shell 8 to 20 m out, behind the room's walls.
                let p = extra.position(i)
                let length = max((p * p).sum().squareRoot(), 1e-3)
                let r = 8 + 12 * Float(i) / Float(padding)
                for a in 0..<3 { extra.positions[i * 3 + a] = p[a] / length * r }
            }
            cloud = [cloud, extra].reduce(into: GaussianCloud(count: 0, shDegree: 0)) { out, c in
                out.count += c.count
                out.positions += c.positions
                out.logScales += c.logScales
                out.rotations += c.rotations
                out.logitOpacities += c.logitOpacities
                out.shDC += c.shDC
            }
        }
        let result = PickBench.run(cloud: cloud, frames: frames, holdoutEvery: holdoutEvery,
                                   count: Int(options["picks"] ?? "") ?? 200)
        print("## Messen: Instant-Splats synthetischer Raum\n")
        print(result.markdown())
        print("\nPlattform: \(BenchReport.currentPlatform())")

    case "export":
        let cloud: GaussianCloud
        let source: String
        if let file = options["file"] {
            let begin = ContinuousClock.now
            cloud = try SplatFile.load(contentsOf: URL(fileURLWithPath: file))
            let d = begin.duration(to: .now)
            source = URL(fileURLWithPath: file).lastPathComponent
            print(String(format: "Laden %@: %d Splats in %.2f s", source, cloud.count,
                         Double(d.components.seconds) + Double(d.components.attoseconds) / 1e18))
        } else if let n = options["splats"].flatMap(Int.init) {
            cloud = ViewerTiming.syntheticCloud(count: n, shDegree: 0)
            source = "\(n) zufällige Splats"
        } else {
            let frames = SyntheticRoom.frames(count: 120)
            cloud = InstantBench.run(frames: frames, source: "", holdoutEvery: holdoutEvery).1
            source = "Instant-Splats synthetischer Raum"
        }
        let clock = ContinuousClock()
        func seconds(_ d: Duration) -> Double { Double(d.components.seconds) + Double(d.components.attoseconds) / 1e18 }
        var t0 = clock.now
        let alignment = SceneAlignment.estimate(cloud)
        let tEstimate = seconds(t0.duration(to: clock.now))
        t0 = clock.now
        var prepared = cloud.aligned(alignment)
        let tAlign = seconds(t0.duration(to: clock.now))
        var tThin = 0.0
        if let budget = options["budget"].flatMap(Int.init) {
            t0 = clock.now
            prepared = prepared.thinned(to: budget)
            tThin = seconds(t0.duration(to: clock.now))
        }
        print("## Export: \(source), \(prepared.count) Splats, SH-Grad \(prepared.shDegree)\n")
        print(String(format: "Ausrichtung: Drehung %.2f°, Boden %@, Wände %.2f; Schätzen %.0f ms, Anwenden %.0f ms%@\n",
                     alignment.yaw * 180 / .pi, alignment.floorHeight.map { String(format: "%.3f m", $0) } ?? "nicht gefunden",
                     alignment.wallConfidence, tEstimate * 1000, tAlign * 1000,
                     options["budget"] == nil ? "" : String(format: ", Ausdünnen %.0f ms", tThin * 1000)))
        print("| Format | Schreiben | Lesen | Größe | Byte/Splat |")
        print("| --- | ---: | ---: | ---: | ---: |")
        for format in SplatExportFormat.allCases {
            t0 = clock.now
            let data: Data = switch format {
            case .ply: GaussianPLY.write(prepared)
            case .spz: SPZ.write(prepared)
            case .glb: GLTFSplat.writeGLB(prepared)
            }
            let tWrite = seconds(t0.duration(to: clock.now))
            t0 = clock.now
            let back: GaussianCloud = switch format {
            case .ply: try GaussianPLY.read(data)
            case .spz: try SPZ.read(data)
            case .glb: try GLTFSplat.readGLB(data)
            }
            let tRead = seconds(t0.duration(to: clock.now))
            guard back.count == prepared.count else { fail("\(format): read back \(back.count) splats") }
            print(String(format: "| .%@ | %.2f s | %.2f s | %.1f MB | %.1f |", format.rawValue, tWrite, tRead,
                         Double(data.count) / 1e6, Double(data.count) / Double(max(1, prepared.count))))
            if let out = options["out"] {
                let url = directory(out).appendingPathComponent("export.\(format.rawValue)")
                try FileManager.default.createDirectory(at: directory(out), withIntermediateDirectories: true)
                try data.write(to: url)
            }
        }
        print("\nPlattform: \(BenchReport.currentPlatform())")

    default:
        fail(usage)
    }
} catch {
    fail("\(error)")
}

/// PSNR of two RGB float images in [0, 1].
#if canImport(Metal)
/// Training parameters by name, for experiments: --set name=value,name=value
func tune(_ p: inout SceneTrainer.Parameters, _ options: [String: String]) throws {
    for pair in (options["set"] ?? "").split(separator: ",") {
        let parts = pair.split(separator: "=").map(String.init)
        guard parts.count == 2, let v = Double(parts[1]) else { fail("--set expects name=value") }
        switch parts[0] {
        case "position": p.positionInitial = Float(v)
        case "positionFinal": p.positionFinal = Float(v)
        case "scale": p.logScale = Float(v)
        case "rotation": p.rotation = Float(v)
        case "opacity": p.logitOpacity = Float(v)
        case "dc": p.shDC = Float(v)
        case "rest": p.shRest = Float(v)
        case "ssim": p.ssimWeight = Float(v)
        case "depth": p.depthWeight = Float(v)
        case "depthFinal": p.depthWeightFinal = Float(v)
        case "opacityDecay": p.opacityDecay = Float(v)
        case "scaleDecay": p.scaleDecay = Float(v)
        case "degree": p.shDegree = Int(v)
        case "coarse": p.coarseUntil = v
        case "densifyEvery": p.densifyEvery = Int(v)
        case "densifyUntil": p.densifyUntil = v
        case "growth": p.densifier.growth = Float(v)
        case "threshold": p.densifier.gradientThreshold = Float(v)
        case "minOpacity": p.densifier.minOpacity = Float(v)
        case "poses": p.optimizePoses = v != 0
        case "poseRotation": p.poseRotation = Float(v)
        case "poseTranslation": p.poseTranslation = Float(v)
        case "exposure": p.optimizeExposure = v != 0
        default: fail("unknown training parameter \(parts[0])")
        }
    }
}
#endif
