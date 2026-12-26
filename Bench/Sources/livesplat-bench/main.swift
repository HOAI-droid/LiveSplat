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
  livesplat-bench chunks [--size 1]
  livesplat-bench pick [--picks 200] [--padding <n>]
  livesplat-bench score --dataset <scan-dir> --file <splats> [--holdout 8] [--photos 1] [--preview <png> [--views 3,40]]
  livesplat-bench quality --dataset <scan-dir> --file <splats> [--holdout 8] [--photos 48] [--structure 0.04] [--soften 2] [--preview <png>]
  livesplat-bench coverage --dataset <scan-dir> --file <splats> [--detail <mm>] [--cell <mm>] [--holdout 8]
  livesplat-bench cutout --dataset <scan-dir> --file <splats> [--around x,y,z,r [--arc 220] [--up z]] [--preview <png>]
  livesplat-bench mesh --dataset <scan-dir> --file <splats> [--out <dir>] [--box x0,y0,z0,x1,y1,z1] [--voxel <mm>] [--triangles 400000]
                       [--texture 8192] [--pages 1] [--source both|splats|lidar] [--cache <dir>] [--set name=value,...] [--preview <png>]
                         with --out: writes the file as the app does [--format glb|usdz|obj|stl] [--detail light|fine|maximum]
  livesplat-bench people --dataset <scan-dir>
  livesplat-bench colmap --dataset <scan-dir> --out <dir|file.zip>
  livesplat-bench align --dataset <scan-dir>
  livesplat-bench refine --dataset <scan-dir> [--seconds 300 | --steps <n>] [--width 960] [--splats <n>] [--align 0] [--people 0]
                         [--holdout 8] [--eval-width 480] [--preview <file.png>] [--view <n>]
                         [--detail-limit 1] [--set name=value,...]
                         [--place-width <px>] [--place-detail <mm>] [--crop 0] [--object x0,y0,z0,x1,y1,z1] [--box ...]
                         [--continue 1 [--continue-from 0.5]] [--auto 1 [--auto-gain 0.6] [--rounds 6]] [--report <file.txt>] [--versions 1]
  livesplat-bench export [--file <splats.ply|.spz|.glb>] [--splats <n>] [--budget <n>] [--out <dir>]

eval      one method on one dataset
run       every method folder <renders>/<dataset>/<method> for every dataset in <data>
selftest  synthetic dataset, checks the pipeline end to end
inspect   checks a scan from the capture app (completeness, spacing, blur)
overlay   LiDAR depth over the color image of one keyframe (registration check)
viewer    CPU reference times of the viewer: loading, projection, radix sort, tiles
instant   start splats (M3): time per keyframe, held-out PSNR before any training;
          synthetic room without --dataset, a capture app scan with it (macOS)
pick      measuring tool (M8): surface hits on the synthetic room against the true distance;
          --padding adds n splats behind the walls for timing at scene size
align     camera poses from image features and LiDAR depth (E63), written to the scan's transforms.json
          (ARKit's kept as arkit_transform_matrix), e.g. before training with Brush
quality   scan quality view of the app: shares of the surface, and how well it predicts
          the difference on held-out photos (rank correlation); --preview draws it
cutout    proposal for cutting out an object: box and support height; --preview draws the
          model, what would go in red, and the rest; --around simulates a walk around a place
score     PSNR/SSIM of a splat file on held-out photos, on the half with the least motion blur,
          and the share of the image veiled by floating splats
mesh      textured triangle mesh of a scan (E75), judged on photos the training did not use
people    finds people in the photos and writes masks (macOS); refine does it by itself
colmap    the scan as a COLMAP dataset (images, sparse/0, masks)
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
        let frames: [InstantBench.Frame]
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

    case "align":
        // Pose alignment on image features (E63), written to the scan's transforms.json.
        guard let path = options["dataset"] else { fail("align needs --dataset <scan-dir>") }
        var p = ScanReconstructor.Parameters()
        if let v = options["motion-sigma"].flatMap(Double.init) { p.aligner.motionSigma = v }
        if let v = options["intrinsics"] { p.aligner.refineIntrinsics = v != "0" }
        if let v = options["patch-share"].flatMap(Float.init) { p.aligner.patchShare = v }
        // --prepared 1: with the features the app finds while scanning (E96)
        if options["prepared"] == "1" {
            let scan = directory(path), frames = try ScanDatasetReader.frames(root: scan, arkit: true), began = Date()
            let preparation = ScanPreparation(scan: scan, detector: nil, rest: { false })
            for f in frames { preparation.add(f) }
            while preparation.counts.features < frames.count { Thread.sleep(forTimeInterval: 0.01) }
            print(String(format: "Vorarbeit: %.0f ms je Foto auf einem Kern", Date().timeIntervalSince(began) * 1000 / Double(frames.count)))
            p.preparation = preparation
        }
        guard let r = try ScanReconstructor(scan: directory(path), parameters: p).align() else { fail("too few matches") }
        print(String(format: "Bildabgleich: %d Bildpaare, %d Punkte, %d Beobachtungen, %d von %d Bildern gebunden", r.pairs, r.tracks, r.observations, r.constrained, r.poses.count))
        if options["prepared"] == "1" { print("Merkmale von vorher benutzt: \(r.prepared) von \(r.poses.count)") }
        print(String(format: "Reprojektionsfehler (Median, 960 px): ARKit %.2f px, danach %.2f px", r.pixelsBefore, r.pixelsAfter))
        print(String(format: "Kamera verschoben: Median %.1f cm, max %.1f cm; Brennweite × %.4f, Verzeichnung %.4f; %.1f s",
                     r.medianShift * 100, r.maxShift * 100, r.focalScale, r.radial, r.seconds))

    case "place":
        // Finds the place of one scan in the images of another (E84).
        guard let path = options["dataset"], let other = options["add"] else { fail("place needs --dataset <scan-dir> --add <scan-dir>") }
        let clock = ContinuousClock(), begin = clock.now
        let finder = try ScanReconstructor(scan: directory(path)).placeFinder()
        print("\(finder.keyframes) Bilder gelernt in \(begin.duration(to: clock.now))")
        let source = ScanReconstructor(scan: directory(other)), frames = try ScanDatasetReader.frames(root: directory(other))
        var vote = PlaceVote(), accepted = 0, first: Pose?, found = 0
        // As if the second session had started elsewhere, looking another way.
        var start = Pose.exp(rotation: [0, (options["turn"].flatMap(Float.init) ?? 0) * .pi / 180, 0], translation: .zero)
        if options["turn"] != nil { start.translation = [2, 0.4, -3] }
        for i in stride(from: 0, to: frames.count, by: Int(options["every"] ?? "") ?? 8) {
            let t = clock.now
            var image = try source.placeFrame(frames[i])
            image.cameraToWorld = start * image.cameraToWorld
            let e = finder.locate(image)
            let took = t.duration(to: clock.now)
            guard let e else { print("Bild \(i): nichts, \(took)"); continue }
            found += 1
            let p = vote.add(e)
            if p != nil { accepted += 1 }
            if first == nil { first = p }
            let yaw = atan2(e.pose.c2.x, e.pose.c2.z) * 180 / .pi
            let off = first.map { f in let d = f.transform(e.pose.inverse.transform(e.center)) - e.center; return (d * d).sum().squareRoot() * 100 }
            print(String(format: "Bild %d: %d Punkte, Drehung %.1f°, Mitte (%.2f %.2f %.2f), zum ersten Ergebnis %.1f cm, %@", i, e.inliers, yaw,
                         e.center.x, e.center.y, e.center.z, off ?? -1, p == nil ? "offen" : "sicher"), took)
        }
        print("gefunden in \(found) Bildern, sicher ab \(accepted)")

    case "extend":
        // Adds the images of another recording of the same place to a scan, as "Weiter scannen" does (E84).
        guard let path = options["dataset"], let other = options["add"] else { fail("extend needs --dataset <scan-dir, changed> --add <scan-dir>") }
        let root = directory(path), addition = directory(other)
        let finder = try ScanReconstructor(scan: root).placeFinder(), source = ScanReconstructor(scan: addition)
        let frames = try ScanDatasetReader.frames(root: addition)
        var vote = PlaceVote(), place: Pose?, next = 0
        while place == nil, next < frames.count {
            if let e = try finder.locate(source.placeFrame(frames[next])) { place = vote.add(e) }
            next += 3
        }
        guard let place else { fail("place not recognized") }
        let writer = try NerfstudioDatasetWriter(continuing: root, metadata: CaptureMetadata(
            appVersion: "bench", device: "bench", mode: ScanDatasetReader.mode(root: root) ?? .room, quality: .standard1440p, startedAt: Date(), policy: KeyframePolicy()))
        for (n, f) in frames[next...].enumerated() {
            let png = try f.depthPath.map { try StoredPNGReader.gray16(Data(contentsOf: addition.appendingPathComponent($0))) }
            let conf = try f.confidencePath.map { try StoredPNGReader.gray8(Data(contentsOf: addition.appendingPathComponent($0))) }
            try writer.add(KeyframeRecord(index: n, timestamp: Double(n), cameraToWorld: place * f.cameraToWorld, intrinsics: f.intrinsics,
                                          image: Data(contentsOf: addition.appendingPathComponent(f.imagePath)), imageExtension: (f.imagePath as NSString).pathExtension,
                                          depth: png.map { DepthMap(width: $0.width, height: $0.height, meters: $0.values.map { Float($0) / 1000 }) },
                                          confidence: conf.map { ConfidenceMap(width: $0.width, height: $0.height, values: $0.values) }, blurPixels: f.blurPixels ?? 0))
        }
        try writer.finish(startPoints: [])
        print("Ort erkannt nach \(next) Bildern, \(writer.frameCount) Bilder ab Nummer \(writer.firstIndex) angehängt")

    case "people":
        // Looks for people again (E67) and lists the images they are in.
        guard let path = options["dataset"] else { fail("people needs --dataset <scan-dir>") }
        guard let detector = PersonDetector.system else { fail("people needs macOS") }
        let clock = ContinuousClock(), began = clock.now
        let count = try ScanReconstructor(scan: directory(path)).maskPeople(detector: detector)
        let took = began.duration(to: clock.now)
        let all = try ScanDatasetReader.frames(root: directory(path))
        for f in all { if let m = f.maskPath { print("\(f.imagePath): \(m)") } }
        print("Personen in \(count) von \(all.count) Bildern, \(took)")

    case "colmap":
        // The scan as a COLMAP dataset (E68), as a .zip or a folder.
        guard let path = options["dataset"], let out = options["out"] else { fail("colmap needs --dataset <scan-dir> --out <dir|file.zip>") }
        let target = URL(fileURLWithPath: out).standardizedFileURL
        let zipped = target.pathExtension.lowercased() == "zip"
        let name = zipped ? target.deletingPathExtension().lastPathComponent : target.lastPathComponent
        let entries = try ColmapDataset.entries(scan: directory(path), name: name)
        if zipped {
            try ZipWriter.zip(entries, to: target)
        } else {
            guard !FileManager.default.fileExists(atPath: target.path) else { fail("\(target.path) already exists") }
            for e in entries {
                let file = target.deletingLastPathComponent().appendingPathComponent(e.path)
                try FileManager.default.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
                switch e.source {
                case .file(let source): try FileManager.default.copyItem(at: source, to: file)
                case .data(let data): try data.write(to: file)
                }
            }
        }
        print("written: \(target.path) (\(entries.count) Dateien)")

    case "refine":
        // What the app does after a scan: align, place start splats, train on the GPU.
        guard let path = options["dataset"] else { fail("refine needs --dataset <scan-dir>") }
        var p = ScanReconstructor.Parameters()
        p.seconds = Double(options["seconds"] ?? "") ?? 300
        if let v = options["steps"].flatMap(Int.init) { p.maxSteps = v; if options["seconds"] == nil { p.seconds = 1e9 } }
        // --auto 1: rounds until one gains less than --auto-gain dB (E81); lengths in steps or seconds.
        if options["auto"] == "1" {
            var a = ScanReconstructor.Automatic()
            if let v = options["steps"].flatMap(Int.init) {
                a.first = .init(seconds: 1e9, steps: v)
                a.round = .init(seconds: 1e9, steps: options["round-steps"].flatMap(Int.init) ?? v * 4 / 5)
            } else if options["seconds"] != nil { a.first.seconds = p.seconds; a.round.seconds = p.seconds * 0.8 }
            if let v = options["auto-gain"].flatMap(Double.init) { a.minimumGain = v }
            // 0 = compare every round only at its end
            if let v = options["check"].flatMap(Double.init) { a.checkAt = v > 0 ? v : nil }
            if let v = options["check-gain"].flatMap(Double.init) { a.checkGain = v }
            if let v = options["rounds"].flatMap(Int.init) { a.maxRounds = v }
            p.automatic = a
        }
        p.workingWidth = options["width"].flatMap(Int.init)
        p.align = options["align"] != "0"
        p.hidePeople = options["people"] != "0"
        if let v = options["place-width"].flatMap(Int.init) { p.placementWidth = v }
        p.cropToObject = options["crop"] != "0"
        p.objectBox = clipBox(options["object"])
        if let v = options["place-detail"].flatMap(Float.init) { p.placementDetail = v / 1000 }
        p.maxSplats = options["splats"].flatMap(Int.init)
        if let v = options["photo-memory"].flatMap(UInt64.init) { p.imageBudgetBytes = v << 20 }
        p.keepVersions = options["versions"] == "1"
        p.holdoutEvery = Int(options["holdout"] ?? "") ?? 0
        if let v = options["detail-limit"].flatMap(Float.init) { p.detailLimit = v }
        #if canImport(Metal)
        try tune(&p.training, options)
        #endif
        let reconstructor = ScanReconstructor(scan: directory(path), parameters: p)
        var lastPrint = -100.0, lastPhase: ScanReconstructor.Phase?
        let every = Double(options["print-every"] ?? "") ?? 15
        if let v = options["continue-from"].flatMap(Double.init) { p.continueFrom = v }
        reconstructor.parameters = p
        let report: (ScanReconstructor.Progress) -> Bool = { q in
            if q.phase != lastPhase || (q.phase == .training && q.seconds - lastPrint >= every) {
                lastPhase = q.phase
                lastPrint = q.seconds
                let memory = MemoryFootprint.sample().map { Double($0.currentBytes) / 1_048_576 } ?? 0
                switch q.phase {
                case .masking: print("Personen in den Bildern suchen …")
                case .aligning: print("Kamerapositionen aus den Bildern bestimmen …")
                case .placing: print("Start-Splats setzen …")
                case .training: print(String(format: "Training %3.0f %%: Schritt %d, %.0f s, %d Splats, %.2f dB, Speicher %.0f MB",
                                             q.fraction * 100, q.step, q.seconds, q.splats, q.psnr ?? 0, memory))
                }
                fflush(nil)
            }
            return true
        }
        // --continue 1 trains the finished model of an earlier run further.
        // --report <file> writes the report the app shares (E80).
        let recorder = options["report"].map { _ in
            RunRecorder(scan: directory(path), setup: .init(app: "Bench", mode: ScanDatasetReader.mode(root: directory(path)),
                                                            photos: try? ScanDatasetReader.frames(root: directory(path)).count,
                                                            quality: p.automatic == nil ? "feste Zeit" : "automatisch", continuing: options["continue"] == "1"))
        }
        // --live <dir> writes what the app shows while it computes (E89), --live-every seconds apart.
        let live = options["live"].map(directory)
        if let live {
            try FileManager.default.createDirectory(at: live, withIntermediateDirectories: true)
            p.modelAfter = 0
            p.modelEvery = options["live-every"].flatMap(Double.init) ?? 5
            reconstructor.parameters = p
        }
        let plain = report
        let recorded: (ScanReconstructor.Progress) -> Bool = { q in
            recorder?.update(q)
            if let live, let model = q.model {
                try? GaussianPLY.write(model.packed.unpacked()).write(to: live.appendingPathComponent(String(format: "live-%05d.ply", q.step)))
            }
            return plain(q)
        }
        let summary = options["continue"] == "1" ? try reconstructor.continueTraining(progress: recorded) : try reconstructor.run(progress: recorded)
        if let file = options["report"], let r = recorder?.finish(.finished(summary)) { try Data(r.text.utf8).write(to: URL(fileURLWithPath: file)) }
        print("")
        for (i, r) in (summary.rounds ?? []).enumerated() { print(String(format: "Runde %d: %d Schritte, %.0f s, %.2f dB an den Fotos", i + 1, r.steps, r.seconds, r.photos)
                + (r.check.map { String(format: ", unterwegs %.2f dB", $0) } ?? "") + (r.early == true ? ", vorzeitig beendet" : "")) }
        print("| Berechnung | Wert |\n| --- | ---: |")
        if let a = summary.pixelsBefore, let b = summary.pixelsAfter, let m = summary.maxShift {
            print(String(format: "| Bildabgleich | %.2f → %.2f px, Kamera bis %.1f cm verschoben (%.0f s) |", a, b, m * 100, summary.alignSeconds ?? 0))
        }
        print(String(format: "| Schritte / Zeit | %d / %.0f s (%.1f je s) |", summary.steps, summary.seconds, Double(summary.steps) / max(summary.seconds, 0.01)))
        if let n = summary.imagesWithPeople { print("| Bilder mit Personen, ausgeblendet | \(n) |") }
        if let note = summary.peopleNote { print("| Personen nicht ausgeblendet | \(note) |") }
        if let a = summary.photosBefore, let b = summary.photosAfter {
            print(String(format: "| Nachgeschärft | %.2f → %.2f dB an den Fotos, %@; insgesamt %d Schritte |", a, b,
                         summary.keptOld == true ? "altes Modell behalten" : "Modell ersetzt", summary.totalSteps ?? 0))
        }
        print("| Keyframes, Breite | \(summary.keyframes), \(summary.width) px |")
        if let s = summary.photoShare { print(String(format: "| Fotos auf das Objekt beschnitten | %.0f %% der Fläche |", s * 100)) }
        print("| Splats vorher / nachher | \(summary.splatsBefore) / \(summary.splatsAfter) |")
        print("| Spitzenspeicher | \(MemoryFootprint.sample().map { String(format: "%.0f MB", Double($0.peakBytes) / 1_048_576) } ?? "–") |")
        let result = directory(path).appendingPathComponent(ScanReconstructor.resultFile)
        let trained = try GaussianPLY.read(contentsOf: result)
        let all = try ScanDatasetReader.frames(root: directory(path))
        let evalWidth = Int(options["eval-width"] ?? "") ?? 480
        if options["eval"] != "0" {
            try printQuality(trained, all, holdout: p.holdoutEvery, width: evalWidth, reconstructor, box: clipBox(options["box"]))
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

    case "tolerance":
        // Lengths measured in the model against a laser scan of the same room (E82).
        guard let path = options["dataset"], let file = options["file"], let laser = options["laser"] else { fail("tolerance needs --dataset --file --laser <dir>") }
        let frames = try ScanDatasetReader.frames(root: directory(path))
        let taps = try ToleranceBench.taps(GaussianPLY.read(contentsOf: URL(fileURLWithPath: file)), frames: frames, laser: directory(laser),
                                           every: Int(options["every"] ?? "") ?? 8, perFrame: Int(options["taps"] ?? "") ?? 40, snapping: options["snap"] != "0")
        print("frame,tx,ty,tz,fx,fy,fz,distance,coverage,spread,flat")
        for t in taps {
            print("\(t.frame),\(t.truth.x),\(t.truth.y),\(t.truth.z),\(t.found.x),\(t.found.y),\(t.found.z),\(t.hit.distance),\(t.hit.coverage),\(t.hit.spread),\(t.flat ? 1 : 0)")
        }

    case "score":
        // Judges a splat file on the held-out photos of a scan; --preview draws it (--views 3,40,80).
        guard let path = options["dataset"], let file = options["file"] else { fail("score needs --dataset <scan-dir> --file <splats>") }
        let cloud = try GaussianPLY.read(contentsOf: URL(fileURLWithPath: file)), scan = ScanReconstructor(scan: directory(path))
        let all = try ScanDatasetReader.frames(root: directory(path))
        if let preview = options["preview"] {
            let views = (options["views"] ?? "").split(separator: ",").compactMap { Int($0) }.filter(all.indices.contains)
            let picks = views.isEmpty ? [1, 3, 5, 7].map { all[$0 * all.count / 8] } : views.map { all[$0] }
            try SceneBench.sheet([cloud], frames: picks, reconstructor: scan, width: 960).write(to: URL(fileURLWithPath: preview))
            print("written: \(preview) (Foto oben, Splats unten)")
        } else if options["photos"] == "1" {
            // With and without the photo detail of the viewer (E92); --views n for a quicker look.
            let h = Int(options["holdout"] ?? "") ?? 8, width = Int(options["eval-width"] ?? "") ?? 480
            guard h > 1 else { fail("--photos needs held-out photos (--holdout 8)") }
            var held = SceneBench.calm(all.enumerated().filter { $0.offset % h == h / 2 }.map(\.element))
            if let n = Int(options["views"] ?? ""), n > 0, n < held.count { held = (0..<n).map { held[$0 * held.count / n] } }
            let photos = all.enumerated().filter { $0.offset % h != h / 2 }.map(\.element)
            for (name, used) in [("nur Splats", []), ("mit Fotodetails", photos)] {
                let s = try SceneBench.score(cloud, frames: held, reconstructor: scan, width: width, box: clipBox(options["box"]), photos: used,
                                             photoWidth: options["photo-width"].flatMap { Int($0) })
                print(String(format: "| PSNR / SSIM, %@ (%d nie gesehene, ruhige, %d px) | %.2f dB / %.3f, schlechtestes %.2f dB, feine Kanten %.0f %% |", name, s.views, width, s.psnr, s.ssim, s.worst, s.detail * 100))
            }
        } else {
            try printQuality(cloud, all, holdout: Int(options["holdout"] ?? "") ?? 8, width: Int(options["eval-width"] ?? "") ?? 480, scan, box: clipBox(options["box"]))
        }

    case "quality":
        // The viewer's "Scan-Qualität" (E72) and how well it predicts the error on photos the training never saw.
        guard let path = options["dataset"], let file = options["file"] else { fail("quality needs --dataset <scan-dir> --file <splats>") }
        var cloud = try GaussianPLY.read(contentsOf: URL(fileURLWithPath: file))
        let scan = ScanReconstructor(scan: directory(path))
        var p = ScanQuality.Parameters()
        if let v = options["structure"].flatMap(Float.init) { p.structure = v }
        if let v = options["photos"].flatMap({ Int($0) }) { p.photos = v }
        // A model that is blurred on purpose must not be called good.
        if let v = options["soften"].flatMap(Float.init) { for i in cloud.logScales.indices { cloud.logScales[i] += log(v) } }
        let result = try SceneBench.quality(cloud, frames: try ScanDatasetReader.frames(root: directory(path)), holdout: Int(options["holdout"] ?? "") ?? 8,
                                            reconstructor: scan, preview: options["preview"].map { URL(fileURLWithPath: $0) }, parameters: p)
        print(result)

    case "coverage":
        // Do the colors of the scan dots (E78) predict how good the model gets there?
        guard let path = options["dataset"], let file = options["file"] else { fail("coverage needs --dataset <scan-dir> --file <splats>") }
        let root = directory(path)
        var p = CoverageMap.parameters(for: options["mode"].flatMap(ScanMode.init) ?? ScanDatasetReader.mode(root: root) ?? .room)
        if let v = options["cell"].flatMap(Float.init) { p.cellSize = v / 1000 }
        if let v = options["detail"].flatMap(Float.init) { p.detail = v / 1000 }
        print(try SceneBench.coverage(try GaussianPLY.read(contentsOf: URL(fileURLWithPath: file)), frames: try ScanDatasetReader.frames(root: root),
                                      holdout: Int(options["holdout"] ?? "") ?? 8, reconstructor: ScanReconstructor(scan: root, parameters: .init()),
                                      width: Int(options["eval-width"] ?? "") ?? 960, parameters: p))

    case "cutout":
        // Proposal for cutting out an object (E74). --around x,y,z,r walks a circle of cameras
        // around a place in a room scan instead of using the photos; --arc in degrees.
        guard let path = options["dataset"], let file = options["file"] else { fail("cutout needs --dataset <scan-dir> --file <splats>") }
        var cloud = try GaussianPLY.read(contentsOf: URL(fileURLWithPath: file))
        if options["up"] == "z" { cloud = SceneBench.leveled(cloud) } // together with --around (then in y-up coordinates)
        let around = (options["around"] ?? "").split(separator: ",").compactMap { Float($0) }
        let result = try SceneBench.cutout(cloud, frames: try ScanDatasetReader.frames(root: directory(path)), around: around,
                                           arc: Float(options["arc"] ?? "") ?? 360, preview: options["preview"].map { URL(fileURLWithPath: $0) })
        print(result)

    case "mesh":
        // Textured mesh (E75) with photos kept out of the training as the judge.
        guard let path = options["dataset"], let file = options["file"] else { fail("mesh needs --dataset <scan-dir> --file <splats>") }
        var mesh = MeshBench.Options()
        if let v = options["voxel"].flatMap(Float.init) { mesh.parameters.voxel = v / 1000 }
        if let v = options["triangles"].flatMap({ Int($0) }) { mesh.parameters.triangles = v }
        if let v = options["source"] { mesh.source = v }
        for pair in (options["set"] ?? "").split(separator: ",") {
            let parts = pair.split(separator: "="), v = parts.count == 2 ? Float(parts[1]) : nil
            guard let v else { fail("--set name=value,...") }
            switch parts[0] {
            case "agree0": mesh.parameters.agree.0 = v
            case "agree1": mesh.parameters.agree.1 = v
            case "smoothing": mesh.parameters.smoothing = Int(v)
            case "flat": if v == 0 { mesh.parameters.flatten = nil }
            case "flat-noise": mesh.parameters.flatten?.noise = (v, v)
            case "flat-sigmas": mesh.parameters.flatten?.sigmas = v
            case "flat-island": mesh.parameters.flatten?.island = v
            case "flat-dent": mesh.parameters.flatten?.dent.size = v
            case "flat-area": mesh.parameters.flatten?.area = v
            case "flat-step": mesh.parameters.flatten?.step = v
            case "flat-rough": mesh.parameters.flatten?.rough = v
            case "seams": mesh.parameters.texture.smoothness = v
            case "blur": mesh.parameters.texture.blurHalf = v
            case "candidates": mesh.parameters.texture.candidates = Int(v)
            case "level": mesh.parameters.texture.level = v > 0
            case "views": mesh.parameters.maxViews = Int(v)
            default: fail("unknown value \(parts[0])")
            }
        }
        mesh.cache = options["cache"].map { directory($0) }
        if let v = options["texture"].flatMap({ Int($0) }) { mesh.parameters.texture.size = v; mesh.texture = v > 0 }
        if let v = options["pages"].flatMap({ Int($0) }) { mesh.parameters.texture.pages = v }
        if let v = options["eval-width"].flatMap({ Int($0) }) { mesh.evalWidth = v }
        let corners = (options["box"] ?? "").split(separator: ",").compactMap { Float($0) }
        if corners.count == 6 { mesh.box = ClipBox(min: SIMD3(corners[0], corners[1], corners[2]), max: SIMD3(corners[3], corners[4], corners[5])) }
        let cloud = try GaussianPLY.read(contentsOf: URL(fileURLWithPath: file))
        if let out = options["out"] {
            var export = MeshExportOptions()
            export.clip = mesh.box
            if let v = options["detail"] { export.detail = MeshExportOptions.Detail(rawValue: v) ?? .fine }
            for name in (options["format"] ?? "glb").split(separator: ",") {
                guard let format = MeshFormat(rawValue: String(name)) else { fail("unknown format \(name)") }
                export.format = format
                print(try MeshBench.export(ScanReconstructor(scan: directory(path)), cloud: cloud, to: directory(out), options: export, cache: mesh.cache))
            }
            break
        }
        print(try MeshBench.run(ScanReconstructor(scan: directory(path)), cloud: cloud, options: mesh,
                                preview: options["preview"].map { URL(fileURLWithPath: $0) }))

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

/// Quality on photos the training never saw, and on some it did.
/// x0,y0,z0,x1,y1,z1
func clipBox(_ text: String?) -> ClipBox? {
    let c = (text ?? "").split(separator: ",").compactMap { Float($0) }
    return c.count == 6 ? ClipBox(min: SIMD3(c[0], c[1], c[2]), max: SIMD3(c[3], c[4], c[5])) : nil
}

func printQuality(_ cloud: GaussianCloud, _ all: [ScanFrameInfo], holdout h: Int, width: Int, _ reconstructor: ScanReconstructor, box: ClipBox? = nil) throws {
    let held = h > 1 ? all.enumerated().filter { $0.offset % h == h / 2 }.map(\.element) : []
    let seen = stride(from: 0, to: all.count, by: max(1, all.count / 16)).filter { h <= 1 || $0 % h != h / 2 }.map { all[$0] }
    var groups = [("nie gesehene Bilder", held), ("Trainingsbilder", seen)]
    let calm = SceneBench.calm(held)
    if calm.count < held.count { groups.insert(("davon ruhige Hälfte", calm), at: 1) }
    for (name, frames) in groups where !frames.isEmpty {
        let s = try SceneBench.score(cloud, frames: frames, reconstructor: reconstructor, width: width, box: box)
        print(String(format: "| PSNR / SSIM, %@ (%d, %d px) | %.2f dB / %.3f, schlechtestes %.2f dB, feine Kanten %.0f %% |", name, s.views, width, s.psnr, s.ssim, s.worst, s.detail * 100))
    }
    print(String(format: "| Schleier vor den Flächen | %.2f %% |", try SceneBench.veil(cloud, frames: held.isEmpty ? seen : held, reconstructor: reconstructor, width: 320) * 100))
}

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
        case "splitScale": p.densifier.splitScale = Float(v)
        case "minOpacity": p.densifier.minOpacity = Float(v)
        case "clear": p.clearAt = v > 0 ? [v / 2, v] : [] // 0 = never
        case "clearShare": p.floating.share = Float(v)
        case "clearTolerance": p.floating.tolerance = Float(v)
        case "seed": p.seed = UInt64(v)
        case "blurLoss": p.blurLoss = Float(v)
        case "blurSampling": p.blurSampling = Float(v)
        case "blurFloor": p.blurFloor = Float(v)
        case "poses": p.optimizePoses = v != 0
        case "poseRotation": p.poseRotation = Float(v)
        case "poseTranslation": p.poseTranslation = Float(v)
        case "exposure": p.optimizeExposure = v != 0
        default: fail("unknown training parameter \(parts[0])")
        }
    }
}
#endif
