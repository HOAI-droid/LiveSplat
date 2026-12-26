import Foundation
import Testing
@testable import LiveSplatCore

@Suite struct ScanReconstructorTests {
    @Test func plannedWidthFollowsTargetAndBudget() {
        let gb: UInt64 = 1 << 30
        #expect(ScanImage.plannedWidth(fullWidth: 1920, fullHeight: 1440, target: 960, keyframes: 300, budgetBytes: gb * 3 / 2, bytesPerPixel: 5) == 960)
        // Component in 4K at 1920 px: 180 keyframes need 1.9 GB, the budget forces 1280 px.
        #expect(ScanImage.plannedWidth(fullWidth: 3840, fullHeight: 2160, target: 1920, keyframes: 180, budgetBytes: gb * 3 / 2, bytesPerPixel: 5) == 1280)
        #expect(ScanImage.plannedWidth(fullWidth: 1920, fullHeight: 1440, target: 3840, keyframes: 10, budgetBytes: gb, bytesPerPixel: 5) == 1920)
        #expect(ScanImage.workingWidth(for: .room) == 960)
        #expect(ScanImage.workingWidth(for: .component) == 1920)
    }

    @Test func readsPPM() throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("\(UUID().uuidString).ppm")
        defer { try? FileManager.default.removeItem(at: url) }
        let bytes: [UInt8] = [255, 0, 0, 255, 0, 0, 0, 0, 255, 0, 0, 255, 255, 0, 0, 255, 0, 0, 0, 0, 255, 0, 0, 255]
        try (Data("P6\n4 2\n255\n".utf8) + Data(bytes)).write(to: url)
        let image = try ScanImage.decode(url, width: 2)
        #expect(image.width == 2 && image.height == 1)
        #expect(image[0, 0] == [1, 0, 0] && image[1, 0] == [0, 0, 1])
    }

    /// Aligning writes the poses, keeps ARKit's and starts from them again.
    @Test func alignKeepsARKitPoses() throws {
        let room = TestRoom(count: 10, turns: 0.4), wrong = room.drifted(centimeters: 4)
        let (scan, loader) = try room.scan(poses: wrong)
        defer { try? FileManager.default.removeItem(at: scan) }
        let reconstructor = ScanReconstructor(scan: scan, loadImage: loader)
        _ = try #require(try reconstructor.align())
        let first = try ScanDatasetReader.frames(root: scan).map(\.cameraToWorld)
        #expect(room.error(first).median < 0.005)
        let arkit = try ScanDatasetReader.frames(root: scan, arkit: true).map(\.cameraToWorld)
        #expect(zip(arkit, wrong).allSatisfy { $0.distance(to: $1) < 1e-5 })
        _ = try reconstructor.align()
        let second = try ScanDatasetReader.frames(root: scan).map(\.cameraToWorld)
        #expect(zip(first, second).allSatisfy { $0.distance(to: $1) < 1e-4 })
    }

    /// The sensor's x axis points down in portrait: one clockwise turn.
    @Test func previewsAreTurnedUpright() {
        let level = Pose.lookAt(eye: .zero, target: [0, 0, -1])
        #expect(level.uprightQuarterTurns == 0)
        for (degrees, turns) in [(Float(-90), 1), (180, 2), (90, 3)] {
            let rolled = level * Pose(axis: [0, 0, 1], angle: degrees * .pi / 180, translation: .zero)
            #expect(rolled.uprightQuarterTurns == turns, "\(degrees)")
        }
    }

    @Test func missingFramesAreAnError() throws {
        let (scan, loader) = try TestRoom(count: 2).scan(poses: TestRoom(count: 2).poses)
        defer { try? FileManager.default.removeItem(at: scan) }
        try Data(#"{"frames": []}"#.utf8).write(to: scan.appendingPathComponent("transforms.json"))
        #expect(throws: (any Error).self) { try ScanReconstructor(scan: scan, loadImage: loader).run() }
    }

    /// Written, read and matched to its model; another model is refused.
    @Test func trainingStateBelongsToItsModel() throws {
        let scan = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: scan, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: scan) }
        var cloud = GaussianCloud(count: 50, shDegree: 2)
        for i in 0..<150 { cloud.positions[i] = Float(i) * 0.013 - 1; cloud.logScales[i] = -3 }
        let sharp = (0..<150).map { -6 - Float($0) * 0.01 }
        let pose = Pose.lookAt(eye: [1, 2, 3], target: .zero)
        try TrainingState(cameras: [.init(image: "images/a.jpg", pose: pose, gain: [0.9, 1, 1.1])], logScales: sharp, result: cloud,
                          reached: 1, steps: 7, seconds: 3).write(to: scan)
        let state = try TrainingState.read(from: scan)
        let restored = try #require(state.restore(GaussianPLY.read(GaussianPLY.write(cloud))))
        #expect(restored.logScales == sharp && restored.positions == cloud.positions)
        let camera = try #require(state.cameras[0].values)
        #expect(camera.pose == pose && camera.gain == [0.9, 1, 1.1])
        cloud.positions[4] += 0.001
        #expect(state.restore(cloud) == nil)
        #expect(!ScanReconstructor.canContinue(scan))
    }

    #if canImport(Metal)
    /// More training starts from the finished model, and a run that brings
    /// nothing leaves the files alone.
    @Test func continuingImprovesOrKeepsTheModel() throws {
        let room = TestRoom(count: 14, turns: 0.5)
        let (scan, loader) = try room.scan(poses: room.poses)
        defer { try? FileManager.default.removeItem(at: scan) }
        var p = ScanReconstructor.Parameters()
        p.workingWidth = 480
        p.align = false
        p.seconds = 1e9
        p.maxSteps = 250
        p.maxSplats = 60_000
        let first = try ScanReconstructor(scan: scan, parameters: p, loadImage: loader).run()
        #expect(ScanReconstructor.canContinue(scan) && first.keptOld == nil)
        let file = scan.appendingPathComponent(ScanReconstructor.resultFile), old = try Data(contentsOf: file)

        // Stopped after the first step: nothing gained, nothing touched.
        let stopped = try ScanReconstructor(scan: scan, parameters: p, loadImage: loader).continueTraining { $0.phase != .training }
        #expect(stopped.cancelled && stopped.keptOld == true)
        #expect(try Data(contentsOf: file) == old)

        let more = try ScanReconstructor(scan: scan, parameters: p, loadImage: loader).continueTraining()
        let before = try #require(more.photosBefore), after = try #require(more.photosAfter)
        #expect(more.keptOld == nil && after > before + 0.1, "\(before) -> \(after)")
        #expect(more.totalSteps == 500 && more.splatsBefore == first.splatsAfter)
        #expect(try Data(contentsOf: file) != old)
        let state = try TrainingState.read(from: scan)
        #expect(state.steps == 500 && state.cameras.count == 14)

        // The model before is kept (E79).
        let versions = ModelVersions.list(scan)
        #expect(versions.map(\.number) == [2, 1] && first.version == 1 && more.version == 2)
        #expect(try Data(contentsOf: versions[1].file) == old)
    }

    /// A short run opens the model, the rest follows in the background (E94)
    /// without a version of its own.
    @Test func backgroundTrainingFinishesAShortRun() throws {
        let room = TestRoom(count: 14, turns: 0.5)
        let (scan, loader) = try room.scan(poses: room.poses)
        defer { try? FileManager.default.removeItem(at: scan) }
        #expect(BackgroundTraining.missing(scan) == nil)
        var p = ScanReconstructor.Parameters()
        p.workingWidth = 480
        p.align = false
        p.seconds = 1e9
        p.maxSteps = 100
        p.maxSplats = 60_000
        let first = try ScanReconstructor(scan: scan, parameters: p, loadImage: loader).run()
        let missing = try #require(BackgroundTraining.missing(scan))
        #expect(abs(missing - (BackgroundTraining.goal - first.seconds)) < 0.01)

        var q = BackgroundTraining.parameters(seconds: missing)
        q.workingWidth = 480
        q.maxSteps = 200
        q.maxSplats = 60_000
        let rest = try ScanReconstructor(scan: scan, parameters: q, loadImage: loader).continueTraining()
        #expect(rest.keptOld == nil && rest.totalSteps == 300 && rest.version == first.version)
        #expect(ModelVersions.list(scan).map(\.number) == [1])
        // Fewer steps than the time allows here, so it is told by hand that it went through.
        #expect(BackgroundTraining.missing(scan) != nil)
        // The app ended during it: with less memory once, then not again.
        #expect(BackgroundTraining.begin(scan)?.parameters.photoMemoryShare == 1)
        #expect(BackgroundTraining.begin(scan)?.parameters.photoMemoryShare == 0.5)
        BackgroundTraining.setRunning(false, scan) // left the app
        #expect(BackgroundTraining.begin(scan) != nil)
        #expect(BackgroundTraining.begin(scan) == nil)
        BackgroundTraining.ended(scan)
        #expect(BackgroundTraining.begin(scan) != nil)
        BackgroundTraining.ended(scan)

        // Memory for half of the photos: the others stay part of the model.
        let all = try TrainingState.read(from: scan).cameras.count, width = rest.width
        // Planned for the 480 px asked for; the test room loads its photos at half of that.
        q.imageBudgetBytes = UInt64((480 * 360 * 4 + TrainingMemory.perPhoto) * all / 2)
        q.maxSteps = 20
        q.minimumGain = -100
        let half = try ScanReconstructor(scan: scan, parameters: q, loadImage: loader).continueTraining()
        #expect(half.photosUsed == all / 2 && half.width == width, "\(half.photosUsed ?? -1) of \(all) photos, \(half.width) of \(width) px")
        #expect(half.keptOld == nil)
        #expect(try TrainingState.read(from: scan).cameras.count == all && !ScanReconstructor.hasNewPhotos(scan))
        // The viewer gives back its memory a moment later: waited for.
        q.imageBudgetBytes = nil
        let asked = Counter(), plenty = 1 << 30
        var waiting = ScanReconstructor(scan: scan, parameters: q, loadImage: loader)
        waiting.freeMemory = { asked.next() < 3 ? 0 : plenty }
        let waited = try waiting.continueTraining()
        #expect(waited.photosUsed == nil && asked.count == 4)
        // The phone needs more than planned: fewer photos instead of a crash.
        let looked = Counter()
        waiting.freeMemory = { plenty }
        waiting.availableMemory = { looked.next() == 2 ? 0 : UInt64(plenty) }
        let fewer = try waiting.continueTraining()
        #expect((fewer.photosUsed ?? all) < all && (fewer.photosUsed ?? 0) * 10 >= all * 3, "\(fewer.photosUsed ?? -1) of \(all)")

        q.imageBudgetBytes = 10_000
        #expect(throws: ScanReconstructor.ReconstructError.self) { try ScanReconstructor(scan: scan, parameters: q, loadImage: loader).continueTraining() }

        try BackgroundTraining.complete(scan)
        #expect(BackgroundTraining.missing(scan) == nil && ScanReconstructor.canContinue(scan))
        #expect(ScanReconstructor.summary(of: scan)?.totalSteps == 360)
    }

    /// Rounds go on while they help, end by themselves, and leave one version (E81).
    @Test func automaticTrainingEndsByItself() throws {
        let room = TestRoom(count: 14, turns: 0.5)
        let (scan, loader) = try room.scan(poses: room.poses)
        defer { try? FileManager.default.removeItem(at: scan) }
        var p = ScanReconstructor.Parameters()
        p.workingWidth = 480
        p.align = false
        p.maxSplats = 60_000
        p.automatic = .init(first: .init(seconds: 1e9, steps: 150), round: .init(seconds: 1e9, steps: 100), minimumGain: 0.2, maxRounds: 12)
        var seen: Set<Int> = []
        // Splats for the viewer (E89): often in the first round, then once per round that helped.
        var models: [(round: Int?, steps: Int, splats: Int)] = []
        p.modelAfter = 0
        p.modelEvery = 0.001
        let s = try ScanReconstructor(scan: scan, parameters: p, loadImage: loader).run {
            if let n = $0.round { seen.insert(n) }
            if let m = $0.model { models.append(($0.round, $0.step, m.packed.count)) }
            return true
        }
        p.modelAfter = nil
        let rounds = try #require(s.rounds)
        #expect(models.count { $0.round == 1 } > 3 && models.allSatisfy { $0.splats > 0 })
        let ends = rounds.indices.map { rounds[...$0].map(\.steps).reduce(0, +) }
        #expect(models.filter { $0.round != 1 }.allSatisfy { ends.contains($0.steps) }, "\(models) \(ends)")
        #expect(models.last?.splats == s.splatsAfter)
        #expect(rounds.count > 1 && rounds.count < 12 && seen == Set(1...rounds.count), "\(rounds)")
        #expect(rounds.dropLast().count == 1 || rounds.dropLast().last!.photos > rounds[0].photos)
        #expect(s.steps == rounds.map(\.steps).reduce(0, +))
        #expect(rounds.allSatisfy { $0.check != nil })
        #expect(ModelVersions.list(scan).count == 1 && s.version == 1)
        #expect(ScanReconstructor.canContinue(scan))
        #expect(try TrainingState.read(from: scan).restore(GaussianPLY.read(contentsOf: #require(ScanReconstructor.result(in: scan)))) != nil)

        // A round without gain at the comparison ends there, and the model before stays (E88).
        var strict = p
        strict.automatic?.checkGain = 99
        let early = try ScanReconstructor(scan: scan, parameters: strict, loadImage: loader).run()
        let last = try #require(early.rounds?.last)
        #expect(early.rounds?.count == 2 && last.early == true && last.steps < 60, "\(last)")
        #expect(early.version == 2 && ModelVersions.list(scan).count == 2 && !early.cancelled)

        // Stopped by hand during the second round: the first one's model is there.
        let stopped = try ScanReconstructor(scan: scan, parameters: p, loadImage: loader).run { ($0.round ?? 0) < 2 }
        #expect(stopped.cancelled && stopped.rounds?.count == 2 && ModelVersions.list(scan).count == 3)
    }

    /// The whole way on a small drifted scan: aligned, sharp from an unseen camera.
    @Test func reconstructsADriftedRoom() throws {
        let room = TestRoom(count: 14, turns: 0.5)
        let (scan, loader) = try room.scan(poses: room.drifted(centimeters: 5))
        defer { try? FileManager.default.removeItem(at: scan) }
        var p = ScanReconstructor.Parameters()
        p.workingWidth = 480 // the test loader halves it
        p.seconds = 1e9
        p.maxSteps = 400
        p.maxSplats = 60_000
        p.previewEvery = 1e-6 // after every step
        var phases: Set<String> = [], previews = 0
        let r = ScanReconstructor(scan: scan, parameters: p, loadImage: loader)
        let summary = try r.run {
            phases.insert($0.phase.rawValue)
            if let picture = $0.preview, picture.width > 0 { previews += 1 }
            return true
        }
        #expect(phases == ["aligning", "placing", "training"] && summary.steps == 400 && !summary.cancelled && summary.note == nil)
        #expect(previews == 400)
        #expect((summary.pixelsAfter ?? 9) < 0.5)
        #expect((summary.psnr ?? 0) > 24, "\(summary)")
        let cloud = try GaussianPLY.read(contentsOf: try #require(ScanReconstructor.result(in: scan)))
        #expect(cloud.count == summary.splatsAfter)
    }

    /// Someone in magenta walks through the room: not in the model, not in the
    /// start points, and the masks are in the dataset.
    @Test func peopleStayOutOfTheModel() throws {
        let room = TestRoom(count: 12, turns: 0.45), (scan, plain) = try room.scan(poses: room.poses)
        defer { try? FileManager.default.removeItem(at: scan) }
        // Another place in every second image.
        func person(_ i: Int) -> (x: Range<Float>, y: Range<Float>)? {
            i % 2 == 0 ? nil : (Float(i) * 0.05..<(Float(i) * 0.05 + 0.2), 0.25..<1)
        }
        for (i, pose) in room.poses.enumerated() {
            guard let r = person(i) else { continue }
            var d = TestRoom.depth(pose)
            for y in 0..<d.height {
                for x in 0..<d.width {
                    let u = (Float(x) + 0.5) / Float(d.width), v = (Float(y) + 0.5) / Float(d.height)
                    if r.x.contains(u), r.y.contains(v) { d.meters[y * d.width + x] = 0.9 - 0.1 * (1 - pow((u - r.x.lowerBound - 0.1) * 10, 2)) }
                }
            }
            try PNGEncoder.gray16(width: d.width, height: d.height, pixels: d.millimeters())
                .write(to: scan.appendingPathComponent(String(format: "depth/frame_%03d.png", i)))
        }
        let loader: ScanReconstructor.ImageLoader = { url, width in
            var image = try plain(url, width)
            let i = Int(url.deletingPathExtension().lastPathComponent.suffix(3))!
            guard i % 2 == 1 else { return image }
            for y in 0..<image.height {
                for x in 0..<image.width {
                    let u = (Float(x) + 0.5) / Float(image.width), v = (Float(y) + 0.5) / Float(image.height)
                    if u >= Float(i) * 0.05, u < Float(i) * 0.05 + 0.2, v >= 0.25 { image[x, y] = [1, 0, 1] }
                }
            }
            return image
        }
        let magenta = PersonDetector { image in
            .init(width: image.width, height: image.height, values: (0..<(image.width * image.height)).map {
                let c = image[$0 % image.width, $0 / image.width]
                return c.y < 0.1 && c.x > 0.9 ? 255 : 0
            })
        }
        func magentaShare(_ colors: [SIMD3<Float>]) -> Double { Double(colors.count { min($0.x, $0.z) - $0.y > 0.35 }) / Double(max(1, colors.count)) }
        func modelShare() throws -> Double {
            let c = try GaussianPLY.read(contentsOf: try #require(ScanReconstructor.result(in: scan)))
            return magentaShare((0..<c.count).map { i in SIMD3(c.shDC[i * 3], c.shDC[i * 3 + 1], c.shDC[i * 3 + 2]) * 0.2820948 + 0.5 })
        }
        var p = ScanReconstructor.Parameters()
        p.workingWidth = 320
        p.seconds = 1e9
        p.maxSteps = 120
        p.maxSplats = 40_000
        p.align = false
        p.personDetector = magenta
        var phases: [String] = []
        let summary = try ScanReconstructor(scan: scan, parameters: p, loadImage: loader).run { phases.append($0.phase.rawValue); return true }
        #expect(phases.first == "masking" && summary.imagesWithPeople == 6 && summary.peopleNote == nil)
        #expect(try modelShare() == 0)
        let points = try #require(PLYWriter.readPointCloud(Data(contentsOf: scan.appendingPathComponent("sparse_pc.ply"))))
        #expect(points.count > 1000)
        #expect(magentaShare(points.map { SIMD3(Float($0.color.x), Float($0.color.y), Float($0.color.z)) / 255 }) == 0)

        // Found once is enough.
        p.maxSteps = 5
        phases = []
        #expect(try ScanReconstructor(scan: scan, parameters: p, loadImage: loader).run { phases.append($0.phase.rawValue); return true }.imagesWithPeople == 6)
        #expect(!phases.contains("masking"))

        // Switched off: the masks go, the person comes.
        p.hidePeople = false
        #expect(try ScanReconstructor(scan: scan, parameters: p, loadImage: loader).run().imagesWithPeople == nil)
        #expect(ScanDatasetReader.imagesWithPeople(root: scan) == nil)
        #expect(try modelShare() > 0.01)

        // A detector that fails costs the masks, not the model.
        p.hidePeople = true
        p.personDetector = PersonDetector { _ in throw PersonDetector.DetectorError.noResult }
        let failed = try ScanReconstructor(scan: scan, parameters: p, loadImage: loader).run()
        #expect(failed.peopleNote != nil && failed.imagesWithPeople == nil && failed.steps == 5)
    }

    /// A scan that does not fit gets coarser splats everywhere, not a bare end.
    @Test func placementFitsTheWholeScan() throws {
        let room = TestRoom(count: 14, turns: 0.5)
        let (scan, loader) = try room.scan(poses: room.poses)
        defer { try? FileManager.default.removeItem(at: scan) }
        let frames = try ScanDatasetReader.frames(root: scan)
        var p = ScanReconstructor.Parameters()
        p.placementWidth = 640
        p.maxSplats = 1_000_000
        let free = try ScanReconstructor(scan: scan, parameters: p, loadImage: loader).place(frames)
        p.maxSplats = free.count / 2
        var steps: [Double] = []
        let limited = try ScanReconstructor(scan: scan, parameters: p, loadImage: loader).place(frames) { steps.append($0); return true }
        #expect(limited.count < free.count / 2 && limited.count > free.count / 10, "\(limited.count) of \(free.count)")
        #expect(steps == steps.sorted() && steps.last == 1)
        #expect(ScanReconstructor.coarserPlacement(960, reached: 0.25) == 480)
        #expect(ScanReconstructor.coarserPlacement(960, reached: 0.98) == 768)
        #expect(ScanReconstructor.coarserPlacement(400, reached: 0.1) == ScanReconstructor.coarsestPlacement)
    }

    /// Objects start with finer splats than rooms (E77).
    @Test func objectsGetFinerSplats() throws {
        let room = TestRoom(count: 4, turns: 0.1)
        let (scan, loader) = try room.scan(poses: room.poses)
        defer { try? FileManager.default.removeItem(at: scan) }
        let file = scan.appendingPathComponent("transforms.json")
        func detail(_ mode: ScanMode) throws -> Float? {
            var json = try #require(try JSONSerialization.jsonObject(with: Data(contentsOf: file)) as? [String: Any])
            var meta = json["livesplat"] as? [String: Any] ?? [:]
            meta["mode"] = mode.rawValue
            json["livesplat"] = meta
            try JSONSerialization.data(withJSONObject: json).write(to: file)
            #expect(ScanDatasetReader.mode(root: scan) == mode)
            return ScanReconstructor(scan: scan, parameters: .init(), loadImage: loader).detail
        }
        #expect(try detail(.room) == nil && detail(.facade) == nil && detail(.component) == 0.001)
        var densifier = SplatDensifier()
        densifier.refine(to: 0.001)
        #expect(densifier.splitScale == 0.001 && densifier.growth == 0.3 && densifier.gradientThreshold == 0.0001)
        #expect(ScanReconstructor.placementWidth(for: .room) == 960 && ScanReconstructor.placementWidth(for: .component) == 1920)
    }

    @Test func cancelKeepsTheResultSoFar() throws {
        let room = TestRoom(count: 6, turns: 0.25)
        let (scan, loader) = try room.scan(poses: room.poses)
        defer { try? FileManager.default.removeItem(at: scan) }
        var p = ScanReconstructor.Parameters()
        p.workingWidth = 320
        p.align = false
        let r = ScanReconstructor(scan: scan, parameters: p, loadImage: loader)
        let summary = try r.run { $0.phase != .training }
        #expect(summary.cancelled && summary.steps > 0 && ScanReconstructor.result(in: scan) != nil)
    }
    #endif
}

/// Counts calls from a sendable closure.
private final class Counter: @unchecked Sendable {
    private let lock = NSLock()
    private(set) var count = 0
    func next() -> Int { lock.withLock { count += 1; return count - 1 } }
}
