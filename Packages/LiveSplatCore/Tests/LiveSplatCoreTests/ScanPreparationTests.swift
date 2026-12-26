import Foundation
import Testing
@testable import LiveSplatCore

/// Masks and features from the time of the scan (E96) lead to the same model.
@Suite struct ScanPreparationTests {
    final class Counter: @unchecked Sendable {
        private let lock = NSLock()
        private var n = 0
        var count: Int { lock.withLock { n } }
        func add() { lock.withLock { n += 1 } }
    }

    /// Finds "a person" in the left half of some photos: wall and floor together, a flat one would be a picture.
    static func detector(_ calls: Counter) -> PersonDetector {
        PersonDetector { image in
            calls.add()
            let w = image.width / 4, h = image.height / 4, there = image[image.width / 2, image.height / 2].x < image[image.width / 4, image.height / 2].x
            return .init(width: w, height: h, values: (0..<(w * h)).map { there && $0 % w < w / 2 ? 255 : 0 })
        }
    }

    @Test func preparedScanGivesTheSame() throws {
        let room = TestRoom(count: 14, turns: 0.5)
        let (plain, loader) = try room.scan(poses: room.drifted(centimeters: 3)), (ready, _) = try room.scan(poses: room.drifted(centimeters: 3))
        defer { for s in [plain, ready] { try? FileManager.default.removeItem(at: s) } }
        let frames = try ScanDatasetReader.frames(root: ready)

        let calls = Counter(), preparation = ScanPreparation(scan: ready, detector: Self.detector(calls), loadImage: loader, rest: { false })
        // The last two photos are not reached any more.
        for f in frames.dropLast(2) { preparation.add(f) }
        while preparation.counts.people < 12 { Thread.sleep(forTimeInterval: 0.01) }
        preparation.stop()
        #expect(preparation.counts.people == 12 && preparation.counts.features == 12 && calls.count == 12)

        let fresh = Counter()
        var p = ScanReconstructor.Parameters()
        let a = ScanReconstructor(scan: plain, parameters: p, loadImage: loader)
        p.preparation = preparation
        let b = ScanReconstructor(scan: ready, parameters: p, loadImage: loader)
        let people = try a.maskPeople(detector: Self.detector(fresh))
        #expect(try b.maskPeople(detector: Self.detector(calls)) == people)
        #expect(people > 0 && people < 14, "\(people)")
        #expect(fresh.count == 14 && calls.count == 14, "only the two missing ones were searched")
        let masks = try ScanDatasetReader.frames(root: plain).map(\.maskPath)
        #expect(try ScanDatasetReader.frames(root: ready).map(\.maskPath) == masks)
        for path in masks.compactMap({ $0 }) {
            #expect(try Data(contentsOf: plain.appendingPathComponent(path)) == Data(contentsOf: ready.appendingPathComponent(path)))
        }

        let old = try #require(try a.align()), new = try #require(try b.align())
        #expect(old.prepared == 0 && new.prepared == 12)
        #expect(abs(room.error(new.poses).median - room.error(old.poses).median) < 0.001 && abs(new.pixelsAfter - old.pixelsAfter) < 0.05,
                "\(room.error(old.poses)) \(room.error(new.poses)) \(old.pixelsAfter) \(new.pixelsAfter)")
    }

    @Test func featuresOnlyForTheSameCircumstances() throws {
        let room = TestRoom(count: 10, turns: 0.4)
        let (scan, loader) = try room.scan(poses: room.poses)
        defer { try? FileManager.default.removeItem(at: scan) }
        var frames = try ScanDatasetReader.frames(root: scan)
        let hot = ScanPreparation(scan: scan, detector: nil, loadImage: loader, rest: { true })
        for f in frames { hot.add(f) }
        hot.stop()
        #expect(hot.counts.features == 0)

        let calm = ScanPreparation(scan: scan, detector: nil, loadImage: loader, rest: { false })
        for f in frames { calm.add(f) }
        while calm.counts.features < 10 { Thread.sleep(forTimeInterval: 0.01) }
        calm.stop()
        #expect(calm.counts.people == 0 && calm.mask(frames[0]) == nil)
        let f = try #require(calm.features(frames[0]))
        #expect(f.fits(patch: f.patch, pose: frames[0].cameraToWorld) && !f.fits(patch: f.patch * 1.1, pose: frames[0].cameraToWorld))
        #expect(!f.fits(patch: f.patch, pose: Pose.exp(rotation: [0, 0.1, 0], translation: .zero) * frames[0].cameraToWorld))
        // Someone was found in the photo later: the features may lie on them.
        frames[0].maskPath = "masks/a.png"
        #expect(calm.features(frames[0]) == nil)

        ScanPreparation.keep(calm)
        #expect(ScanPreparation.take(for: scan) === calm && ScanPreparation.take(for: scan) == nil)
        ScanPreparation.keep(calm)
        #expect(ScanPreparation.take(for: scan.appendingPathComponent("other")) == nil && ScanPreparation.take(for: scan) == nil)

        // The scan was given up: nothing more is done for it.
        let left = ScanPreparation(scan: scan, detector: nil, loadImage: loader, rest: { false })
        ScanPreparation.keep(left)
        ScanPreparation.keep(nil)
        left.add(frames[1])
        left.stop()
        #expect(left.counts.features == 0 && ScanPreparation.take(for: scan) == nil)
    }
}
