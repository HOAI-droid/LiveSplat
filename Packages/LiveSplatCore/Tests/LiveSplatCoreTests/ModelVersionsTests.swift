import Foundation
import Testing
@testable import LiveSplatCore

@Suite struct ModelVersionsTests {
    private func scan() throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    private func summary(_ version: Int?, splats: Int) throws -> Data {
        var s = ScanReconstructor.Summary(steps: 1, seconds: 2, keyframes: 3, width: 4, splatsBefore: 5, splatsAfter: splats, psnr: nil,
                                          cancelled: false, placeSeconds: 0)
        s.version = version
        return try JSONEncoder().encode(s)
    }

    /// Puts a model where a run leaves it.
    private func store(_ content: String, version: Int?, in scan: URL, state: Bool = true) throws {
        try Data(content.utf8).write(to: scan.appendingPathComponent(ScanReconstructor.resultFile))
        try summary(version, splats: content.count).write(to: scan.appendingPathComponent(ScanReconstructor.summaryFile))
        if state { try Data("state \(content)".utf8).write(to: scan.appendingPathComponent(TrainingState.file)) }
    }

    private func current(_ scan: URL) throws -> String { try String(contentsOf: scan.appendingPathComponent(ScanReconstructor.resultFile), encoding: .utf8) }

    @Test func oldModelsMoveAsideAndComeBack() throws {
        let scan = try scan()
        defer { try? FileManager.default.removeItem(at: scan) }
        #expect(ModelVersions.list(scan).isEmpty && ModelVersions.next(scan) == 1)
        try ModelVersions.archiveCurrent(scan) // nothing there, nothing happens

        // From before versions existed: no number, still the first.
        try store("one", version: nil, in: scan)
        #expect(ModelVersions.next(scan) == 2)
        try ModelVersions.archiveCurrent(scan)
        #expect(ScanReconstructor.result(in: scan) == nil)
        try store("second", version: 2, in: scan)
        try ModelVersions.archiveCurrent(scan)
        try store("third", version: 3, in: scan, state: false)

        var all = ModelVersions.list(scan)
        #expect(all.map(\.number) == [3, 2, 1] && all.map(\.isCurrent) == [true, false, false])
        #expect(all.map { $0.summary?.splatsAfter } == [5, 6, 3] && all[1].bytes > 6)
        #expect(all.allSatisfy { FileManager.default.fileExists(atPath: $0.file.path) })

        // Back to the first, with its training state; the third keeps its number.
        try ModelVersions.activate(1, scan: scan)
        #expect(try current(scan) == "one" && ScanReconstructor.canContinue(scan))
        all = ModelVersions.list(scan)
        #expect(Set(all.map(\.number)) == [1, 2, 3] && ModelVersions.next(scan) == 4)
        #expect(all.filter(\.isCurrent).count == 1)
        try ModelVersions.activate(3, scan: scan)
        #expect(try current(scan) == "third" && !ScanReconstructor.canContinue(scan), "the third has no training state")

        try ModelVersions.delete(2, scan: scan)
        #expect(ModelVersions.list(scan).count == 2)
        #expect(throws: (any Error).self) { try ModelVersions.activate(2, scan: scan) }
        #expect(try current(scan) == "third")
    }

    /// The first model has no number of its own; bringing it back must not
    /// give it the number of another.
    @Test func neverOverwritesACompleteVersion() throws {
        let scan = try scan()
        defer { try? FileManager.default.removeItem(at: scan) }
        try store("a", version: 1, in: scan)
        try ModelVersions.archiveCurrent(scan)
        try store("b", version: 1, in: scan) // same number, copied from elsewhere
        try ModelVersions.archiveCurrent(scan)
        #expect(ModelVersions.list(scan).map(\.number) == [2, 1])
    }

    @Test func sharedDatasetLeavesThemOut() {
        #expect(ScanStorage.isPrivate("versions/1/trained_splats.ply") && ScanStorage.isPrivate("reports/2026.json"))
        #expect(!ScanStorage.isPrivate("images/frame_00001.jpg") && !ScanStorage.isPrivate("trained_splats.ply"))
    }
}
