import Foundation
import Testing
@testable import LiveSplatCore

/// What fits into memory is known before the photos are loaded (E97).
@Suite struct TrainingMemoryTests {
    /// The report of 26.12.2026: 266 photos, viewer open, 994 MB used, 3376 MB allowed.
    @Test func theRunThatEndedTheAppFits() {
        let mb = 1 << 20, splats = 1_110_000, pixels = 960 * 720, photo = pixels * 4
        let free = TrainingMemory.free(available: UInt64(2150 * mb), used: UInt64(1226 * mb))
        let room = TrainingMemory.photos(splats: splats, pixels: pixels, free: free), count = min(266, room / photo)
        #expect(count >= 106 && count < 266, "\(count)")
        let peak = 1226 * mb + splats * TrainingMemory.perSplat + pixels * TrainingMemory.perPixel + TrainingMemory.fixed + count * photo
        #expect(peak <= Int(SplatBudget.peakCeilingBytes))
        #expect(TrainingMemory.photos(splats: 3_000_000, pixels: pixels, free: free) == 0)
    }

    @Test func spreadsEvenly() {
        #expect(TrainingMemory.spread(3, of: 9) == [1, 4, 7] && TrainingMemory.spread(5, of: 3) == [0, 1, 2])
        let some = TrainingMemory.spread(113, of: 266)
        #expect(Set(some).count == 113 && some.last! < 266 && zip(some, some.dropFirst()).allSatisfy { (2...3).contains($1 - $0) })
    }

    @Test func fileIsTheSameAsTheData() throws {
        var cloud = GaussianCloud(count: 70_000, shDegree: 1)
        for i in cloud.positions.indices { cloud.positions[i] = Float(i) * 0.25 }
        for i in cloud.shRest.indices { cloud.shRest[i] = Float(i % 91) }
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".ply")
        defer { try? FileManager.default.removeItem(at: url) }
        for _ in 0..<2 { try GaussianPLY.write(cloud, to: url) } // new, then replaced
        let data = GaussianPLY.write(cloud)
        #expect(try Data(contentsOf: url) == data)
        let back = try GaussianPLY.read(data)
        #expect(back.positions == cloud.positions && back.shRest == cloud.shRest)
        #expect(!FileManager.default.fileExists(atPath: url.path + ".part"))
    }
}
