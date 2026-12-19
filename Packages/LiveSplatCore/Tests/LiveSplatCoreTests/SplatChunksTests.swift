import Foundation
import Testing
@testable import LiveSplatCore

@Suite struct SplatChunksTests {
    static func room(_ n: Int) -> GaussianCloud {
        var rng = SplitMix(seed: 9)
        var c = GaussianCloud(count: n, shDegree: 0)
        for i in 0..<n {
            c.positions[i * 3] = rng.uniform(-6, 6)
            c.positions[i * 3 + 1] = rng.uniform(0, 3)
            c.positions[i * 3 + 2] = rng.uniform(-6, 6)
            for a in 0..<3 { c.logScales[i * 3 + a] = log(rng.uniform(0.005, 0.1)) }
            c.rotations[i * 4 + 3] = 1
            c.logitOpacities[i] = 1
        }
        return c
    }

    @Test func reorderKeepsEverySplatOnce() {
        let cloud = Self.room(3000)
        let (ordered, chunks) = SplatChunks.build(cloud, size: 2)
        #expect(ordered.count == cloud.count && chunks.count == cloud.count)
        #expect(chunks.chunks.first?.range.lowerBound == 0 && chunks.chunks.last?.range.upperBound == cloud.count)
        for (a, b) in zip(chunks.chunks, chunks.chunks.dropFirst()) { #expect(a.range.upperBound == b.range.lowerBound) }
        #expect(chunks.chunks.count == 6 * 2 * 6)
        let before = (0..<cloud.count).map { cloud.position($0) }.map { [$0.x, $0.y, $0.z] }.sorted { $0.lexicographicallyPrecedes($1) }
        let after = (0..<ordered.count).map { ordered.position($0) }.map { [$0.x, $0.y, $0.z] }.sorted { $0.lexicographicallyPrecedes($1) }
        #expect(before == after)
    }

    @Test func cullingNeverDropsAProjectedSplat() {
        let (cloud, chunks) = SplatChunks.build(Self.room(4000))
        for (yaw, pitch) in [(Float(0), Float(0.1)), (1.2, 0.3), (2.8, -0.2), (-1.9, 0.6)] {
            var orbit = OrbitCamera(target: SIMD3(0.5, 1.2, -0.3), distance: 0.5)
            orbit.yaw = yaw
            orbit.pitch = pitch
            let camera = orbit.renderCamera(width: 400, height: 300)
            let (table, visible) = chunks.visibleRanges(camera: camera)
            #expect(visible < cloud.count, "camera inside the room sees only part of it")
            var shown = Set<Int>()
            for slot in 0..<visible { shown.insert(SplatChunks.source(slot: slot, table: table)) }
            #expect(shown.count == visible)
            for i in 0..<cloud.count {
                guard let p = Projection.project(cloud: cloud, index: i, camera: camera) else { continue }
                let onScreen = p.center.x + p.radius >= 0 && p.center.y + p.radius >= 0 && p.center.x - p.radius <= 400 && p.center.y - p.radius <= 300
                if onScreen { #expect(shown.contains(i), "splat \(i) on screen but culled") }
            }
        }
    }

    @Test func sourceSearchMatchesTheTable() {
        let table: [UInt32] = [0, 10, 5, 40, 7, 100]
        #expect((0..<10).map { SplatChunks.source(slot: $0, table: table) } == [10, 11, 12, 13, 14, 40, 41, 100, 101, 102])
        #expect(SplatChunks.source(slot: 3, table: []) == 3)
    }
}
