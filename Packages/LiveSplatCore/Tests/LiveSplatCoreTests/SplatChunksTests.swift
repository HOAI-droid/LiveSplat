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

    /// Straight from the memory of a training (E89) comes the same as from a cloud.
    @Test(arguments: [2, 1, 0]) func packsARunningTraining(degree: Int) {
        var cloud = randomCloud(1500, degree: 2, seed: 7)
        cloud.normalizeRotations()
        let rest = cloud.restCoefficients * 3, stride = 14 + rest
        var memory = [Float](repeating: 0, count: cloud.count * stride)
        for i in 0..<cloud.count {
            for k in 0..<3 {
                memory[i * stride + k] = cloud.positions[i * 3 + k]
                memory[i * stride + 3 + k] = cloud.logScales[i * 3 + k]
                memory[i * stride + 11 + k] = cloud.shDC[i * 3 + k]
            }
            for k in 0..<4 { memory[i * stride + 6 + k] = cloud.rotations[i * 4 + k] }
            memory[i * stride + 10] = cloud.logitOpacities[i]
            for k in 0..<rest { memory[i * stride + 14 + k] = cloud.shRest[i * rest + k] }
        }
        let live = memory.withUnsafeBufferPointer { PreparedSplats(interleaved: $0.baseAddress!, stride: stride, count: cloud.count, shDegree: degree) }
        var less = GaussianCloud(count: cloud.count, shDegree: degree)
        less.positions = cloud.positions
        less.logScales = cloud.logScales
        less.rotations = cloud.rotations
        less.logitOpacities = cloud.logitOpacities
        less.shDC = cloud.shDC
        let keep = less.restCoefficients * 3
        for i in 0..<cloud.count { for k in 0..<keep { less.shRest[i * keep + k] = cloud.shRest[i * rest + k] } }
        let reference = PreparedSplats(less)
        #expect(live.packed.core == reference.packed.core && live.packed.rest == reference.packed.rest)
        #expect(live.packed.count == cloud.count && live.packed.shDegree == degree)
        #expect(live.chunks == reference.chunks && live.entrance == reference.entrance)
        #expect(live.outline(100).count <= 100 && live.outline(100).position(1) == live.packed.position(15))
    }

    @Test func strayPositionsDoNotCrash() {
        var cloud = Self.room(10)
        cloud.positions[0] = .nan
        cloud.positions[4] = 1e30
        cloud.positions[8] = -.infinity
        let (ordered, chunks) = SplatChunks.build(cloud)
        #expect(ordered.count == 10 && chunks.count == 10)
    }

    /// Little memory: first without the finer colors, then no view at all.
    @Test func liveViewLeavesMemoryToTheTraining() {
        let mb: UInt64 = 1 << 20
        #expect(PreparedSplats.bytes(count: 1_000_000, shDegree: 2) == 224_000_000)
        #expect(PreparedSplats.affordableDegree(count: 1_000_000, shDegree: 2, free: 700 * mb) == 2)
        #expect(PreparedSplats.affordableDegree(count: 1_000_000, shDegree: 2, free: 600 * mb) == 0)
        #expect(PreparedSplats.affordableDegree(count: 1_000_000, shDegree: 2, free: 450 * mb) == nil)
    }

    @Test func sourceSearchMatchesTheTable() {
        let table: [UInt32] = [0, 10, 5, 40, 7, 100]
        #expect((0..<10).map { SplatChunks.source(slot: $0, table: table) } == [10, 11, 12, 13, 14, 40, 41, 100, 101, 102])
        #expect(SplatChunks.source(slot: 3, table: []) == 3)
    }
}
