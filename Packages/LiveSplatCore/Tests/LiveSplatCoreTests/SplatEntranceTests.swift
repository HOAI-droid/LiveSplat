import Foundation
import Testing
@testable import LiveSplatCore

/// Falling splats (E90) and the training that waits for people looking around (E89).
@Suite struct SplatEntranceTests {
    @Test func everySplatLandsExactlyInItsPlace() {
        let entrance = SplatEntrance(floor: -1, height: 2.5)
        for i in 0..<2000 {
            let y = Float(i % 50) / 10 - 2 // also below the floor and above the top
            let before = entrance.state(y: y, index: i, time: 0), after = entrance.state(y: y, index: i, time: SplatEntrance.duration)
            #expect(before.lift == entrance.drop && before.opacity == 0)
            #expect(after.lift == 0 && after.size == 1 && after.opacity == 1)
            var last = before.lift
            for step in 1...36 {
                let now = entrance.state(y: y, index: i, time: Float(step) * 0.05)
                #expect(now.lift <= last && now.lift >= 0)
                last = now.lift
            }
        }
    }

    /// The model grows from the floor to the ceiling, not all at once.
    @Test func theLowestLandFirst() {
        let entrance = SplatEntrance(floor: 0, height: 2)
        func landed(_ y: Float, _ time: Float) -> Int { (0..<1000).count { entrance.state(y: y, index: $0, time: time).lift == 0 } }
        #expect(landed(0, 0.8) > 400 && landed(2, 0.8) == 0)
        #expect(landed(0, 1.3) == 1000 && landed(2, 1.5) < 600)
        let chances = (0..<4000).map(SplatEntrance.chance)
        #expect(chances.allSatisfy { $0 >= 0 && $0 < 1 } && abs(chances.reduce(0, +) / 4000 - 0.5) < 0.02)
    }

    @Test func floorIgnoresOutliers() {
        let heights = (0..<10_000).map { i in i % 500 == 0 ? Float(-40) : Float(i % 100) / 50 }
        let entrance = SplatEntrance(count: heights.count) { heights[$0] }
        #expect(abs(entrance.floor) < 0.1 && abs(entrance.height - 2) < 0.2 && entrance.drop <= 3)
        #expect(SplatEntrance(count: 0) { _ in 0 }.height > 0)
    }

    /// Splats on their way down come into view from chunks above or below it.
    @Test func fallingSplatsAreNotCulled() {
        let (cloud, chunks) = SplatChunks.build(SplatChunksTests.room(4000))
        let entrance = SplatEntrance(count: cloud.count) { cloud.position($0).y }
        let camera = OrbitCamera(target: SIMD3(0.5, 3.5, -0.3), distance: 0.5, yaw: 0.4, pitch: -0.5).renderCamera(width: 300, height: 400)
        let (table, visible) = chunks.visibleRanges(camera: camera, lift: entrance.drop)
        let shown = Set((0..<visible).map { SplatChunks.source(slot: $0, table: table) })
        #expect(visible > chunks.visibleRanges(camera: camera).visible)
        for time in stride(from: Float(0.2), to: 1.8, by: 0.4) {
            var falling = cloud
            for i in 0..<cloud.count { falling.positions[i * 3 + 1] += entrance.state(y: cloud.position(i).y, index: i, time: time).lift }
            for i in 0..<cloud.count {
                guard let p = Projection.project(cloud: falling, index: i, camera: camera) else { continue }
                if p.center.x >= 0, p.center.y >= 0, p.center.x <= 300, p.center.y <= 400 { #expect(shown.contains(i)) }
            }
        }
    }

    @Test func trainingWaitsForPeopleLookingAround() {
        final class Log: @unchecked Sendable { let lock = NSLock(); var events: [Bool] = [] }
        let log = Log(), clock = ContinuousClock()
        let control = RunControl { value in log.lock.withLock { log.events.append(value) } }
        #expect(control.proceed() && log.events.isEmpty)
        control.hold(0.3)
        let waited = clock.measure { #expect(control.proceed()) }
        #expect(waited > .milliseconds(250) && waited < .seconds(5) && log.events == [true, false])
        // Stopping ends the waiting at once, also in the background.
        control.hold(60)
        control.setPaused(true)
        DispatchQueue.global().asyncAfter(deadline: .now() + 0.2) { control.stop() }
        let stopped = clock.measure { #expect(!control.proceed()) }
        #expect(stopped < .seconds(20))
    }
}
