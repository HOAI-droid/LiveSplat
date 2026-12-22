import Foundation
import Testing
@testable import BenchKit
import LiveSplatCore

@Suite struct PoseConsistencyTests {
    @Test func exactPosesAgreeAndAJumpStandsOut() {
        var frames = SyntheticRoom.frames(count: 24)
        let clean = PoseConsistency.check(frames)
        #expect(!clean.consecutive.isEmpty)
        #expect((clean.consecutive.map(\.median).max() ?? 1) < 0.01)

        // Frame 10 shifted 10 cm sideways, as after a relocalization jump.
        frames[10].pose.translation += SIMD3(0.1, 0, 0)
        let jumped = PoseConsistency.check(frames)
        let worst = jumped.consecutive.max { $0.median < $1.median }!
        #expect([9, 10].contains(worst.to) || [10, 11].contains(worst.from))
        #expect(worst.median > 0.02)
    }
}
