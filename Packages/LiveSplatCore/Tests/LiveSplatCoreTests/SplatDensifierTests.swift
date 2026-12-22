import Foundation
import Testing
@testable import LiveSplatCore

@Suite struct SplatDensifierTests {
    private func splat(_ p: SIMD3<Float>, scale: SIMD3<Float>, opacity: Float) -> [Float] {
        [p.x, p.y, p.z, log(scale.x), log(scale.y), log(scale.z), 0, 0, 0, 1, GaussianCloud.logit(opacity), 0, 0, 0]
    }

    @Test func removesFaintAndHugeSplats() {
        var data = splat(.zero, scale: .init(repeating: 0.01), opacity: 0.9) + splat(.zero, scale: .init(repeating: 0.01), opacity: 0.001)
            + splat(.zero, scale: [2, 0.01, 0.01], opacity: 0.9) + splat([.nan, 0, 0], scale: .init(repeating: 0.01), opacity: 0.9)
        var rng = SplitMix64(seed: 1)
        let r = SplatDensifier().plan(params: &data, count: 4, stride: 14, grow: false, gradient: { _ in 1 }, random: &rng).0
        #expect(r.source == [0])
        #expect(r.removed == 3 && r.firstNew == 1)
    }

    @Test func splitsLargeAndClonesSmallWhereTheGradientIsHigh() {
        var data = splat([1, 0, 0], scale: [0.1, 0.02, 0.01], opacity: 0.8) + splat([5, 0, 0], scale: .init(repeating: 0.003), opacity: 0.8)
            + splat([9, 0, 0], scale: .init(repeating: 0.003), opacity: 0.8)
        var d = SplatDensifier()
        d.growth = 1
        var rng = SplitMix64(seed: 1)
        let (r, children) = d.plan(params: &data, count: 3, stride: 14, grow: true, gradient: { $0 < 2 ? 0.01 : 0 }, random: &rng)
        #expect(r.split == 1 && r.cloned == 1)
        #expect(Set(r.source.suffix(2)) == [0, 1])
        // The halves lie on both sides of the old center, along its long axis.
        let first = r.source[3] == 0 ? 0 : 14
        #expect(abs((data[0] + children[first]) / 2 - 1) < 1e-5 && children[first] > data[0] + 0.1)
        // Two clones cover as much as the original did.
        let a = 1 / (1 + exp(-data[14 + 10]))
        #expect(abs(1 - (1 - a) * (1 - a) - 0.8) < 1e-3)
    }

    @Test func respectsTheBudget() {
        var data = (0..<100).flatMap { splat([Float($0), 0, 0], scale: .init(repeating: 0.003), opacity: 0.8) }
        var d = SplatDensifier()
        d.maxSplats = 105
        d.growth = 1
        var rng = SplitMix64(seed: 1)
        #expect(d.plan(params: &data, count: 100, stride: 14, grow: true, gradient: { _ in 1 }, random: &rng).0.source.count == 105)
    }
}
