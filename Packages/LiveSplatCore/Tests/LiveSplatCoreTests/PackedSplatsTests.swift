import Foundation
import Testing
@testable import LiveSplatCore

@Suite struct PackedSplatsTests {
    @Test func halfConversionMatchesKnownValues() {
        #expect(halfBits(1) == 0x3C00 && halfBits(-2) == 0xC000 && halfBits(0.5) == 0x3800)
        #expect(halfBits(65504) == 0x7BFF && halfBits(1e6) == 0x7C00 && halfBits(0) == 0)
        #expect(halfBits(5.960_464_5e-8) == 1) // smallest subnormal
        #expect(floatFromHalf(0x3555) == 0.333_251_95)
        // Round trip over every finite half.
        for h in UInt16(0)...0x7BFF { #expect(halfBits(floatFromHalf(h)) == h) }
        // Ties go to even: 1 + 2^-11 lies between 1 and 1 + 2^-10.
        #expect(halfBits(1 + 1.0 / 2048) == 0x3C00)
        #expect(halfBits(1 + 3.0 / 2048) == 0x3C02)
    }

    @Test func unpackStaysWithinHalfPrecision() {
        let cloud = randomCloud(500, degree: 3, seed: 4)
        let packed = PackedSplats(cloud)
        #expect(packed.bytes == 500 * (32 + 45 * 2))
        let back = packed.unpacked()
        #expect(back.positions == cloud.positions)
        for k in cloud.logScales.indices { #expect(abs(back.logScales[k] - cloud.logScales[k]) <= abs(cloud.logScales[k]) * 1e-3 + 1e-4) }
        for k in cloud.shDC.indices { #expect(abs(back.shDC[k] - cloud.shDC[k]) <= abs(cloud.shDC[k]) * 1e-3 + 1e-4) }
        for k in cloud.shRest.indices { #expect(abs(back.shRest[k] - cloud.shRest[k]) <= abs(cloud.shRest[k]) * 1e-3 + 1e-4) }
        for i in 0..<cloud.count {
            #expect(abs(back.opacity(i) - cloud.opacity(i)) < 1e-3)
            var q = cloud.rotation(i)
            q /= (q * q).sum().squareRoot()
            #expect(abs(abs((q * back.rotation(i)).sum()) - 1) < 2e-3)
        }
    }

    @Test func packedImageMatchesFullPrecision() {
        let cloud = SplatChunksTests.room(2000)
        var orbit = OrbitCamera(target: SIMD3(0.5, 1.2, -0.3), distance: 0.5)
        orbit.yaw = 0.7
        let camera = orbit.renderCamera(width: 96, height: 72)
        let a = CPURasterizer.render(cloud, camera: camera).pixels
        let b = CPURasterizer.render(PackedSplats(cloud).unpacked(), camera: camera).pixels
        let mean = zip(a, b).map { abs($0 - $1) }.reduce(0, +) / Float(a.count)
        #expect(mean < 1.0 / 255, "mean difference \(mean)")
    }
}
