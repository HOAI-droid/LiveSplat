import Testing
@testable import LiveSplatCore

@Suite struct MotionResolutionTests {
    /// iPhone 16 Pro screen; the first device run took 50 to 82 ms at full size.
    let pixels = 1206 * 2622

    @Test func coarserWhenSlowSharpWhenFast() {
        var m = MotionResolution()
        #expect(m.factor == 1)
        m.update(secondsPerPixel: 0, fullPixels: pixels)
        #expect(m.factor == 1)
        m.update(secondsPerPixel: 0.05 / Double(pixels), fullPixels: pixels)
        #expect(m.factor == 0.5)
        m.update(secondsPerPixel: 0.02 / Double(pixels), fullPixels: pixels)
        #expect(m.factor == 0.6)
        m.update(secondsPerPixel: 0.005 / Double(pixels), fullPixels: pixels)
        #expect(m.factor == 1)
    }

    @Test func doesNotFlipBetweenSteps() {
        var m = MotionResolution()
        m.update(secondsPerPixel: 0.0135 / Double(pixels), fullPixels: pixels)
        #expect(m.factor == 0.75)
        // Slightly below the target is not enough reserve for the finer step.
        m.update(secondsPerPixel: 0.0125 / Double(pixels), fullPixels: pixels)
        #expect(m.factor == 0.75)
        m.update(secondsPerPixel: 0.0100 / Double(pixels), fullPixels: pixels)
        #expect(m.factor == 1)
    }

    /// Photo detail goes only where the coarsest picture is still too slow.
    @Test func photosGiveWayToASmoothPicture() {
        var m = MotionResolution()
        #expect(m.photos > 0)
        var frame = 0
        func move(_ seconds: Double, since: Double = 1) { frame += 1; m.moved(seconds: seconds, frame: frame, since: since) }
        for _ in 0..<10 { move(0.05) }
        #expect(m.photos > 0) // a coarser picture comes first
        m.update(secondsPerPixel: 0.05 / 3e6, fullPixels: 3_000_000)
        #expect(m.factor == 0.5)
        for s in [0.05, 0.05, 0.01, 0.05, 0.05] { move(s) }
        // The same picture again, and the sharp ones at the start of a movement, do not count.
        for _ in 0..<10 { m.moved(seconds: 0.05, frame: frame, since: 1) }
        for _ in 0..<10 { move(0.05, since: 0.1) }
        #expect(m.photos > 0)
        move(0.05)
        #expect(m.photos == 0)
    }
}
