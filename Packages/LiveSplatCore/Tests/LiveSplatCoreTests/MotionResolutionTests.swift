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
}
