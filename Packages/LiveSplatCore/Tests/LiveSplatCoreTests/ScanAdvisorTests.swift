import Testing
@testable import LiveSplatCore

@Suite struct ScanAdvisorTests {
    /// Feeds `seconds` of frames at 60 Hz with the given values; returns the
    /// hints seen (in order, without repeats) and the advisor.
    private func run(_ advisor: inout ScanAdvisor, from t0: Double = 0, seconds: Double, tracking: TrackingQuality = .normal,
                     blur: Float = 0.3, exposure: Double = 1.0 / 120, depth: Float? = 1.5,
                     keyframeEvery: Double? = 0.5, blurryWindows: Int = 0) -> [ScanHint?] {
        var seen: [ScanHint?] = []
        var t = t0
        var keyframes = 0
        var nextKeyframe = t0
        while t < t0 + seconds {
            if let every = keyframeEvery, t >= nextKeyframe { keyframes += 1; nextKeyframe += every }
            advisor.observe(.init(timestamp: t, tracking: tracking, blurPixels: blur, exposureSeconds: exposure,
                                  sceneDepth: depth, keyframes: keyframes, blurryWindows: blurryWindows))
            if seen.last != .some(advisor.hint) { seen.append(advisor.hint) }
            t += 1.0 / 60
        }
        return seen
    }

    private func advisor() -> ScanAdvisor { ScanAdvisor(maxBlurPixels: 2, maxDepth: 5) }

    @Test func calmScanShowsNothing() {
        var a = advisor()
        #expect(run(&a, seconds: 10) == [nil])
    }

    @Test func blurAsksToSlowDownAfterDebounce() {
        var a = advisor()
        _ = run(&a, seconds: 1)
        // 0.3 s of blur: too short to show anything.
        _ = run(&a, from: 1, seconds: 0.3, blur: 1.9)
        #expect(a.hint == nil)
        _ = run(&a, from: 1.3, seconds: 1, blur: 1.9)
        #expect(a.hint == .slowDown)
        // Calm again: the hint stays a moment, then goes.
        _ = run(&a, from: 2.3, seconds: 0.3)
        #expect(a.hint == .slowDown)
        _ = run(&a, from: 2.6, seconds: 2)
        #expect(a.hint == nil)
    }

    @Test func blurInLowLightAsksForLight() {
        var a = advisor()
        _ = run(&a, seconds: 5, exposure: 1.0 / 30) // light hint during the first seconds after the lock
        _ = run(&a, from: 5, seconds: 3, exposure: 1.0 / 30)
        #expect(a.hint == nil) // dark but steady: no nagging
        _ = run(&a, from: 8, seconds: 1, blur: 1.9, exposure: 1.0 / 30)
        #expect(a.hint == .moreLight)
    }

    @Test func darkSceneIsMentionedAtTheStart() {
        var a = advisor()
        let seen = run(&a, seconds: 8, exposure: 1.0 / 30)
        #expect(seen == [nil, .moreLight, nil])
    }

    @Test func distanceHints() {
        var a = advisor()
        _ = run(&a, seconds: 1, depth: 0.2)
        #expect(a.hint == .tooClose)
        var b = advisor()
        _ = run(&b, seconds: 1, depth: 4.8)
        #expect(b.hint == .tooFar)
    }

    @Test func standingStillAsksToMoveOn() {
        var a = advisor()
        _ = run(&a, seconds: 4, keyframeEvery: nil)
        #expect(a.hint == nil)
        _ = run(&a, from: 4, seconds: 2, keyframeEvery: nil)
        #expect(a.hint == .keepMoving)
    }

    @Test func trackingProblemsWinAndReplaceAtOnce() {
        var a = advisor()
        _ = run(&a, seconds: 1, depth: 0.2)
        #expect(a.hint == .tooClose)
        _ = run(&a, from: 1, seconds: 0.6, tracking: .relocalizing, depth: 0.2)
        #expect(a.hint == .trackingLost)
        var b = advisor()
        _ = run(&b, seconds: 1, tracking: .insufficientFeatures)
        #expect(b.hint == .moreTexture)
    }

    @Test func droppedWindowCountsAsBlur() {
        var a = advisor()
        _ = run(&a, seconds: 1)
        _ = run(&a, from: 1, seconds: 0.7, blurryWindows: 1)
        #expect(a.hint == .slowDown)
    }
}
