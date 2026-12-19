import Testing
@testable import LiveSplatCore

@Suite struct DepthBackendTests {
    @Test func cpuBackendMatchesUpsampler() {
        let scene = DepthBackend.testScene()
        let backend = DepthBackend.cpu(parameters: .init())
        let a = backend.upsample(scene.depth, scene.confidence, scene.guide)
        let b = DepthUpsampler().upsample(depth: scene.depth, confidence: scene.confidence, guide: scene.guide)
        #expect(DepthBackend.difference(a, b) == 0)
        #expect(a.width == scene.guide.width)
    }

    @Test func bestFallsBackOrMatches() {
        let backend = DepthBackend.best(parameters: .init())
        let scene = DepthBackend.testScene()
        let a = backend.upsample(scene.depth, scene.confidence, scene.guide)
        let b = DepthUpsampler().upsample(depth: scene.depth, confidence: scene.confidence, guide: scene.guide)
        #expect(DepthBackend.difference(a, b) <= 0.002)
        #if !canImport(Metal)
        #expect(backend.name == "CPU" && backend.note == "kein Metal")
        #endif
    }

    @Test func differenceCountsValidity() {
        let a = DenseDepth(width: 2, height: 1, meters: [1, 0])
        let b = DenseDepth(width: 2, height: 1, meters: [1.0005, 2])
        #expect(DepthBackend.difference(a, b) == 0.5)
    }
}
