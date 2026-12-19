import Testing
@testable import LiveSplatCore

@Suite struct DepthEdgeFilterTests {
    /// 8 x 3 map: wall at 1 m left, 3 m right, one mixed column between.
    func edge(mixed: Float?) -> DepthMap {
        var m: [Float] = []
        for _ in 0..<3 {
            for x in 0..<8 { m.append(x < 4 ? 1 : (x == 4 ? (mixed ?? 3) : 3)) }
        }
        return DepthMap(width: 8, height: 3, meters: m)
    }

    @Test func removesFlyingPixelsBetweenSurfaces() {
        let (out, report) = DepthEdgeFilter().apply(edge(mixed: 2), confidence: nil)
        #expect(report.flying == 3)
        for y in 0..<3 {
            #expect(out[4, y] == 0)
            #expect(out[3, y] == 1)
            #expect(out[5, y] == 3)
        }
    }

    @Test func keepsCleanStepEdgesAndPlanes() {
        let (_, step) = DepthEdgeFilter().apply(edge(mixed: nil), confidence: nil)
        #expect(step.removed == 0)
        // Tilted plane: 1 cm per pixel at 2 m stays.
        let plane = DepthMap(width: 6, height: 6, meters: (0..<36).map { 2 + Float($0 % 6) * 0.01 })
        #expect(DepthEdgeFilter().apply(plane, confidence: nil).1.removed == 0)
    }

    @Test func optionalConfidenceRuleDropsUncertainEdgeSamples() {
        var p = DepthEdgeFilter.Parameters()
        p.minEdgeConfidence = 2
        let conf = ConfidenceMap(width: 8, height: 3, values: (0..<24).map { $0 % 8 == 3 ? 1 : 2 })
        let (out, report) = DepthEdgeFilter(parameters: p).apply(edge(mixed: nil), confidence: conf)
        #expect(report.uncertain == 3)
        #expect(out[3, 1] == 0)
        #expect(out[2, 1] == 1)
    }
}
