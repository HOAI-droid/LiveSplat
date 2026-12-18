import Foundation
import Testing
import LiveSplatCore
@testable import BenchKit

@Suite struct TrainBenchTests {
    /// The training loss and the benchmark metric implement the same SSIM.
    @Test func trainingSSIMMatchesMetric() {
        let a = MetricsTests.a, b = MetricsTests.b
        let loss = PhotometricLoss.evaluate(rendered: a.pixels, target: b.pixels, width: a.width, height: a.height, ssimWeight: 1)
        #expect(abs(Double(loss.ssim) - Metrics.ssim(a, b)) < 1e-5)
    }

    @Test func trainingImprovesHeldOutViews() {
        // Small synthetic room: instant splats, then a few full-image steps.
        let frames = SyntheticRoom.frames(count: 16, colorWidth: 96, colorHeight: 72, depthWidth: 64, depthHeight: 48)
        let (_, start) = InstantBench.run(frames: frames, source: "", holdoutEvery: 4, workingWidth: 96)
        let views = TrainBench.views(frames: frames, holdoutEvery: 4, workingWidth: 96)
        #expect(views.training.count == 12 && views.heldOut.count == 4)
        var p = SplatTrainer.Parameters()
        p.patchesPerStep = 4
        p.patchSize = 32
        p.threads = 2
        let result = TrainBench.run(start: start, views: views, parameters: p, label: "test", steps: 30, evalEvery: 30)
        #expect(result.checkpoints.count == 2)
        let before = result.checkpoints[0].psnr, after = result.checkpoints[1].psnr
        #expect(after > before, "\(before) -> \(after) dB")
        #expect(TrainBench.markdown([result], platform: "test").contains("| 30 |"))
    }
}
