// Live training during a scan (M6): keyframes arrive at the capture rate,
// the trainer takes its share of the time in between. Held-out PSNR at the
// end of the scan, with and without live training.

import Foundation
import LiveSplatCore

public enum LiveBench {
    public struct Row: Sendable {
        public var label: String
        public var seconds: Double
        public var keyframes: Int
        public var skipped: Int
        public var steps: Int
        public var splats: Int
        public var psnr: Double
        public var ssim: Double
    }

    public static func run(frames: [InstantBench.Frame], holdoutEvery: Int, rate: Double, share: Float?, threads: Int) -> Row {
        let views = TrainBench.views(frames: frames, holdoutEvery: holdoutEvery)
        var training: LiveInstantSplats.Training?
        if let share {
            var t = LiveInstantSplats.Training()
            t.budget.share = share
            t.parameters.threads = threads
            t.thermal = { .nominal }
            training = t
        }
        let live = LiveInstantSplats(training: training) { _ in }
        let clock = ContinuousClock()
        let start = clock.now
        var submitted = 0, skipped = 0
        for (index, frame) in frames.enumerated() where index % holdoutEvery != holdoutEvery - 1 {
            let due = start + .milliseconds(Int(Double(submitted) * 1000 / rate))
            if clock.now < due { Thread.sleep(forTimeInterval: Double((clock.now.duration(to: due)).components.attoseconds) / 1e18) }
            let color = frame.color.downsampled(by: max(1, frame.color.width / LiveInstantSplats.workingWidth))
            let k = frame.intrinsics.scaled(toWidth: color.width, height: color.height)
            if live.submit(.init(color: color, depth: frame.depth, confidence: frame.confidence, intrinsics: k, cameraToWorld: frame.pose)) {
                submitted += 1
            } else {
                skipped += 1
                submitted += 1
            }
        }
        live.flush()
        let steps = live.trainingSteps
        let cloud = live.finish()
        let d = start.duration(to: clock.now)
        let (psnr, ssim) = TrainBench.evaluate(cloud, on: views.heldOut)
        return Row(label: share.map { String(format: "live, Anteil %.0f %%", $0 * 100) } ?? "ohne Training",
                   seconds: Double(d.components.seconds) + Double(d.components.attoseconds) / 1e18,
                   keyframes: submitted - skipped, skipped: skipped, steps: steps, splats: cloud.count, psnr: psnr, ssim: ssim)
    }

    public static func markdown(_ rows: [Row], rate: Double, platform: String) -> String {
        var out = "## Live-Training (M6), synthetischer Raum, \(String(format: "%.1f", rate)) Keyframes/s\n\n"
        out += "| Lauf | Scandauer | Keyframes | übersprungen | Schritte | Splats | PSNR | SSIM |\n"
        out += "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n"
        for r in rows {
            out += String(format: "| %@ | %.1f s | %d | %d | %d | %d | %.2f dB | %.4f |\n",
                          r.label, r.seconds, r.keyframes, r.skipped, r.steps, r.splats, r.psnr, r.ssim)
        }
        out += "\nPlattform: \(platform)\n"
        return out
    }
}
