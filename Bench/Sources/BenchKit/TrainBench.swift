// Trainer (M4): quality on held-out views against training time, starting
// from the instant splats of M3. Compares full images per step (3DGS) with
// tile batches (T5) at the same number of pixels per step or the same time.
//
// The split is the one of InstantBench: every `holdoutEvery`-th keyframe is
// held out, the others are training views at the working resolution.

import Foundation
import LiveSplatCore

public struct TrainBench: Sendable {
    public struct Checkpoint: Sendable {
        public var step: Int
        public var seconds: Double
        public var psnr: Double
        public var ssim: Double
        public var splats: Int
    }

    public struct Result: Sendable {
        public var label: String
        public var parameters: String
        public var checkpoints: [Checkpoint]
        public var stepMs: Double
        public var peakMemoryBytes: UInt64?
        public var cloud: GaussianCloud
    }

    public struct Views: Sendable {
        public var training: [TrainingView]
        public var heldOut: [TrainingView]
    }

    public static func views(frames: [InstantBench.Frame], holdoutEvery: Int, workingWidth: Int = 480) -> Views {
        var training: [TrainingView] = [], heldOut: [TrainingView] = []
        for (index, frame) in frames.enumerated() {
            let color = frame.color.downsampled(by: max(1, frame.color.width / workingWidth))
            let k = frame.intrinsics.scaled(toWidth: color.width, height: color.height)
            let view = TrainingView(image: color, camera: RenderCamera(pose: frame.pose, intrinsics: k, near: 0.05))
            if index % holdoutEvery == holdoutEvery - 1 { heldOut.append(view) } else { training.append(view) }
        }
        return Views(training: training, heldOut: heldOut)
    }

    /// Mean PSNR and SSIM of the CPU reference render on the given views.
    public static func evaluate(_ cloud: GaussianCloud, on views: [TrainingView]) -> (psnr: Double, ssim: Double) {
        var psnr = 0.0, ssim = 0.0
        for view in views {
            let render = CPURasterizer.render(cloud, camera: view.camera)
            let k = view.camera.intrinsics
            let a = RGBImage(width: k.width, height: k.height, pixels: render.pixels.map { min(max($0, 0), 1) })
            let b = RGBImage(width: k.width, height: k.height, pixels: view.image.rgb)
            psnr += Metrics.psnr(a, b)
            ssim += Metrics.ssim(a, b)
        }
        return (psnr / Double(views.count), ssim / Double(views.count))
    }

    /// Trains until `steps` or `seconds` is reached; evaluates every
    /// `evalEvery` steps (evaluation time is not counted).
    public static func run(start: GaussianCloud, views: Views, parameters: SplatTrainer.Parameters, label: String,
                           steps: Int, seconds: Double = .infinity, evalEvery: Int, evalViews: Int? = nil) -> Result {
        let evalSet = evalViews.map { Array(views.heldOut.prefix($0)) } ?? views.heldOut
        var trainer = SplatTrainer(cloud: start, views: views.training, parameters: parameters)
        let initial = evaluate(trainer.cloud, on: evalSet)
        var checkpoints = [Checkpoint(step: 0, seconds: 0, psnr: initial.psnr, ssim: initial.ssim, splats: start.count)]
        var trained = 0.0
        while trainer.step < steps && trained < seconds {
            let chunk = min(evalEvery - trainer.step % evalEvery, steps - trainer.step)
            let begin = ContinuousClock.now
            trainer.train(steps: chunk)
            trained += InstantBench.milliseconds(begin.duration(to: .now)) / 1000
            if trainer.step % evalEvery == 0 || trainer.step == steps || trained >= seconds {
                let q = evaluate(trainer.cloud, on: evalSet)
                checkpoints.append(Checkpoint(step: trainer.step, seconds: trained, psnr: q.psnr, ssim: q.ssim,
                                              splats: trainer.cloud.count))
            }
        }
        let p = parameters
        let batch = p.patchesPerStep == 0 ? "1 Vollbild" : "\(p.patchesPerStep) × \(p.patchSize)² px"
        return Result(label: label,
                      parameters: "\(batch) je Schritt, Fehlerwahl \(p.errorSampling), grob \(p.coarseSteps)×\(p.coarseFactor), Flachheit \(p.flatness), \(p.threads) Threads",
                      checkpoints: checkpoints,
                      stepMs: trained * 1000 / Double(max(1, trainer.step)),
                      peakMemoryBytes: MemoryFootprint.sample()?.peakBytes,
                      cloud: trainer.cloud)
    }

    public static func markdown(_ results: [Result], platform: String) -> String {
        var text = ""
        for r in results {
            text += "**\(r.label)** (\(r.parameters), \(String(format: "%.0f ms", r.stepMs)) je Schritt)\n\n"
            text += "| Schritt | Trainingszeit | PSNR | SSIM | Splats |\n| ---: | ---: | ---: | ---: | ---: |\n"
            for c in r.checkpoints {
                text += String(format: "| %d | %.1f s | %.2f dB | %.4f | %d |\n", c.step, c.seconds, c.psnr, c.ssim, c.splats)
            }
            text += "\n"
        }
        text += "CPU-Referenz. Messplatz: \(platform)"
        return text
    }
}

// MARK: Color solver (T3)

extension TrainBench {
    public struct ColorRow: Sendable {
        public var label: String
        public var seconds: Double
        public var psnr: Double
        public var trainMSE: Double?
    }

    /// Solver passes against Adam on the base color only (raised learning
    /// rate), both from the instant splats with the geometry fixed.
    public static func colorComparison(start: GaussianCloud, views: Views, passes: Int, omega: Float,
                                       adamLearningRate: Float, evalViews: Int?) -> [ColorRow] {
        let evalSet = evalViews.map { Array(views.heldOut.prefix($0)) } ?? views.heldOut
        var rows = [ColorRow(label: "Instant-Splats", seconds: 0, psnr: evaluate(start, on: evalSet).psnr, trainMSE: nil)]
        var cloud = start
        var solverSeconds = 0.0
        var p = ColorSolver.Parameters()
        p.passes = 1
        p.damping = omega
        for k in 1...passes {
            let begin = ContinuousClock.now
            let report = ColorSolver.solve(&cloud, views: views.training, parameters: p)
            solverSeconds += InstantBench.milliseconds(begin.duration(to: .now)) / 1000
            rows.append(ColorRow(label: "Farb-Löser, \(k) \(k == 1 ? "Durchgang" : "Durchgänge")", seconds: solverSeconds,
                                 psnr: evaluate(cloud, on: evalSet).psnr, trainMSE: report.first?.mse))
        }
        // Adam on the base color for the time of all solver passes.
        var tp = SplatTrainer.Parameters()
        tp.colorOnly = true
        tp.shDC = adamLearningRate
        tp.pruneEvery = 0
        var trainer = SplatTrainer(cloud: start, views: views.training, parameters: tp)
        var adamSeconds = 0.0
        while adamSeconds < solverSeconds {
            let begin = ContinuousClock.now
            trainer.train(steps: 10)
            adamSeconds += InstantBench.milliseconds(begin.duration(to: .now)) / 1000
        }
        rows.append(ColorRow(label: "Adam nur Grundfarbe, lr \(adamLearningRate), \(trainer.step) Schritte", seconds: adamSeconds,
                             psnr: evaluate(trainer.cloud, on: evalSet).psnr, trainMSE: nil))
        return rows
    }

    public static func colorMarkdown(_ rows: [ColorRow], platform: String) -> String {
        var text = "| Variante | Zeit | PSNR Test | MSE Training vor dem Durchgang |\n| --- | ---: | ---: | ---: |\n"
        for r in rows {
            text += "| \(r.label) | " + String(format: "%.1f s | %.2f dB | ", r.seconds, r.psnr)
                + (r.trainMSE.map { String(format: "%.5f", $0) } ?? "–") + " |\n"
        }
        return text + "\nCPU-Referenz. Messplatz: \(platform)"
    }
}
