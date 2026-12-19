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
        public var corrections: [ViewCorrection]
        /// Frozen splats at the end (T4).
        public var frozen = 0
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
            let view = TrainingView(image: color, camera: RenderCamera(pose: frame.pose, intrinsics: k, near: 0.05), depth: frame.depth)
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
        let t7 = [p.optimizePoses ? "Posen" : nil, p.optimizeExposure ? "Belichtung" : nil].compactMap { $0 }
        return Result(label: label,
                      parameters: "\(batch) je Schritt, T7 \(t7.isEmpty ? "aus" : t7.joined(separator: "+")), Fehlerwahl \(p.errorSampling), grob \(p.coarseSteps)×\(p.coarseFactor), Flachheit \(p.flatness), Verdichten \(p.densifyEvery == 0 ? "aus" : "alle \(p.densifyEvery) (Fehler \(p.densifyError))"), Einfrieren \(p.freezeAfter == 0 ? "aus" : "nach \(p.freezeAfter) (\(p.freezeRatio))"), YCbCr \(p.lumaWeight == 0 ? "aus" : "Luma ×\(p.lumaWeight)"), \(p.threads) Threads",
                      checkpoints: checkpoints,
                      stepMs: trained * 1000 / Double(max(1, trainer.step)),
                      peakMemoryBytes: MemoryFootprint.sample()?.peakBytes,
                      cloud: trainer.cloud,
                      corrections: trainer.corrections,
                      frozen: trainer.frozenCount)
    }

    public static func markdown(_ results: [Result], platform: String) -> String {
        var text = ""
        for r in results {
            text += "**\(r.label)** (\(r.parameters), \(String(format: "%.0f ms", r.stepMs)) je Schritt\(r.frozen > 0 ? ", \(r.frozen) eingefroren" : ""))\n\n"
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

// MARK: Pose and exposure errors (T7)

extension TrainBench {
    public struct Noise: Sendable {
        public var translation: Float = 0   // meters, standard deviation per axis
        public var angleDegrees: Float = 0  // standard deviation per axis
        public var exposure: Float = 0      // standard deviation of the log gain
        public var seed: UInt64 = 7
        public init() {}
        public var isZero: Bool { translation == 0 && angleDegrees == 0 && exposure == 0 }
    }

    /// Simulated tracking drift and exposure changes on the training frames
    /// (the images stay rendered from the true poses). Held-out frames and
    /// the first frame (the anchor of the corrections) stay exact.
    public static func perturb(_ frames: [InstantBench.Frame], holdoutEvery: Int, noise: Noise) -> [InstantBench.Frame] {
        guard !noise.isZero else { return frames }
        var state = noise.seed
        func gaussian() -> Float {
            func uniform() -> Float {
                state &+= 0x9E37_79B9_7F4A_7C15
                var z = state
                z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
                z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
                return (Float((z ^ (z >> 31)) >> 40) + 0.5) / Float(1 << 24)
            }
            return (-2 * log(uniform())).squareRoot() * cos(2 * .pi * uniform())
        }
        return frames.enumerated().map { index, frame in
            guard index > 0, index % holdoutEvery != holdoutEvery - 1 else { return frame }
            var f = frame
            let angle = noise.angleDegrees * .pi / 180
            let drift = Pose.exp(rotation: SIMD3(gaussian(), gaussian(), gaussian()) * angle,
                                 translation: SIMD3(gaussian(), gaussian(), gaussian()) * noise.translation)
            f.pose = (drift * frame.pose.inverse).inverse // error in camera space
            let gain = exp(gaussian() * noise.exposure)
            let tint = SIMD3(exp(gaussian() * noise.exposure * 0.2), 1, exp(gaussian() * noise.exposure * 0.2))
            for i in 0..<(f.color.width * f.color.height) {
                for c in 0..<3 { f.color.rgb[i * 3 + c] = min(1, f.color.rgb[i * 3 + c] * gain * tint[c]) }
            }
            return f
        }
    }

    /// Mean remaining pose error of the training views (corrected camera
    /// against the true pose): centimeters and degrees.
    public static func poseError(views: [TrainingView], corrections: [ViewCorrection]?, truth: [InstantBench.Frame],
                                 holdoutEvery: Int) -> (centimeters: Double, degrees: Double) {
        let trainingTruth = truth.enumerated().filter { $0.offset % holdoutEvery != holdoutEvery - 1 }.map(\.element.pose)
        var cm = 0.0, deg = 0.0
        for (v, view) in views.enumerated() {
            let camera = corrections.map { $0[v].camera(view.camera) } ?? view.camera
            cm += Double(camera.pose.distance(to: trainingTruth[v])) * 100
            deg += Double(camera.pose.rotationAngle(to: trainingTruth[v])) * 180 / .pi
        }
        return (cm / Double(views.count), deg / Double(views.count))
    }
}
