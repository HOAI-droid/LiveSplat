#if canImport(Metal)
import Foundation
import Metal
import Testing
@testable import LiveSplatCore

/// GPU trainer against the CPU reference (macOS only; skipped without a GPU).
@Suite struct MetalTrainerTests {
    static let device = MTLCreateSystemDefaultDevice()

    private func scene() -> (GaussianCloud, [TrainingView]) {
        var cloud = randomCloud(300, degree: 0, seed: 21)
        for i in 0..<cloud.count {
            cloud.positions[i * 3 + 2] *= 0.3
            cloud.logitOpacities[i] = min(cloud.logitOpacities[i], 2)
        }
        let k = CameraIntrinsics(fx: 50, fy: 50, cx: 40, cy: 30, width: 80, height: 60)
        let views = (0..<3).map { v -> TrainingView in
            let camera = RenderCamera(pose: Pose.lookAt(eye: [Float(v) - 1, 0.3, 9], target: .zero), intrinsics: k)
            var rng = SplitMix(seed: UInt64(v) + 5)
            let image = ColorImage(width: 80, height: 60, rgb: (0..<(80 * 60 * 3)).map { _ in rng.uniform(0, 1) })
            return TrainingView(image: image, camera: camera)
        }
        return (cloud, views)
    }

    @Test(.enabled(if: device != nil)) func forwardMatchesCPU() throws {
        let (cloud, views) = scene()
        let gpu = try MetalSplatTrainer(cloud: cloud, views: views, device: Self.device)
        let patch = DifferentiableRasterizer.Patch(x0: 5, y0: 9, x1: 70, y1: 47)
        let rendered = try gpu.render(view: 1, patch: patch)
        var normalized = cloud
        SplatTrainer.normalizeRotations(&normalized)
        let projected = DifferentiableRasterizer.project(normalized, camera: views[1].camera)
        let cpu = DifferentiableRasterizer.forward(projected, camera: views[1].camera, patch: patch)
        let worst = zip(rendered, cpu.image).map { abs($0 - $1) }.max() ?? 0
        #expect(worst < 1e-3, "max deviation \(worst)")
    }

    /// Stage by stage against the CPU, so a failure names the first kernel that differs.
    @Test(.enabled(if: device != nil)) func stagesMatchCPU() throws {
        let (cloud, views) = scene()
        let gpu = try MetalSplatTrainer(cloud: cloud, views: views, device: Self.device)
        gpu.captureStages = true
        let patch = DifferentiableRasterizer.Patch(x0: 5, y0: 9, x1: 70, y1: 47)
        let image = try gpu.render(view: 1, patch: patch)
        let st = gpu.stages
        let stages = RenderStages(records: st.records, counts: st.counts, offsets: st.offsets, splats: st.splats,
                                  tileKeys: st.tileKeys, ranges: st.ranges, finalT: st.finalT, image: image)
        var normalized = cloud
        SplatTrainer.normalizeRotations(&normalized)
        let issues = RenderStages.compare(stages, cloud: normalized, camera: views[1].camera, patch: patch)
        #expect(issues.isEmpty, "\(issues.joined(separator: "\n"))")
    }

    @Test(.enabled(if: device != nil)) func gradientsMatchCPU() throws {
        let (cloud, views) = scene()
        var p = SplatTrainer.Parameters()
        p.threads = 1
        p.errorSampling = 0
        let gpu = try MetalSplatTrainer(cloud: cloud, views: views, parameters: p, device: Self.device)
        var normalized = cloud
        SplatTrainer.normalizeRotations(&normalized)
        let batch: SplatTrainer.Batch = [(0, [.init(x0: 0, y0: 0, x1: 64, y1: 48)]), (2, [.full(views[2].camera.intrinsics)])]
        let g = try gpu.gradients(batch: batch)
        let c = SplatTrainer.gradients(cloud: normalized, views: views, batch: batch, parameters: p).gradients
        for (a, b) in [(g.positions, c.positions), (g.logScales, c.logScales), (g.rotations, c.rotations),
                       (g.logitOpacities, c.logitOpacities), (g.shDC, c.shDC)] {
            let scale = b.map(abs).max() ?? 0
            let worst = zip(a, b).map { abs($0 - $1) }.max() ?? 0
            #expect(worst <= 1e-3 * scale + 1e-9, "max deviation \(worst) of \(scale)")
        }
    }

    @Test(.enabled(if: device != nil)) func exposureGradientsMatchCPU() throws {
        let (cloud, views) = scene()
        var p = SplatTrainer.Parameters()
        p.threads = 1
        p.errorSampling = 0
        p.optimizeExposure = true
        let gpu = try MetalSplatTrainer(cloud: cloud, views: views, parameters: p, device: Self.device)
        var normalized = cloud
        SplatTrainer.normalizeRotations(&normalized)
        var corrections = [ViewCorrection](repeating: ViewCorrection(), count: views.count)
        corrections[1].logGain = SIMD3(0.1, -0.05, 0.2)
        corrections[1].bias = SIMD3(0.02, 0, -0.03)
        let batch: SplatTrainer.Batch = [(1, [.init(x0: 4, y0: 2, x1: 70, y1: 50)])]
        let g = try #require(try gpu.exposureGradients(batch: batch, corrections: corrections)[1])
        let c = try #require(SplatTrainer.gradients(cloud: normalized, views: views, batch: batch, parameters: p,
                                                    corrections: corrections).views.first)
        for (a, b) in [(g.logGain, c.logGain), (g.bias, c.bias)] {
            let scale = max(abs(b.x), abs(b.y), abs(b.z))
            #expect(max(abs(a.x - b.x), abs(a.y - b.y), abs(a.z - b.z)) <= 2e-3 * scale + 1e-7, "\(a) vs \(b)")
        }
    }

    @Test(.enabled(if: device != nil)) func stepsMatchCPU() throws {
        let (cloud, views) = scene()
        var p = SplatTrainer.Parameters()
        p.patchesPerStep = 4
        p.patchSize = 32
        p.threads = 1
        p.errorSampling = 0
        let gpu = try MetalSplatTrainer(cloud: cloud, views: views, parameters: p, device: Self.device)
        var cpu = SplatTrainer(cloud: cloud, views: views, parameters: p)
        try gpu.train(steps: 5)
        cpu.train(steps: 5)
        let a = gpu.cloud, b = cpu.cloud
        let worst = zip(a.positions + a.logScales + a.shDC, b.positions + b.logScales + b.shDC).map { abs($0 - $1) }.max() ?? 0
        // Adam steps are at most a few learning rates; small gradient differences may flip signs.
        #expect(worst < 0.02, "max parameter deviation \(worst)")
    }
}
#endif
