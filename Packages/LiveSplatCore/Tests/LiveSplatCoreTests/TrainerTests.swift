import Foundation
import Testing
@testable import LiveSplatCore

/// A few splats in front of a small camera, all inside one 16 x 16 tile so
/// that tile culling cannot cause jumps in the finite differences. Alpha
/// jumps to 0 below 1/255 (as in 3DGS), so scenes with a pixel within 3 % of
/// that cutoff are skipped: there the loss is not differentiable.
func smallScene(seed: UInt64, count: Int = 6, degree: Int = 0) -> (GaussianCloud, RenderCamera) {
    var attempt = seed
    while true {
        let scene = randomSmallScene(seed: attempt, count: count, degree: degree)
        let projected = DifferentiableRasterizer.project(scene.0, camera: scene.1)
        let clear = projected.allSatisfy { p in
            (0..<256).allSatisfy { px in
                let d = SIMD2<Float>(Float(px % 16) + 0.5, Float(px / 16) + 0.5) - p.center
                let power = -0.5 * (p.conic.x * d.x * d.x + p.conic.z * d.y * d.y) - p.conic.y * d.x * d.y
                return abs(log(p.opacity * exp(power) * 255)) > 0.03
            }
        }
        if clear { return scene }
        attempt += 1000
    }
}

private func randomSmallScene(seed: UInt64, count: Int, degree: Int) -> (GaussianCloud, RenderCamera) {
    var rng = SplitMix(seed: seed)
    var c = GaussianCloud(count: count, shDegree: degree)
    for i in 0..<count {
        c.positions[i * 3] = rng.uniform(-0.25, 0.25)
        c.positions[i * 3 + 1] = rng.uniform(-0.25, 0.25)
        c.positions[i * 3 + 2] = rng.uniform(-2.4, -1.6)
        for a in 0..<3 { c.logScales[i * 3 + a] = rng.uniform(log(0.06), log(0.2)) }
        var q = SIMD4<Float>(rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1))
        q /= (q * q).sum().squareRoot()
        for k in 0..<4 { c.rotations[i * 4 + k] = q[k] }
        c.logitOpacities[i] = rng.uniform(-1, 0.5)
        for a in 0..<3 { c.shDC[i * 3 + a] = rng.uniform(-1, 1) }
    }
    for k in c.shRest.indices { c.shRest[k] = rng.uniform(-0.3, 0.3) }
    let k = CameraIntrinsics(fx: 30, fy: 30, cx: 8, cy: 8, width: 16, height: 16)
    let pose = Pose(axis: [0.3, 1, 0.1], angle: 0.05, translation: [0.02, -0.01, 0.03])
    return (c, RenderCamera(pose: pose, intrinsics: k, near: 0.05))
}

/// Loss = sum of weights times rendered values, and its analytic gradient.
func linearLoss(_ cloud: GaussianCloud, _ camera: RenderCamera, _ weights: [Float],
                        background: SIMD3<Float>) -> (Double, CloudGradients) {
    let projected = DifferentiableRasterizer.project(cloud, camera: camera)
    let f = DifferentiableRasterizer.forward(projected, camera: camera, patch: .full(camera.intrinsics), background: background)
    var loss = 0.0
    for i in f.image.indices { loss += Double(f.image[i]) * Double(weights[i]) }
    var screen = DifferentiableRasterizer.ScreenGradients(count: cloud.count)
    DifferentiableRasterizer.backwardPixels(projected, forward: f, dLdImage: weights, into: &screen)
    var g = CloudGradients(count: cloud.count)
    DifferentiableRasterizer.backwardProjection(cloud, camera: camera, projected: projected, screen: screen, into: &g)
    return (loss, g)
}

@Suite struct DifferentiableRasterizerTests {
    @Test func forwardMatchesReferenceRenderer() {
        let cloud = randomCloud(400, degree: 2, seed: 3)
        let k = CameraIntrinsics(fx: 60, fy: 60, cx: 40, cy: 30, width: 80, height: 60)
        let camera = RenderCamera(pose: Pose.lookAt(eye: [0, 0, 9], target: .zero), intrinsics: k)
        let bg = SIMD3<Float>(0.1, 0.2, 0.3)
        let reference = CPURasterizer.render(cloud, camera: camera, background: bg)
        let projected = DifferentiableRasterizer.project(cloud, camera: camera)
        let full = DifferentiableRasterizer.forward(projected, camera: camera, patch: .full(k), background: bg)
        #expect(zip(full.image, reference.pixels).allSatisfy { abs($0 - $1) < 1e-5 })
        // A patch that does not sit on the tile grid gives the same pixels.
        let patch = DifferentiableRasterizer.Patch(x0: 7, y0: 11, x1: 50, y1: 37)
        let part = DifferentiableRasterizer.forward(projected, camera: camera, patch: patch, background: bg)
        let crop = SplatTrainer.crop(ColorImage(width: 80, height: 60, rgb: reference.pixels), patch)
        #expect(zip(part.image, crop).allSatisfy { abs($0 - $1) < 1e-5 })
    }

    @Test(arguments: [UInt64(1), 2, 3])
    func gradientsMatchFiniteDifferences(seed: UInt64) {
        let (cloud, camera) = smallScene(seed: seed, degree: 0)
        var rng = SplitMix(seed: seed + 100)
        let weights = (0..<(16 * 16 * 3)).map { _ in rng.uniform(-1, 1) / 100 }
        let bg = SIMD3<Float>(0.3, 0.5, 0.2)
        let (_, g) = linearLoss(cloud, camera, weights, background: bg)

        var analytic: [Double] = [], numeric: [Double] = []
        func check(_ path: WritableKeyPath<GaussianCloud, [Float]>, _ grad: [Float]) {
            for j in grad.indices {
                let eps: Float = 1e-3
                var plus = cloud, minus = cloud
                plus[keyPath: path][j] += eps
                minus[keyPath: path][j] -= eps
                let lp = linearLoss(plus, camera, weights, background: bg).0
                let lm = linearLoss(minus, camera, weights, background: bg).0
                analytic.append(Double(grad[j]))
                numeric.append((lp - lm) / Double(2 * eps))
            }
        }
        check(\.positions, g.positions)
        check(\.logScales, g.logScales)
        check(\.rotations, g.rotations)
        check(\.logitOpacities, g.logitOpacities)
        check(\.shDC, g.shDC)

        let dot = zip(analytic, numeric).reduce(0) { $0 + $1.0 * $1.1 }
        let na = analytic.reduce(0) { $0 + $1 * $1 }.squareRoot(), nn = numeric.reduce(0) { $0 + $1 * $1 }.squareRoot()
        #expect(dot / (na * nn) > 0.9999)
        let scale = analytic.map(abs).max()!
        let bad = analytic.indices.filter { abs(analytic[$0] - numeric[$0]) > 0.01 * abs(numeric[$0]) + 2e-3 * scale }
            .map { ($0, analytic[$0], numeric[$0]) }
        #expect(bad.count <= analytic.count / 50, "\(bad.count) of \(analytic.count) entries off: \(bad.prefix(12))")
    }

    @Test func clampedViewDirectionGradient() {
        // A splat far off to the side hits the 1.3 x field-of-view clamp of the
        // Jacobian; the chain rule must follow the clamp.
        var (cloud, camera) = smallScene(seed: 9, count: 1)
        camera.intrinsics = CameraIntrinsics(fx: 40, fy: 40, cx: 8, cy: 8, width: 16, height: 16)
        cloud.positions = [0.55, 0.1, -1]
        cloud.logScales = [log(0.4), log(0.3), log(0.35)]
        let weights = [Float](repeating: 0.01, count: 16 * 16 * 3)
        let (_, g) = linearLoss(cloud, camera, weights, background: .zero)
        for j in 0..<3 {
            var plus = cloud, minus = cloud
            plus.positions[j] += 1e-3
            minus.positions[j] -= 1e-3
            let n = (linearLoss(plus, camera, weights, background: .zero).0 - linearLoss(minus, camera, weights, background: .zero).0) / 2e-3
            #expect(abs(Double(g.positions[j]) - n) <= 0.02 * abs(n) + 1e-4, "axis \(j): \(g.positions[j]) vs \(n)")
        }
    }
}

@Suite struct PhotometricLossTests {
    @Test func identicalImagesHaveZeroLoss() {
        var rng = SplitMix(seed: 4)
        let x = (0..<(20 * 14 * 3)).map { _ in rng.uniform(0, 1) }
        let r = PhotometricLoss.evaluate(rendered: x, target: x, width: 20, height: 14, ssimWeight: 0.2)
        #expect(abs(r.ssim - 1) < 1e-5)
        #expect(abs(r.loss) < 1e-5)
    }

    @Test(arguments: [Float(0), 0.2, 1])
    func gradientMatchesFiniteDifferences(weight: Float) {
        var rng = SplitMix(seed: 5)
        let w = 13, h = 9
        let y = (0..<(w * h * 3)).map { _ in rng.uniform(0, 1) }
        let x = (0..<(w * h * 3)).map { _ in rng.uniform(0, 1) }
        let r = PhotometricLoss.evaluate(rendered: x, target: y, width: w, height: h, ssimWeight: weight, scale: 100)
        let eps: Float = 1e-3
        var worst: Float = 0
        let largest = r.gradient.map(abs).max()!
        for i in stride(from: 0, to: x.count, by: 7) where abs(x[i] - y[i]) > 2 * eps { // not on the L1 kink
            var p = x, m = x
            p[i] += eps
            m[i] -= eps
            let lp = PhotometricLoss.evaluate(rendered: p, target: y, width: w, height: h, ssimWeight: weight, scale: 100).loss
            let lm = PhotometricLoss.evaluate(rendered: m, target: y, width: w, height: h, ssimWeight: weight, scale: 100).loss
            worst = max(worst, abs((lp - lm) / (2 * eps) - r.gradient[i]))
        }
        #expect(worst < 0.01 * largest, "max deviation \(worst) of \(largest)")
    }

    @Test(arguments: [Float(0), 0.2])
    func ycbcrGradientMatchesFiniteDifferences(weight: Float) {
        var rng = SplitMix(seed: 6)
        let w = 11, h = 8
        let y = (0..<(w * h * 3)).map { _ in rng.uniform(0, 1) }
        let x = (0..<(w * h * 3)).map { _ in rng.uniform(0, 1) }
        func loss(_ v: [Float]) -> Float {
            PhotometricLoss.evaluateYCbCr(rendered: v, target: y, width: w, height: h, ssimWeight: weight, scale: 100, lumaWeight: 3).loss
        }
        let r = PhotometricLoss.evaluateYCbCr(rendered: x, target: y, width: w, height: h, ssimWeight: weight, scale: 100, lumaWeight: 3)
        let ycX = PhotometricLoss.toYCbCr(x), ycY = PhotometricLoss.toYCbCr(y)
        let eps: Float = 1e-3
        var worst: Float = 0
        let largest = r.gradient.map(abs).max()!
        for i in stride(from: 0, to: x.count, by: 5) {
            let p0 = i / 3 * 3
            guard (0..<3).allSatisfy({ abs(ycX[p0 + $0] - ycY[p0 + $0]) > 4 * eps }) else { continue } // L1 kink
            var p = x, m = x
            p[i] += eps
            m[i] -= eps
            worst = max(worst, abs((loss(p) - loss(m)) / (2 * eps) - r.gradient[i]))
        }
        #expect(worst < 0.01 * largest, "max deviation \(worst) of \(largest)")
        // Equal images: zero loss, and the luma weight shifts the L1 share to Y.
        #expect(abs(PhotometricLoss.evaluateYCbCr(rendered: y, target: y, width: w, height: h, ssimWeight: 0.2).loss) < 1e-5)
    }
}

@Suite struct SplatTrainerTests {
    /// Targets rendered from a ground-truth cloud; training starts from a
    /// perturbed copy.
    private func setup(patches: Int) -> (SplatTrainer, GaussianCloud) {
        var rng = SplitMix(seed: 11)
        var truth = GaussianCloud(count: 40, shDegree: 0)
        for i in 0..<truth.count {
            truth.positions[i * 3] = rng.uniform(-0.6, 0.6)
            truth.positions[i * 3 + 1] = rng.uniform(-0.45, 0.45)
            truth.positions[i * 3 + 2] = rng.uniform(-0.2, 0.2)
            for a in 0..<3 { truth.logScales[i * 3 + a] = log(rng.uniform(0.05, 0.12)) }
            truth.logitOpacities[i] = 1.5
            for a in 0..<3 { truth.shDC[i * 3 + a] = rng.uniform(-1.5, 1.5) }
        }
        let k = CameraIntrinsics(fx: 40, fy: 40, cx: 24, cy: 16, width: 48, height: 32)
        let views = (0..<4).map { v -> TrainingView in
            let eye = SIMD3<Float>(Float(v) * 0.15 - 0.2, 0.05, 2)
            let camera = RenderCamera(pose: Pose.lookAt(eye: eye, target: .zero), intrinsics: k, near: 0.05)
            let image = CPURasterizer.render(truth, camera: camera, background: .zero)
            return TrainingView(image: ColorImage(width: k.width, height: k.height, rgb: image.pixels), camera: camera)
        }
        var start = truth
        for i in 0..<start.count {
            for a in 0..<3 { start.shDC[i * 3 + a] = 0 } // gray
            start.positions[i * 3] += rng.uniform(-0.02, 0.02)
            start.logitOpacities[i] = 0
        }
        var p = SplatTrainer.Parameters()
        p.patchesPerStep = patches
        p.patchSize = 16
        p.shDC = 0.02
        p.pruneEvery = 0
        p.threads = 2
        return (SplatTrainer(cloud: start, views: views, parameters: p), truth)
    }

    @Test(arguments: [0, 6])
    func lossDecreases(patches: Int) {
        var (trainer, _) = setup(patches: patches)
        let probe = trainer.views.indices.map { ($0, [DifferentiableRasterizer.Patch.full(trainer.views[$0].camera.intrinsics)]) }
        let before = SplatTrainer.gradients(cloud: trainer.cloud, views: trainer.views, batch: probe, parameters: trainer.parameters).loss
        trainer.train(steps: 120)
        let after = SplatTrainer.gradients(cloud: trainer.cloud, views: trainer.views, batch: probe, parameters: trainer.parameters).loss
        #expect(after < 0.4 * before, "loss \(before) -> \(after)")
        #expect(trainer.cloud.isConsistent)
        for i in 0..<trainer.cloud.count {
            let q = trainer.cloud.rotation(i)
            #expect(abs((q * q).sum() - 1) < 1e-4)
        }
    }

    @Test func pruneKeepsOptimizerStateAligned() {
        var (trainer, _) = setup(patches: 0)
        trainer.train(steps: 2)
        for i in 0..<5 { trainer.cloud.logitOpacities[i * 3] = -9 }
        #expect(trainer.prune() == 5)
        #expect(trainer.cloud.count == 35)
        trainer.train(steps: 2) // would trap on misaligned moments
        #expect(trainer.cloud.isConsistent)
    }

    @Test func flatnessShrinksSmallestAxis() {
        var cloud = GaussianCloud(count: 1, shDegree: 0)
        cloud.logScales = [log(0.1), log(0.05), log(0.2)]
        var g = CloudGradients(count: 1)
        let loss = SplatTrainer.addFlatness(cloud: cloud, seen: [true], weight: 2, floor: 0.01, into: &g)
        #expect(abs(loss - 0.5) < 1e-5)
        #expect(g.logScales[1] > 0 && g.logScales[0] == 0 && g.logScales[2] == 0)
        // Below the floor nothing pushes any more.
        cloud.logScales[1] = log(0.001)
        var g2 = CloudGradients(count: 1)
        _ = SplatTrainer.addFlatness(cloud: cloud, seen: [true], weight: 2, floor: 0.01, into: &g2)
        #expect(g2.logScales == [0, 0, 0])
    }

    @Test func colorOnlyKeepsGeometry() {
        var (trainer, _) = setup(patches: 4)
        trainer.parameters.colorOnly = true
        let before = trainer.cloud
        trainer.train(steps: 3)
        #expect(trainer.cloud.positions == before.positions && trainer.cloud.logScales == before.logScales)
        #expect(trainer.cloud.shDC != before.shDC)
    }

    @Test func coarsePhaseThenFullResolution() {
        var (trainer, _) = setup(patches: 4)
        trainer.parameters.coarseSteps = 3
        // Parameters are read at init for the coarse views: rebuild.
        trainer = SplatTrainer(cloud: trainer.cloud, views: trainer.views, parameters: trainer.parameters)
        trainer.train(steps: 6)
        #expect(trainer.step == 6 && trainer.cloud.isConsistent)
    }

    @Test func positionScheduleDecaysLogLinearly() {
        var (trainer, _) = setup(patches: 0)
        trainer.parameters.scheduleSteps = 4
        let first = trainer.positionLearningRate
        #expect(abs(first - 0.000_16 * trainer.extent) < 1e-9)
        trainer.train(steps: 2)
        #expect(abs(trainer.positionLearningRate - 0.000_016 * trainer.extent) < 1e-9)
    }
}

@Suite struct ColorSolverTests {
    @Test func recoversColorsWithFixedGeometry() {
        // Opaque, partly overlapping disks: the colors are exactly solvable.
        var rng = SplitMix(seed: 31)
        var truth = GaussianCloud(count: 30, shDegree: 0)
        for i in 0..<truth.count {
            truth.positions[i * 3] = rng.uniform(-0.6, 0.6)
            truth.positions[i * 3 + 1] = rng.uniform(-0.45, 0.45)
            truth.positions[i * 3 + 2] = rng.uniform(-0.1, 0.1)
            truth.logScales[i * 3] = log(0.12); truth.logScales[i * 3 + 1] = log(0.12); truth.logScales[i * 3 + 2] = log(0.005)
            truth.logitOpacities[i] = 2
            for a in 0..<3 { truth.shDC[i * 3 + a] = (rng.uniform(0.1, 0.9) - 0.5) / GaussianCloud.shC0 }
        }
        let k = CameraIntrinsics(fx: 40, fy: 40, cx: 24, cy: 16, width: 48, height: 32)
        let views = (0..<3).map { v -> TrainingView in
            let camera = RenderCamera(pose: Pose.lookAt(eye: [Float(v) * 0.2 - 0.2, 0, 2], target: .zero), intrinsics: k, near: 0.05)
            let image = CPURasterizer.render(truth, camera: camera)
            return TrainingView(image: ColorImage(width: k.width, height: k.height, rgb: image.pixels), camera: camera)
        }
        var cloud = truth
        for i in cloud.shDC.indices { cloud.shDC[i] = 0 }
        var p = ColorSolver.Parameters()
        p.passes = 6
        p.threads = 2
        let passes = ColorSolver.solve(&cloud, views: views, parameters: p)
        #expect(passes.count == 6)
        #expect(passes[1].mse < 0.3 * passes[0].mse, "\(passes.map(\.mse))")
        #expect(passes[5].mse < 0.05 * passes[0].mse, "\(passes.map(\.mse))")
        // Every pass lowers the error (no overshoot with the damping).
        for k in 1..<passes.count { #expect(passes[k].mse <= passes[k - 1].mse * 1.0001) }
    }

    @Test func onlyUpdatesTheGivenRange() {
        var truth = GaussianCloud(count: 4, shDegree: 0)
        for i in 0..<4 {
            truth.positions[i * 3] = Float(i) * 0.3 - 0.45
            truth.logScales[i * 3] = log(0.1); truth.logScales[i * 3 + 1] = log(0.1); truth.logScales[i * 3 + 2] = log(0.005)
            truth.logitOpacities[i] = 2
            for a in 0..<3 { truth.shDC[i * 3 + a] = (0.8 - 0.5) / GaussianCloud.shC0 }
        }
        let k = CameraIntrinsics(fx: 60, fy: 60, cx: 48, cy: 24, width: 96, height: 48)
        let camera = RenderCamera(pose: Pose(axis: SIMD3(0, 1, 0), angle: 0, translation: SIMD3(0, 0, 1)), intrinsics: k, near: 0.05)
        let projected = DifferentiableRasterizer.project(truth, camera: camera)
        let image = DifferentiableRasterizer.forward(projected, camera: camera, patch: .full(k)).image
        let view = TrainingView(image: ColorImage(width: k.width, height: k.height, rgb: image), camera: camera)
        var cloud = truth
        for i in cloud.shDC.indices { cloud.shDC[i] = 0 }
        var p = ColorSolver.Parameters()
        p.only = 2..<4
        p.threads = 1
        ColorSolver.solve(&cloud, views: [view], parameters: p)
        for i in 0..<6 { #expect(cloud.shDC[i] == 0) }
        #expect(cloud.shDC[6] > 0.3 && cloud.shDC[9] > 0.3)
    }
}

@Suite struct ErrorSamplingTests {
    @Test func patchesFollowTheError() {
        let k = CameraIntrinsics(fx: 40, fy: 40, cx: 64, cy: 32, width: 128, height: 64)
        let views = (0..<2).map { _ in
            TrainingView(image: ColorImage(width: 128, height: 64), camera: RenderCamera(pose: .identity, intrinsics: k))
        }
        var p = SplatTrainer.Parameters()
        p.patchSize = 32
        p.patchesPerStep = 8
        p.errorSampling = 1
        var sampler = SplatTrainer.BatchSampler(seed: 3)
        _ = sampler.next(views: views, parameters: p)
        // All cells known, one of them with ten times the error of the others.
        for v in 0..<2 { for c in sampler.errors[v].indices { sampler.errors[v][c] = 0.01 } }
        sampler.errors[1][5] = 0.1 // cell (1, 1) of view 1
        var hits = 0, total = 0
        for _ in 0..<200 {
            for (view, patches) in sampler.next(views: views, parameters: p) {
                for patch in patches {
                    #expect(patch.x0 >= 0 && patch.x1 <= 128 && patch.y0 >= 0 && patch.y1 <= 64)
                    total += 1
                    let cx = (patch.x0 + patch.x1) / 2, cy = (patch.y0 + patch.y1) / 2
                    if view == 1 && (16..<80).contains(cx) && (16..<64).contains(cy) { hits += 1 }
                }
            }
        }
        // Weight 0.1 of 0.25 in total: about 40 % of the patches.
        #expect(Double(hits) / Double(total) > 0.3, "\(hits) of \(total)")
        // Recording overwrites the cell of the patch center.
        sampler.record([(0, [.init(x0: 0, y0: 0, x1: 32, y1: 32)])], errors: [[0.5]])
        #expect(sampler.errors[0][0] == 0.5)
    }
}

@Suite struct ViewCorrectionTests {
    @Test(arguments: [UInt64(1), 2])
    func poseGradientMatchesFiniteDifferences(seed: UInt64) {
        let (cloud, camera) = smallScene(seed: seed)
        var rng = SplitMix(seed: seed + 50)
        let weights = (0..<(16 * 16 * 3)).map { _ in rng.uniform(-1, 1) / 100 }
        func loss(_ delta: Pose) -> Double {
            var c = ViewCorrection()
            c.pose = delta
            return linearLoss(cloud, c.camera(camera), weights, background: .zero).0
        }
        // Analytic gradient at the identity correction.
        let projected = DifferentiableRasterizer.project(cloud, camera: camera)
        let f = DifferentiableRasterizer.forward(projected, camera: camera, patch: .full(camera.intrinsics))
        var screen = DifferentiableRasterizer.ScreenGradients(count: cloud.count)
        DifferentiableRasterizer.backwardPixels(projected, forward: f, dLdImage: weights, into: &screen)
        var g = CloudGradients(count: cloud.count)
        let analytic = DifferentiableRasterizer.backwardProjection(cloud, camera: camera, projected: projected, screen: screen, into: &g)
        // A rotation moves every splat at once, so it crosses the 1/255
        // cutoff sooner: smaller step than for the translation.
        for k in 0..<6 {
            let eps: Float = k < 3 ? 2e-4 : 1e-3
            var e = SIMD3<Float>.zero
            e[k % 3] = eps
            let plus = k < 3 ? Pose.exp(rotation: e, translation: .zero) : Pose.exp(rotation: .zero, translation: e)
            let minus = k < 3 ? Pose.exp(rotation: -e, translation: .zero) : Pose.exp(rotation: .zero, translation: -e)
            let numeric = (loss(plus) - loss(minus)) / Double(2 * eps)
            let a = Double(k < 3 ? analytic.rotation[k] : analytic.translation[k - 3])
            #expect(abs(a - numeric) <= 0.02 * abs(numeric) + 1e-4, "component \(k): \(a) vs \(numeric)")
        }
    }

    @Test func exposureGradientMatchesFiniteDifferences() {
        let (cloud, camera) = smallScene(seed: 4)
        var rng = SplitMix(seed: 9)
        let image = ColorImage(width: 16, height: 16, rgb: (0..<(16 * 16 * 3)).map { _ in rng.uniform(0.2, 0.8) })
        let views = [TrainingView(image: image, camera: camera)]
        var p = SplatTrainer.Parameters()
        p.ssimWeight = 1 // smooth, no L1 kinks
        p.optimizeExposure = true
        p.threads = 1
        var c = ViewCorrection()
        c.logGain = [0.1, -0.05, 0.2]
        c.bias = [0.02, -0.01, 0.03]
        let batch: SplatTrainer.Batch = [(0, [.full(camera.intrinsics)])]
        let g = SplatTrainer.gradients(cloud: cloud, views: views, batch: batch, parameters: p, corrections: [c]).views[0]
        func loss(_ c: ViewCorrection) -> Double {
            Double(SplatTrainer.gradients(cloud: cloud, views: views, batch: batch, parameters: p, corrections: [c]).loss)
        }
        let eps: Float = 1e-3
        for k in 0..<6 {
            var plus = c, minus = c
            if k < 3 { plus.logGain[k] += eps; minus.logGain[k] -= eps } else { plus.bias[k - 3] += eps; minus.bias[k - 3] -= eps }
            let numeric = (loss(plus) - loss(minus)) / Double(2 * eps)
            let a = Double(k < 3 ? g.logGain[k] : g.bias[k - 3])
            #expect(abs(a - numeric) <= 0.02 * abs(numeric) + 1e-4, "component \(k): \(a) vs \(numeric)")
        }
    }

    @Test func recoversExposureAndPoseOffset() {
        // Targets from the truth; view 1 rendered brighter and from a shifted pose.
        var rng = SplitMix(seed: 41)
        var truth = GaussianCloud(count: 60, shDegree: 0)
        for i in 0..<truth.count {
            truth.positions[i * 3] = rng.uniform(-0.8, 0.8)
            truth.positions[i * 3 + 1] = rng.uniform(-0.6, 0.6)
            truth.positions[i * 3 + 2] = rng.uniform(-0.1, 0.1)
            for a in 0..<3 { truth.logScales[i * 3 + a] = log(rng.uniform(0.06, 0.12)) }
            truth.logitOpacities[i] = 3
            for a in 0..<3 { truth.shDC[i * 3 + a] = rng.uniform(-1.5, 1.5) }
        }
        let k = CameraIntrinsics(fx: 40, fy: 40, cx: 24, cy: 16, width: 48, height: 32)
        let cameras = (0..<3).map { v in RenderCamera(pose: Pose.lookAt(eye: [Float(v) * 0.15 - 0.15, 0, 2], target: .zero), intrinsics: k, near: 0.05) }
        let offset = Pose.exp(rotation: [0, 0.004, 0], translation: [0.01, -0.005, 0])
        var views: [TrainingView] = []
        for (v, camera) in cameras.enumerated() {
            var render = camera
            if v == 1 { render.pose = (offset * camera.view).inverse }
            var pixels = CPURasterizer.render(truth, camera: render).pixels
            if v == 1 { pixels = pixels.map { $0 * 1.2 } }
            views.append(TrainingView(image: ColorImage(width: k.width, height: k.height, rgb: pixels), camera: camera))
        }
        var p = SplatTrainer.Parameters()
        p.patchesPerStep = 0
        p.optimizePoses = true
        p.optimizeExposure = true
        p.poseRotation = 0.0005
        p.poseTranslation = 0.0005
        p.exposure = 0.01
        p.correctionWarmup = 0
        p.logScale = 0; p.rotation = 0; p.logitOpacity = 0; p.shDC = 0; p.positionInitial = 1e-12; p.positionFinal = 1e-12
        p.threads = 1
        p.errorSampling = 0
        var trainer = SplatTrainer(cloud: truth, views: views, parameters: p)
        trainer.train(steps: 300)
        let c = trainer.corrections[1]
        #expect(abs(exp(c.logGain.x) - 1.2) < 0.05, "gain \(c.logGain), bias \(c.bias)")
        #expect(abs(c.pose.translation.x - 0.01) < 0.004, "translation \(c.pose.translation)")
        #expect(c.pose.c2.x > 0.002, "rotation about y: \(c.pose.c2.x), offset 0.004") // R02 = sin(angle)
        #expect(trainer.corrections[0].isIdentity)
    }
}
