#if canImport(Metal)
import Foundation
import Metal
import Testing
@testable import LiveSplatCore

/// GPU trainer (E64) against the CPU reference and against finite
/// differences; skipped without a GPU.
@Suite struct SceneTrainerTests {
    static let device = MTLCreateSystemDefaultDevice()

    struct Photo {
        var image: ColorImage
        var camera: RenderCamera
    }

    private func scene(degree: Int = 0) -> (GaussianCloud, [Photo]) {
        var cloud = randomCloud(300, degree: degree, seed: 21)
        for i in 0..<cloud.count {
            cloud.positions[i * 3 + 2] *= 0.3
            cloud.logitOpacities[i] = min(cloud.logitOpacities[i], 2)
        }
        cloud.normalizeRotations()
        let k = CameraIntrinsics(fx: 50, fy: 50, cx: 40, cy: 30, width: 80, height: 60)
        let views = (0..<3).map { v -> Photo in
            let camera = RenderCamera(pose: Pose.lookAt(eye: [Float(v) - 1, 0.3, 9], target: .zero), intrinsics: k)
            var rng = SplitMix(seed: UInt64(v) + 5)
            // The GPU stores photos in 8 bits.
            let image = ColorImage(width: 80, height: 60, rgb: (0..<(80 * 60 * 3)).map { _ in (rng.uniform(0, 1) * 255).rounded() / 255 })
            return Photo(image: image, camera: camera)
        }
        return (cloud, views)
    }

    private func trainer(_ cloud: GaussianCloud, _ views: [Photo], _ change: (inout SceneTrainer.Parameters) -> Void = { _ in }) throws -> SceneTrainer {
        var p = SceneTrainer.Parameters()
        p.coarseUntil = 0
        p.depthWeight = 0
        p.depthWeightFinal = 0
        change(&p)
        return try SceneTrainer(cloud: cloud, views: views.map { .init(camera: $0.camera, depth: nil) }, parameters: p, device: Self.device) { views[$0].image }
    }

    @Test(.enabled(if: device != nil)) func forwardMatchesCPU() throws {
        for degree in [0, 3] {
            let (cloud, views) = scene(degree: degree)
            let gpu = try trainer(cloud, views) { $0.shDegree = degree }
            let rendered = try gpu.render(views[1].camera).rgb
            let k = views[1].camera.intrinsics
            let cpu = DifferentiableRasterizer.forward(DifferentiableRasterizer.project(cloud, camera: views[1].camera),
                                                       camera: views[1].camera, patch: .full(k))
            let worst = zip(rendered, cpu.image).map { abs($0 - $1) }.max() ?? 0
            // Both stop early behind opaque splats, at different thresholds.
            #expect(worst < 4e-3, "degree \(degree): max deviation \(worst)")
        }
    }

    @Test(.enabled(if: device != nil)) func gradientsMatchCPU() throws {
        let (cloud, views) = scene()
        let gpu = try trainer(cloud, views) { $0.shDegree = 0 }
        let g = try gpu.gradients(view: 2, fraction: 0.5).splats
        let c = ReferenceGradient.evaluate(cloud, camera: views[2].camera, photo: views[2].image, ssimWeight: 0.2).gradients
        let s = gpu.floatsPerSplat
        func column(_ from: Int, _ n: Int) -> [Float] { (0..<cloud.count).flatMap { i in (0..<n).map { g[i * s + from + $0] / SceneTrainer.lossScale } } }
        for (name, a, b) in [("position", column(0, 3), c.positions), ("scale", column(3, 3), c.logScales), ("rotation", column(6, 4), c.rotations),
                             ("opacity", column(10, 1), c.logitOpacities), ("color", column(11, 3), c.shDC)] {
            let scale = b.map(abs).max() ?? 0
            let worst = zip(a, b).map { abs($0 - $1) }.max() ?? 0
            #expect(worst <= 0.01 * scale + 1e-9, "\(name): max deviation \(worst) of \(scale)")
        }
    }

    /// Whatever a photo shows where it is masked changes nothing, at full and at half size.
    @Test(.enabled(if: device != nil)) func maskedPixelsDoNotTrain() throws {
        let (cloud, views) = scene()
        let mask = PersonMask(width: 80, height: 60, hidden: (0..<4800).map { (20..<50).contains($0 % 80) && (10..<46).contains($0 / 80) })
        func run(_ paint: SIMD3<Float>?, fraction: Double) throws -> (splats: [Float], psnr: Double) {
            var p = SceneTrainer.Parameters()
            p.coarseUntil = 0.5
            let gpu = try SceneTrainer(cloud: cloud, views: views.map { .init(camera: $0.camera, depth: nil) }, parameters: p, device: Self.device,
                                       mask: { _ in paint == nil ? nil : mask }) { v in
                var image = views[v].image
                if let paint { for i in 0..<4800 where mask.hidden[i] { image[i % 80, i / 80] = paint } }
                return image
            }
            return (try gpu.gradients(view: 1, fraction: fraction).splats, try gpu.photoPSNR(1))
        }
        for fraction in [0.1, 0.9] {
            let dark = try run([0, 0, 0], fraction: fraction), bright = try run([1, 0, 1], fraction: fraction), without = try run(nil, fraction: fraction)
            #expect(dark.splats == bright.splats && dark.psnr == bright.psnr)
            #expect(dark.splats != without.splats && dark.splats.contains { $0 != 0 })
        }
    }

    /// A photo with half the weight pulls half as hard on the splats.
    @Test(.enabled(if: device != nil)) func blurredPhotosCountLess() throws {
        let (cloud, views) = scene()
        func gradient(_ blur: Float) throws -> [Float] {
            var p = SceneTrainer.Parameters()
            p.coarseUntil = 0
            p.blurLoss = 1.5
            p.opacityDecay = 0
            p.scaleDecay = 0
            return try SceneTrainer(cloud: cloud, views: views.map { .init(camera: $0.camera, depth: nil, blur: blur) }, parameters: p, device: Self.device) { views[$0].image }
                .gradients(view: 0, fraction: 0.5).splats
        }
        let sharp = try gradient(0), blurred = try gradient(1.5)
        for i in sharp.indices { #expect(approx(blurred[i], sharp[i] * 0.5, 1e-3 * abs(sharp[i]) + 1e-6)) }
        #expect(sharp.contains { $0 != 0 })
    }

    /// Sampling: every photo in the first round, blurred ones rarer afterwards, none never.
    @Test(.enabled(if: device != nil)) func blurredPhotosComeRarer() throws {
        let (cloud, views) = scene()
        var p = SceneTrainer.Parameters()
        p.blurSampling = 1.5
        let blurs: [Float] = [0, 1.5, 30]
        let own = (0..<3).map { SceneTrainer.View(camera: views[$0].camera, depth: nil, blur: blurs[$0]) }
        let gpu = try SceneTrainer(cloud: cloud, views: own, parameters: p, device: Self.device) { views[$0].image }
        #expect(gpu.nextRound().sorted() == [0, 1, 2])
        var visits = [0, 0, 0]
        for _ in 0..<100 { for v in gpu.nextRound() { visits[v] += 1 } }
        #expect(visits[0] == 100 && abs(visits[1] - 50) <= 1 && abs(visits[2] - 20) <= 1, "\(visits)")
    }

    /// Splats in front of the measured surface leave during the training.
    @Test(.enabled(if: device != nil)) func floatingSplatsAreCleared() throws {
        let k = CameraIntrinsics(fx: 60, fy: 60, cx: 40, cy: 30, width: 80, height: 60)
        let wall = DepthMap(width: 40, height: 30, meters: .init(repeating: 3, count: 1200))
        let views = (0..<4).map { i -> SceneTrainer.View in
            var pose = Pose.identity
            pose.translation = SIMD3(Float(i) * 0.05, 0, 0)
            return .init(camera: RenderCamera(pose: pose, intrinsics: k, near: 0.05), depth: wall)
        }
        var cloud = randomCloud(200, degree: 0, seed: 3)
        for i in 0..<200 {
            for a in 0..<2 { cloud.positions[i * 3 + a] = min(max(cloud.positions[i * 3 + a] * 0.1, -0.3), 0.3) } // in every view
            cloud.positions[i * 3 + 2] = i < 150 ? -3 : -1.2 // 50 in the middle of the room
            for a in 0..<3 { cloud.logScales[i * 3 + a] = -3.5 }
            cloud.logitOpacities[i] = 1
        }
        var p = SceneTrainer.Parameters()
        p.clearAt = [0.5]
        p.positionInitial = 1e-6
        p.positionFinal = 1e-6
        let gpu = try SceneTrainer(cloud: cloud, views: views, parameters: p, device: Self.device) { _ in ColorImage(width: 80, height: 60, fill: [0.5, 0.5, 0.5]) }
        try gpu.trainStep(fraction: 0.4)
        #expect(gpu.count == 200)
        try gpu.trainStep(fraction: 0.6)
        let left = gpu.cloud
        #expect((0..<left.count).allSatisfy { left.position($0).z < -2.5 })
        #expect(left.count >= 150)
    }

    /// Camera and higher SH bands against central differences of the loss.
    @Test(.enabled(if: device != nil)) func cameraAndHarmonicsMatchFiniteDifferences() throws {
        let (cloud, views) = scene(degree: 2)
        let v = 0, k = views[v].camera.intrinsics
        func loss(_ cloud: GaussianCloud, _ camera: RenderCamera) -> Double {
            let f = DifferentiableRasterizer.forward(DifferentiableRasterizer.project(cloud, camera: camera), camera: camera, patch: .full(k))
            return Double(PhotometricLoss.evaluate(rendered: f.image, target: views[v].image.rgb, width: k.width, height: k.height, ssimWeight: 0.2).loss)
        }
        let gpu = try trainer(cloud, views) { $0.shDegree = 2 }
        let (g, camera) = try gpu.gradients(view: v, fraction: 1)
        let scale = Double(SceneTrainer.lossScale)
        // Camera: six directions.
        for axis in 0..<6 {
            let h: Float = axis < 3 ? 0.0002 : 0.003
            func moved(_ sign: Float) -> RenderCamera {
                var w = SIMD3<Float>.zero, t = SIMD3<Float>.zero
                if axis < 3 { w[axis] = sign * h } else { t[axis - 3] = sign * h }
                var c = views[v].camera
                c.pose = (Pose.exp(rotation: w, translation: t) * c.view).inverse
                return c
            }
            let numeric = (loss(cloud, moved(1)) - loss(cloud, moved(-1))) / Double(2 * h), analytic = Double(camera[axis]) / scale
            #expect(abs(numeric - analytic) < 0.15 * abs(numeric) + 2e-3, "axis \(axis): \(analytic) vs \(numeric)")
        }
        // Harmonics: the derivative along the gradient itself.
        let s = gpu.floatsPerSplat, rest = 8 * 3
        var direction = [Float](repeating: 0, count: cloud.count * rest), square = 0.0
        for i in 0..<cloud.count {
            for j in 0..<rest { let d = g[i * s + 14 + j]; direction[i * rest + j] = d; square += Double(d) * Double(d) }
        }
        let h = 0.3 / square.squareRoot()
        func shifted(_ sign: Double) -> GaussianCloud {
            var c = cloud
            for j in direction.indices { c.shRest[j] += Float(sign * h) * direction[j] }
            return c
        }
        let numeric = (loss(shifted(1), views[v].camera) - loss(shifted(-1), views[v].camera)) / (2 * h)
        #expect(abs(numeric - square / scale) < 0.05 * numeric, "harmonics \(square / scale) vs \(numeric)")
    }

    @Test(.enabled(if: device != nil)) func trainingLowersTheError() throws {
        // Photos rendered from a target cloud, start with shifted colors.
        let (target, base) = scene()
        let views = base.map { v -> Photo in
            let p = CPURasterizer.render(target, camera: v.camera).pixels
            return Photo(image: ColorImage(width: 80, height: 60, rgb: p.map { min(max($0, 0), 1) }), camera: v.camera)
        }
        var start = target
        for i in start.shDC.indices { start.shDC[i] += i % 2 == 0 ? 0.8 : -0.8 }
        let gpu = try trainer(start, views) { $0.shDC = 0.02; $0.optimizePoses = false }
        try gpu.trainStep(fraction: 0)
        let before = gpu.lastStats.mse
        for i in 0..<120 { try gpu.trainStep(fraction: Double(i) / 120) }
        #expect(gpu.lastStats.mse < 0.3 * before, "\(before) -> \(gpu.lastStats.mse)")
        let finite = gpu.cloud.positions.filter { !$0.isFinite }.isEmpty
        #expect(finite)
    }

    /// The LiDAR term alone pulls a wall of splats onto the measured surface.
    @Test(.enabled(if: device != nil)) func depthPullsSplatsToTheSurface() throws {
        let k = CameraIntrinsics(fx: 60, fy: 60, cx: 40, cy: 30, width: 80, height: 60)
        let camera = RenderCamera(pose: .identity, intrinsics: k)
        var cloud = GaussianCloud(count: 20 * 15, shDegree: 0)
        for i in 0..<cloud.count {
            cloud.positions[i * 3] = (Float(i % 20) - 9.5) * 0.15
            cloud.positions[i * 3 + 1] = (Float(i / 20) - 7) * 0.15
            cloud.positions[i * 3 + 2] = -2.15
            for a in 0..<3 { cloud.logScales[i * 3 + a] = log(0.08) }
            cloud.logitOpacities[i] = 2
        }
        let gray = ColorImage(width: 80, height: 60, fill: SIMD3(repeating: 0.5))
        var p = SceneTrainer.Parameters()
        p.coarseUntil = 0
        p.depthWeight = 1
        p.depthWeightFinal = 1
        // Two millimeters per step; a single camera has next to no extent.
        p.positionInitial = 0.002 / SceneTrainer.sceneExtent(cameras: [camera])
        p.positionFinal = p.positionInitial
        // Only the movement counts here: at the default rates a splat off the surface
        // fades out before it arrives.
        p.logitOpacity = 0.04
        p.logScale = 0.005
        p.optimizePoses = false
        p.densifyEvery = .max
        let depth = DepthMap(width: 40, height: 30, meters: .init(repeating: 2, count: 1200))
        let gpu = try SceneTrainer(cloud: cloud, views: [.init(camera: camera, depth: depth)], parameters: p, device: Self.device) { _ in gray }
        for _ in 0..<150 { try gpu.trainStep(fraction: 0.5) }
        let c = gpu.cloud
        let z = (0..<c.count).map { -c.positions[$0 * 3 + 2] }.sorted()
        #expect(abs(z[z.count / 2] - 2) < 0.05, "median depth \(z[z.count / 2])")
    }

    /// Cutouts far off the image center, forward and backward.
    @Test(.enabled(if: device != nil)) func cutoutsMatchCPU() throws {
        let (cloud, views) = scene()
        let crop = PhotoCrop(x: 0, y: 6, width: 24, height: 40)
        let parts = views.map { Photo(image: crop.applied(to: $0.image), camera: crop.applied(to: $0.camera)) }
        let gpu = try trainer(cloud, parts) { $0.shDegree = 0; $0.photoWidth = 80 }
        let part = try gpu.render(parts[1].camera), cpu = CPURasterizer.render(cloud, camera: parts[1].camera).pixels
        #expect(part.width == 24 && part.height == 40 && gpu.photoWidth == 80)
        #expect((zip(part.rgb, cpu).map { abs($0 - $1) }.max() ?? 1) < 4e-3)
        let g = try gpu.gradients(view: 2, fraction: 0.5).splats, s = gpu.floatsPerSplat
        let c = ReferenceGradient.evaluate(cloud, camera: parts[2].camera, photo: parts[2].image, ssimWeight: 0.2).gradients
        let scale = c.positions.map(abs).max() ?? 0
        var worst: Float = 0
        for i in 0..<cloud.count {
            for axis in 0..<3 {
                let own: Float = g[i * s + axis] / SceneTrainer.lossScale
                worst = max(worst, abs(own - c.positions[i * 3 + axis]))
            }
        }
        #expect(worst <= 0.01 * scale + 1e-9, "\(worst) of \(scale)")
    }

    /// Both backward kernels are the same sum (E86).
    @Test(.enabled(if: device != nil)) func groupedBackwardIsTheSame() throws {
        let (cloud, views) = scene()
        let gpu = try trainer(cloud, views) { $0.shDegree = 0 }
        let single = try gpu.gradients(view: 1, fraction: 0.5), grouped = try gpu.gradients(view: 1, fraction: 0.5, grouped: true)
        let scale = single.splats.map(abs).max() ?? 0
        let worst = zip(single.splats, grouped.splats).map { abs($0 - $1) }.max() ?? 1
        #expect(scale > 0 && worst < 1e-3 * scale, "\(worst) of \(scale)")
        // The training looks at both and says which one it takes.
        try gpu.trainStep(fraction: 0)
        let timing = try #require(gpu.backwardTiming)
        #expect(timing.agrees && timing.single > 0 && timing.grouped > 0, "\(timing)")
        let before = gpu.cloud.positions
        try gpu.trainStep(fraction: 0.01)
        let after = gpu.cloud.positions, finite = after.allSatisfy { $0.isFinite }
        #expect(before != after && finite)
    }

    /// What the viewer gets during the training (E89) is what the training holds.
    @Test(.enabled(if: device != nil)) func packsItsSplatsForTheViewer() throws {
        let (cloud, views) = scene()
        let gpu = try trainer(cloud, views)
        for i in 0..<5 { try gpu.trainStep(fraction: 0.8 + Double(i) / 100) }
        let live = gpu.prepared(), reference = PreparedSplats(gpu.cloud)
        #expect(live.packed.core == reference.packed.core && live.packed.rest == reference.packed.rest && live.chunks == reference.chunks)
        #expect(gpu.prepared(shDegree: 0).packed.rest.isEmpty)
    }

    @Test(.enabled(if: device != nil)) func exposureIsRecovered() throws {
        let (cloud, base) = scene()
        // The middle photo is 20 % darker than the scene.
        let views = base.enumerated().map { n, v -> Photo in
            let p = CPURasterizer.render(cloud, camera: v.camera).pixels, gain: Float = n == 1 ? 0.8 : 1
            return Photo(image: ColorImage(width: 80, height: 60, rgb: p.map { min(max($0 * gain, 0), 1) }), camera: v.camera)
        }
        let gpu = try trainer(cloud, views) { $0.optimizePoses = false }
        for i in 0..<60 { try gpu.trainStep(fraction: Double(i) / 60) }
        let ratio = gpu.gains[1] / gpu.gains[0]
        #expect(abs(ratio.x - 0.8) < 0.04 && abs(ratio.y - 0.8) < 0.04 && abs(ratio.z - 0.8) < 0.04, "\(ratio)")
    }
}
#endif
