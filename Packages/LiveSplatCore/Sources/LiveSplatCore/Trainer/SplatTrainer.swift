// CPU reference trainer (M4): Adam on all splat parameters with the learning
// rates of msplat / 3DGS, loss L1 + 0.2 D-SSIM, tile batches (T5) and a
// flatness regularizer for the surface splats from M3.
//
// It defines what the Metal trainer must reproduce and measures the training
// recipe on Linux. Densification is not part of M4: the start comes from the
// dense instant splats (T1/T2), new splats at error pixels follow in M5 (T4).

import Foundation

public struct TrainingView: Sendable {
    public var image: ColorImage
    public var camera: RenderCamera
    /// Sensor depth (LiDAR resolution, meters, 0 = none) for new splats at
    /// error pixels (T4); optional.
    public var depth: DepthMap?

    public init(image: ColorImage, camera: RenderCamera, depth: DepthMap? = nil) {
        precondition(image.width == camera.intrinsics.width && image.height == camera.intrinsics.height)
        self.image = image
        self.camera = camera
        self.depth = depth
    }

    /// Nearest depth sample at an image pixel, nil without a measurement.
    public func depth(x: Float, y: Float) -> Float? {
        guard let depth else { return nil }
        let dx = min(max(Int(x * Float(depth.width) / Float(image.width)), 0), depth.width - 1)
        let dy = min(max(Int(y * Float(depth.height) / Float(image.height)), 0), depth.height - 1)
        let d = depth.meters[dy * depth.width + dx]
        return d > 0 && d.isFinite ? d : nil
    }
}

/// Per-keyframe correction (T7): a small rigid motion applied in camera
/// space (view' = pose * view) and an affine exposure per channel,
/// rendered' = exp(logGain) * rendered + bias.
public struct ViewCorrection: Sendable, Equatable {
    public var pose: Pose = .identity
    public var logGain: SIMD3<Float> = .zero
    public var bias: SIMD3<Float> = .zero
    public init() {}

    public func camera(_ c: RenderCamera) -> RenderCamera {
        guard pose != .identity else { return c }
        var out = c
        out.pose = (pose * c.view).inverse
        return out
    }

    public var isIdentity: Bool { self == ViewCorrection() }
}

/// Gradient of the loss for one view's correction.
public struct ViewGradient: Sendable {
    public var rotation = SIMD3<Float>.zero
    public var translation = SIMD3<Float>.zero
    public var logGain = SIMD3<Float>.zero
    public var bias = SIMD3<Float>.zero
    public init() {}
}

public struct SplatTrainer: Sendable {
    public struct Parameters: Sendable {
        // Learning rates (msplat / 3DGS). Positions are scaled by the scene
        // extent and decay log-linearly to `positionFinal` over `scheduleSteps`.
        public var positionInitial: Float = 0.000_16
        public var positionFinal: Float = 0.000_001_6
        public var scheduleSteps = 7000
        public var logScale: Float = 0.005
        public var rotation: Float = 0.001
        public var shDC: Float = 0.0025
        public var logitOpacity: Float = 0.05
        public var beta1: Float = 0.9
        public var beta2: Float = 0.999
        public var epsilon: Float = 1e-15

        public var ssimWeight: Float = 0.2
        /// Weight of mean(s_min / s_max) over the splats seen in a step; only
        /// the smallest axis is pushed, and not below `flatnessFloor`.
        public var flatness: Float = 0
        public var flatnessFloor: Float = 0.01

        /// Tile batches (T5): patches per step and their edge in pixels.
        /// `patchesPerStep == 0` trains on one full image per step (3DGS).
        public var patchesPerStep = 16
        public var patchSize = 64
        /// T4: share of the patches drawn in proportion to the last L1 error
        /// of their cell (cells of `patchSize`, one grid per view); the rest
        /// is drawn uniformly. Unvisited cells count as error 1, so every
        /// cell is seen early. CPU trainer only for now.
        public var errorSampling: Float = 1

        /// Splats below this opacity are removed every `pruneEvery` steps (0 = never).
        public var pruneEvery = 500
        public var pruneOpacity: Float = 0.005

        /// T8: the first `coarseSteps` steps train on views downsampled by
        /// `coarseFactor` (same patch size, so each patch covers more scene).
        public var coarseSteps = 0
        public var coarseFactor = 2

        /// T7: optimize a pose and an exposure correction per keyframe. The
        /// first view stays fixed (it anchors scene position and brightness).
        public var optimizePoses = false
        public var optimizeExposure = false
        public var poseRotation: Float = 0.000_1
        public var poseTranslation: Float = 0.000_1
        public var exposure: Float = 0.001
        /// Corrections start after this many steps, once the splats roughly
        /// fit; earlier their gradients mostly absorb the model's own error.
        public var correctionWarmup = 500

        /// Live training (M6): this share of the uniformly drawn patches comes
        /// from the `recentViews` newest views, the rest from all (0 = off).
        public var recentViews = 0
        public var recentShare: Float = 0.7

        /// T4: every `densifyEvery` steps (0 = off) one view (round robin) is
        /// rendered in full; each `densifyBlock` square whose mean L1 error
        /// exceeds `densifyError` gets a new flat splat at the sensor depth,
        /// facing the camera, in the target color. Needs view depth.
        public var densifyEvery = 0
        public var densifyBlock = 4
        public var densifyError: Float = 0.12
        public var densifyMax = 2000
        public var maxSplats = 3_000_000

        /// T4: a splat whose Adam step ratio |m| / sqrt(v) stays below
        /// `freezeRatio` for `freezeAfter` steps in which it was seen is
        /// frozen (0 = off): Adam skips it until new views or splats arrive.
        public var freezeAfter = 0
        public var freezeRatio: Float = 0.05

        /// T6: loss in YCbCr with the luma weighted `lumaWeight` times each
        /// chroma channel (0 = loss in RGB, as in 3DGS).
        public var lumaWeight: Float = 0

        /// Only the base color is trained (baseline for the color solver, T3).
        public var colorOnly = false

        public var background: SIMD3<Float> = .zero
        public var seed: UInt64 = 1
        /// Patches are processed in parallel on this many threads.
        public var threads = ProcessInfo.processInfo.activeProcessorCount

        public init() {}
    }

    public struct StepReport: Sendable {
        public var step: Int
        public var loss: Float
        public var l1: Float
        public var ssim: Float
        public var pruned: Int
        public var splats: Int
        /// New splats at error pixels in this step (T4).
        public var added = 0
        public var frozen = 0
    }

    public var parameters: Parameters
    public internal(set) var cloud: GaussianCloud
    public private(set) var views: [TrainingView]
    /// Downsampled views for the coarse phase (T8), empty without it.
    private var coarseViews: [TrainingView] = []
    public private(set) var step = 0
    /// Scene extent for the position learning rate (3DGS: 1.1 x the largest
    /// camera distance from the camera centroid).
    public private(set) var extent: Float

    /// Corrections per training view (T7).
    public internal(set) var corrections: [ViewCorrection]
    private var viewMoments: [[Float]]
    private var viewSteps: [Int]

    private var moment1: CloudGradients
    private var moment2: CloudGradients
    private var sampler: BatchSampler
    /// T4 freezing: steps in a row a splat was seen and quiet, and the mask.
    private var quiet: [UInt16] = []
    public private(set) var frozen: [Bool] = []
    public var frozenCount: Int { frozen.reduce(0) { $0 + ($1 ? 1 : 0) } }

    public init(cloud: GaussianCloud, views: [TrainingView], parameters: Parameters = Parameters()) {
        precondition(!views.isEmpty)
        self.parameters = parameters
        self.cloud = cloud
        self.views = views
        extent = Self.sceneExtent(views)
        corrections = .init(repeating: ViewCorrection(), count: views.count)
        viewMoments = .init(repeating: .init(repeating: 0, count: 24), count: views.count)
        viewSteps = .init(repeating: 0, count: views.count)
        moment1 = CloudGradients(count: cloud.count)
        moment2 = CloudGradients(count: cloud.count)
        sampler = BatchSampler(seed: parameters.seed)
        Self.normalizeRotations(&self.cloud)
        if parameters.coarseSteps > 0 && parameters.coarseFactor > 1 {
            coarseViews = views.map { v in
                let image = v.image.downsampled(by: parameters.coarseFactor)
                var camera = v.camera
                camera.intrinsics = v.camera.intrinsics.scaled(toWidth: image.width, height: image.height)
                return TrainingView(image: image, camera: camera, depth: v.depth)
            }
        }
    }

    public var positionLearningRate: Float {
        Self.positionLearningRate(step: step, extent: extent, parameters: parameters)
    }

    // MARK: Batches

    public typealias Batch = [(view: Int, patches: [DifferentiableRasterizer.Patch])]

    /// Draws the views and patches of each step; shared with the Metal trainer
    /// so both see the same batches for the same seed.
    public struct BatchSampler: Sendable {
        var rng: SplitMix64
        /// Last L1 error per cell, per view (T4); empty until first used.
        var errors: [[Float]] = []
        var cellsX: [Int] = []
        var cellSize = 0
        public init(seed: UInt64) { rng = SplitMix64(seed: seed) }

        mutating func uniform() -> Float { Float(rng.next() >> 40) / Float(1 << 24) }

        mutating func prepare(cameras: [CameraIntrinsics], cell: Int) {
            guard errors.isEmpty || cellSize != cell else { return }
            cellSize = cell
            cellsX = cameras.map { ($0.width + cell - 1) / cell }
            errors = cameras.map { k in
                return [Float](repeating: 1, count: ((k.width + cell - 1) / cell) * ((k.height + cell - 1) / cell))
            }
        }

        /// Stores the L1 error of each patch in the cell of its center.
        public mutating func record(_ batch: Batch, errors patchErrors: [[Float]]) {
            guard !errors.isEmpty else { return }
            for (entry, list) in zip(batch, patchErrors) {
                for (patch, e) in zip(entry.patches, list) {
                    let cx = ((patch.x0 + patch.x1) / 2) / cellSize, cy = ((patch.y0 + patch.y1) / 2) / cellSize
                    errors[entry.view][cy * cellsX[entry.view] + cx] = e
                }
            }
        }

        public mutating func next(views: [TrainingView], parameters: Parameters) -> Batch {
            next(cameras: views.map(\.camera.intrinsics), parameters: parameters)
        }

        /// Same, from the image sizes alone (the Metal trainer keeps no CPU images).
        public mutating func next(cameras: [CameraIntrinsics], parameters: Parameters) -> Batch {
            if parameters.patchesPerStep == 0 {
                let v = pickView(count: cameras.count, parameters: parameters)
                return [(v, [.full(cameras[v])])]
            }
            if parameters.errorSampling > 0 { prepare(cameras: cameras, cell: parameters.patchSize) }
            var byView: [Int: [DifferentiableRasterizer.Patch]] = [:]
            for _ in 0..<parameters.patchesPerStep {
                if parameters.errorSampling > 0 && uniform() < parameters.errorSampling {
                    let (v, patch) = drawByError(cameras: cameras, size: parameters.patchSize)
                    byView[v, default: []].append(patch)
                    continue
                }
                let v = pickView(count: cameras.count, parameters: parameters)
                let k = cameras[v]
                let pw = min(parameters.patchSize, k.width), ph = min(parameters.patchSize, k.height)
                let x0 = Int(rng.next() % UInt64(k.width - pw + 1)), y0 = Int(rng.next() % UInt64(k.height - ph + 1))
                byView[v, default: []].append(.init(x0: x0, y0: y0, x1: x0 + pw, y1: y0 + ph))
            }
            return byView.keys.sorted().map { ($0, byView[$0]!) }
        }

        /// Uniform over all views, or biased to the newest (live training).
        mutating func pickView(count: Int, parameters: Parameters) -> Int {
            let recent = min(parameters.recentViews, count)
            if recent > 0 && recent < count && uniform() < parameters.recentShare {
                return count - recent + Int(rng.next() % UInt64(recent))
            }
            return Int(rng.next() % UInt64(count))
        }

        /// A cell with probability proportional to its error; the patch is
        /// centered on a random point of the cell, kept inside the image.
        mutating func drawByError(cameras: [CameraIntrinsics], size: Int) -> (Int, DifferentiableRasterizer.Patch) {
            let total = errors.reduce(Float(0)) { $0 + $1.reduce(0, +) }
            var target = uniform() * total
            var view = errors.count - 1, cell = errors[view].count - 1
            search: for (v, list) in errors.enumerated() {
                for (c, e) in list.enumerated() {
                    target -= e
                    if target < 0 { view = v; cell = c; break search }
                }
            }
            let k = cameras[view]
            let pw = min(size, k.width), ph = min(size, k.height)
            let cx = (cell % cellsX[view]) * cellSize + Int(rng.next() % UInt64(cellSize))
            let cy = (cell / cellsX[view]) * cellSize + Int(rng.next() % UInt64(cellSize))
            let x0 = min(max(cx - pw / 2, 0), k.width - pw), y0 = min(max(cy - ph / 2, 0), k.height - ph)
            return (view, .init(x0: x0, y0: y0, x1: x0 + pw, y1: y0 + ph))
        }
    }

    /// 3DGS: 1.1 x the largest camera distance from the camera centroid.
    public static func sceneExtent(_ views: [TrainingView]) -> Float {
        sceneExtent(cameras: views.map(\.camera))
    }

    public static func sceneExtent(cameras: [RenderCamera]) -> Float {
        let centers = cameras.map(\.position)
        let centroid = centers.reduce(SIMD3<Float>.zero, +) / Float(centers.count)
        let radius = centers.map { (($0 - centroid) * ($0 - centroid)).sum().squareRoot() }.max() ?? 0
        return max(1.1 * radius, 0.1)
    }

    /// Log-linear decay from `positionInitial` to `positionFinal`, times the extent.
    public static func positionLearningRate(step: Int, extent: Float, parameters p: Parameters) -> Float {
        let t = min(1, Float(step) / Float(max(1, p.scheduleSteps)))
        return exp(log(p.positionInitial) * (1 - t) + log(p.positionFinal) * t) * extent
    }

    // MARK: Gradients

    /// Loss and gradient of one batch (no update). Public for tests.
    public static func gradients(cloud: GaussianCloud, views: [TrainingView],
                                 batch: Batch,
                                 parameters: Parameters, corrections: [ViewCorrection]? = nil)
        -> (loss: Float, l1: Float, ssim: Float, gradients: CloudGradients, seen: [Bool], patchErrors: [[Float]], views: [ViewGradient]) {
        let totalPatches = batch.reduce(0) { $0 + $1.patches.count }
        let scale = 1 / Float(max(1, totalPatches))
        // One result slot per view group, computed in parallel.
        let groups = batch.count
        let slots = Slots<(Float, Float, Float, CloudGradients, [Bool], [Float], ViewGradient)>(count: groups)
        let work: @Sendable (Int) -> Void = { g in
            let entry = batch[g]
            let view = views[entry.view]
            let correction = corrections?[entry.view] ?? ViewCorrection()
            let camera = correction.camera(view.camera)
            let gain = SIMD3<Float>(exp(correction.logGain.x), exp(correction.logGain.y), exp(correction.logGain.z))
            var viewGradient = ViewGradient()
            let projected = DifferentiableRasterizer.project(cloud, camera: camera)
            var screen = DifferentiableRasterizer.ScreenGradients(count: cloud.count)
            var loss: Float = 0, l1: Float = 0, ssim: Float = 0
            var errors: [Float] = []
            for patch in entry.patches {
                let f = DifferentiableRasterizer.forward(projected, camera: camera, patch: patch,
                                                         background: parameters.background)
                let target = crop(view.image, patch)
                var rendered = f.image
                if !correction.isIdentity {
                    for k in rendered.indices { rendered[k] = gain[k % 3] * rendered[k] + correction.bias[k % 3] }
                }
                var r = parameters.lumaWeight > 0
                    ? PhotometricLoss.evaluateYCbCr(rendered: rendered, target: target, width: patch.width, height: patch.height,
                                                    ssimWeight: parameters.ssimWeight, scale: scale, lumaWeight: parameters.lumaWeight)
                    : PhotometricLoss.evaluate(rendered: rendered, target: target, width: patch.width,
                                               height: patch.height, ssimWeight: parameters.ssimWeight, scale: scale)
                loss += r.loss; l1 += r.l1 * scale; ssim += r.ssim * scale
                errors.append(r.l1)
                if !correction.isIdentity || parameters.optimizeExposure {
                    for k in r.gradient.indices {
                        let c = k % 3, g = r.gradient[k]
                        viewGradient.logGain[c] += g * gain[c] * f.image[k]
                        viewGradient.bias[c] += g
                        r.gradient[k] = g * gain[c]
                    }
                }
                DifferentiableRasterizer.backwardPixels(projected, forward: f, dLdImage: r.gradient, into: &screen)
            }
            var grads = CloudGradients(count: cloud.count)
            let poseGradient = DifferentiableRasterizer.backwardProjection(cloud, camera: camera, projected: projected,
                                                                           screen: screen, into: &grads)
            viewGradient.rotation = poseGradient.rotation
            viewGradient.translation = poseGradient.translation
            var seen = [Bool](repeating: false, count: cloud.count)
            for i in 0..<cloud.count where screen.opacity[i] != 0 || screen.color[i] != .zero { seen[i] = true }
            slots[g] = (loss, l1, ssim, grads, seen, errors, viewGradient)
        }
        if groups > 1 && parameters.threads > 1 {
            DispatchQueue.concurrentPerform(iterations: groups, execute: work)
        } else {
            for g in 0..<groups { work(g) }
        }
        var total = CloudGradients(count: cloud.count)
        var seen = [Bool](repeating: false, count: cloud.count)
        var loss: Float = 0, l1: Float = 0, ssim: Float = 0
        var patchErrors: [[Float]] = []
        var viewGradients: [ViewGradient] = []
        for r in slots.values {
            guard let r else { continue }
            patchErrors.append(r.5)
            viewGradients.append(r.6)
            loss += r.0; l1 += r.1; ssim += r.2
            total.add(r.3)
            for i in seen.indices where r.4[i] { seen[i] = true }
        }
        return (loss, l1, ssim, total, seen, patchErrors, viewGradients)
    }

    static func crop(_ image: ColorImage, _ p: DifferentiableRasterizer.Patch) -> [Float] {
        var out = [Float](repeating: 0, count: p.width * p.height * 3)
        for y in p.y0..<p.y1 {
            let src = (y * image.width + p.x0) * 3, dst = (y - p.y0) * p.width * 3
            for k in 0..<(p.width * 3) { out[dst + k] = image.rgb[src + k] }
        }
        return out
    }

    /// Adds the flatness term for the seen splats; returns its loss.
    static func addFlatness(cloud: GaussianCloud, seen: [Bool], weight: Float, floor: Float, into g: inout CloudGradients) -> Float {
        guard weight > 0 else { return 0 }
        let count = seen.reduce(0) { $0 + ($1 ? 1 : 0) }
        guard count > 0 else { return 0 }
        var loss: Float = 0
        for i in 0..<cloud.count where seen[i] {
            let l = cloud.logScales[(i * 3)..<(i * 3 + 3)]
            let lo = l.indices.min { l[$0] < l[$1] }!, hi = l.indices.max { l[$0] < l[$1] }!
            let ratio = exp(l[lo] - l[hi])
            loss += ratio
            guard ratio > floor else { continue }
            g.logScales[lo] += weight * ratio / Float(count) // d ratio / d log s_min = ratio
        }
        return weight * loss / Float(count)
    }

    // MARK: Step

    @discardableResult
    public mutating func train(steps: Int) -> StepReport {
        var last = StepReport(step: step, loss: 0, l1: 0, ssim: 0, pruned: 0, splats: cloud.count)
        var added = 0
        for _ in 0..<steps {
            last = trainStep()
            added += last.added
        }
        last.added = added
        return last
    }

    public mutating func trainStep() -> StepReport {
        let coarse = step < parameters.coarseSteps && !coarseViews.isEmpty
        if step == parameters.coarseSteps && !coarseViews.isEmpty { sampler.errors = [] } // new cell grid
        let active = coarse ? coarseViews : views
        let batch = sampler.next(views: active, parameters: parameters)
        let optimizeViews = parameters.optimizePoses || parameters.optimizeExposure
        var (loss, l1, ssim, g, seen, patchErrors, viewGradients) = Self.gradients(
            cloud: cloud, views: active, batch: batch, parameters: parameters, corrections: optimizeViews ? corrections : nil)
        if optimizeViews {
            for (entry, vg) in zip(batch, viewGradients) where entry.view != 0 && step >= parameters.correctionWarmup { updateCorrection(entry.view, vg) }
        }
        if parameters.errorSampling > 0 { sampler.record(batch, errors: patchErrors) }
        loss += Self.addFlatness(cloud: cloud, seen: seen, weight: parameters.flatness,
                                 floor: parameters.flatnessFloor, into: &g)
        step += 1
        adam(g)
        if parameters.freezeAfter > 0 { updateFreezing(seen: seen) }
        Self.normalizeRotations(&cloud)
        var pruned = 0
        if parameters.pruneEvery > 0 && step % parameters.pruneEvery == 0 {
            pruned = prune()
        }
        var added = 0
        if parameters.densifyEvery > 0 && step % parameters.densifyEvery == 0 && !coarse {
            added = densify(view: (step / parameters.densifyEvery - 1) % views.count)
        }
        var report = StepReport(step: step, loss: loss, l1: l1, ssim: ssim, pruned: pruned, splats: cloud.count, added: added)
        if parameters.freezeAfter > 0 { report.frozen = frozenCount }
        return report
    }

    /// Adam on one view's correction, counted in that view's own steps; the
    /// pose increment is composed on the left (camera space).
    mutating func updateCorrection(_ v: Int, _ g: ViewGradient) {
        let p = parameters
        viewSteps[v] += 1
        let t = Float(viewSteps[v])
        let bc1 = 1 - pow(p.beta1, t), bc2 = 1 - pow(p.beta2, t)
        let grads: [Float] = [g.rotation.x, g.rotation.y, g.rotation.z, g.translation.x, g.translation.y, g.translation.z,
                              g.logGain.x, g.logGain.y, g.logGain.z, g.bias.x, g.bias.y, g.bias.z]
        let rates: [Float] = [p.optimizePoses ? p.poseRotation : 0, p.optimizePoses ? p.poseTranslation : 0,
                              p.optimizeExposure ? p.exposure : 0, p.optimizeExposure ? p.exposure : 0]
        var delta = [Float](repeating: 0, count: 12)
        for k in 0..<12 {
            let m = p.beta1 * viewMoments[v][k] + (1 - p.beta1) * grads[k]
            let s = p.beta2 * viewMoments[v][12 + k] + (1 - p.beta2) * grads[k] * grads[k]
            viewMoments[v][k] = m
            viewMoments[v][12 + k] = s
            delta[k] = -rates[k / 3] / bc1 * m / (s.squareRoot() / bc2.squareRoot() + 1e-12)
        }
        var c = corrections[v]
        if p.optimizePoses {
            c.pose = Pose.exp(rotation: SIMD3(delta[0], delta[1], delta[2]), translation: SIMD3(delta[3], delta[4], delta[5])) * c.pose
        }
        if p.optimizeExposure {
            c.logGain += SIMD3(delta[6], delta[7], delta[8])
            c.bias += SIMD3(delta[9], delta[10], delta[11])
        }
        corrections[v] = c
    }

    mutating func adam(_ g: CloudGradients) {
        let p = parameters
        let bc1 = 1 - pow(p.beta1, Float(step)), bc2 = 1 - pow(p.beta2, Float(step))
        let frozen = self.frozen
        let anyFrozen = frozen.contains(true)
        func update(_ values: inout [Float], _ m: inout [Float], _ v: inout [Float], _ grad: [Float], _ lr: Float) {
            let stepSize = lr / bc1, root = bc2.squareRoot()
            let stride = values.count / max(1, cloud.count)
            for i in values.indices {
                if anyFrozen && frozen[i / stride] { continue }
                let gi = grad[i]
                m[i] = p.beta1 * m[i] + (1 - p.beta1) * gi
                v[i] = p.beta2 * v[i] + (1 - p.beta2) * gi * gi
                values[i] -= stepSize * m[i] / (v[i].squareRoot() / root + p.epsilon)
            }
        }
        if !p.colorOnly {
            update(&cloud.positions, &moment1.positions, &moment2.positions, g.positions, positionLearningRate)
            update(&cloud.logScales, &moment1.logScales, &moment2.logScales, g.logScales, p.logScale)
            update(&cloud.rotations, &moment1.rotations, &moment2.rotations, g.rotations, p.rotation)
            update(&cloud.logitOpacities, &moment1.logitOpacities, &moment2.logitOpacities, g.logitOpacities, p.logitOpacity)
        }
        update(&cloud.shDC, &moment1.shDC, &moment2.shDC, g.shDC, p.shDC)
    }

    static func normalizeRotations(_ cloud: inout GaussianCloud) {
        for i in 0..<cloud.count {
            var q = cloud.rotation(i)
            let n = (q * q).sum().squareRoot()
            q = n > 1e-12 ? q / n : SIMD4(0, 0, 0, 1)
            for k in 0..<4 { cloud.rotations[i * 4 + k] = q[k] }
        }
    }

    // MARK: Live training

    /// Takes over a cloud changed by the instant splatter: `removed` are the
    /// ascending indices it dropped from the trainer's cloud, everything past
    /// the remaining splats is new. Adam moments follow (new splats start at
    /// zero). A new view is appended; beyond `maxViews` the oldest are dropped
    /// to bound memory.
    public mutating func sync(cloud newCloud: GaussianCloud, removed: [Int], newView: TrainingView?, maxViews: Int = .max) {
        precondition(newCloud.count >= cloud.count - removed.count, "the splatter only removes and appends")
        if !removed.isEmpty {
            moment1.remove(removed)
            moment2.remove(removed)
        }
        let added = newCloud.count - moment1.count
        if added > 0 {
            moment1.append(zeros: added)
            moment2.append(zeros: added)
        }
        cloud = newCloud
        Self.normalizeRotations(&cloud)
        resetFreezing()
        if let newView {
            views.append(newView)
            corrections.append(ViewCorrection())
            viewMoments.append(.init(repeating: 0, count: 24))
            viewSteps.append(0)
            if views.count > maxViews {
                let drop = views.count - maxViews
                views.removeFirst(drop)
                corrections.removeFirst(drop)
                viewMoments.removeFirst(drop)
                viewSteps.removeFirst(drop)
            }
            sampler.errors = [] // new cell grid for error sampling
            extent = Self.sceneExtent(views)
        }
    }

    mutating func prune() -> Int {
        let drop = (0..<cloud.count).filter { cloud.opacity($0) < parameters.pruneOpacity }
        guard !drop.isEmpty else { return 0 }
        cloud.remove(drop)
        moment1.remove(drop)
        moment2.remove(drop)
        resetFreezing()
        return drop.count
    }

    // MARK: T4 freezing and new splats at error pixels

    /// New views or splats change the gradients: everything trains again.
    mutating func resetFreezing() {
        quiet = []
        frozen = []
    }

    mutating func updateFreezing(seen: [Bool]) {
        if quiet.count != cloud.count {
            quiet = .init(repeating: 0, count: cloud.count)
            frozen = .init(repeating: false, count: cloud.count)
        }
        let p = parameters
        for i in 0..<cloud.count where seen[i] && !frozen[i] {
            // Largest step ratio over position and color: noise around a
            // minimum gives small |m| against sqrt(v).
            var ratio: Float = 0
            for k in 0..<3 {
                ratio = max(ratio, abs(moment1.positions[i * 3 + k]) / (moment2.positions[i * 3 + k].squareRoot() + 1e-12))
                ratio = max(ratio, abs(moment1.shDC[i * 3 + k]) / (moment2.shDC[i * 3 + k].squareRoot() + 1e-12))
            }
            if ratio < p.freezeRatio {
                quiet[i] &+= 1
                if Int(quiet[i]) >= p.freezeAfter { frozen[i] = true }
            } else {
                quiet[i] = 0
            }
        }
    }

    /// Adds flat splats where one view's error is high; returns how many.
    @discardableResult
    public mutating func densify(view v: Int) -> Int {
        let p = parameters
        let view = views[v]
        guard view.depth != nil, cloud.count < p.maxSplats else { return 0 }
        let camera = corrections[v].camera(view.camera)
        let projected = DifferentiableRasterizer.project(cloud, camera: camera)
        let k = camera.intrinsics
        let f = DifferentiableRasterizer.forward(projected, camera: camera, patch: .full(k), background: p.background)
        let b = max(1, p.densifyBlock)
        var candidates: [(error: Float, x: Int, y: Int, color: SIMD3<Float>)] = []
        var y0 = 0
        while y0 + b <= k.height {
            var x0 = 0
            while x0 + b <= k.width {
                var error: Float = 0
                var color = SIMD3<Float>.zero
                for y in y0..<(y0 + b) {
                    for x in x0..<(x0 + b) {
                        let o = (y * k.width + x) * 3
                        let target = SIMD3(view.image.rgb[o], view.image.rgb[o + 1], view.image.rgb[o + 2])
                        let rendered = SIMD3(f.image[o], f.image[o + 1], f.image[o + 2])
                        let diff = target - rendered
                        error += (Swift.abs(diff.x) + Swift.abs(diff.y) + Swift.abs(diff.z)) / 3
                        color += target
                    }
                }
                let n = Float(b * b)
                if error / n > p.densifyError { candidates.append((error / n, x0, y0, color / n)) }
                x0 += b
            }
            y0 += b
        }
        candidates.sort { $0.error > $1.error }
        let room = min(p.densifyMax, p.maxSplats - cloud.count)
        var batch = SplatBatch()
        let pose = camera.pose
        let rotation = Quaternion.fromColumns(pose.rotate(SIMD3(1, 0, 0)), pose.rotate(SIMD3(0, 1, 0)), pose.rotate(SIMD3(0, 0, 1)))
        for c in candidates.prefix(max(0, room)) {
            let u = Float(c.x) + Float(b) / 2, w = Float(c.y) + Float(b) / 2
            guard let depth = view.depth(x: u, y: w) else { continue }
            let position = pose.transform(k.unproject(u: u, v: w, depth: depth))
            let sigma = Float(b) * 0.5 * depth / k.fx
            let color = SIMD3<Float>(min(max(c.color.x, 0), 1), min(max(c.color.y, 0), 1), min(max(c.color.z, 0), 1))
            batch.splats.append(.init(position: position, logScale: SIMD3(log(sigma), log(sigma), log(sigma * 0.1)),
                                      rotation: rotation, logitOpacity: 0, dc: (color - 0.5) / GaussianCloud.shC0))
        }
        let added = cloud.append(batch, limit: max(0, room))
        guard added > 0 else { return 0 }
        moment1.append(zeros: added)
        moment2.append(zeros: added)
        resetFreezing()
        return added
    }
}

extension CloudGradients {
    mutating func append(zeros n: Int) {
        positions += .init(repeating: 0, count: n * 3)
        logScales += .init(repeating: 0, count: n * 3)
        rotations += .init(repeating: 0, count: n * 4)
        logitOpacities += .init(repeating: 0, count: n)
        shDC += .init(repeating: 0, count: n * 3)
    }

    mutating func remove(_ indices: [Int]) {
        var drop = [Bool](repeating: false, count: count)
        for i in indices { drop[i] = true }
        func compact(_ a: inout [Float], _ stride: Int) {
            var write = 0
            for i in 0..<drop.count where !drop[i] {
                for k in 0..<stride { a[write * stride + k] = a[i * stride + k] }
                write += 1
            }
            a.removeLast((drop.count - write) * stride)
        }
        compact(&positions, 3)
        compact(&logScales, 3)
        compact(&rotations, 4)
        compact(&shDC, 3)
        compact(&logitOpacities, 1)
    }
}

/// One slot per parallel job; each index is written by exactly one job.
final class Slots<T>: @unchecked Sendable {
    private let base: UnsafeMutablePointer<T?>
    let count: Int
    init(count: Int) {
        self.count = count
        base = .allocate(capacity: count)
        base.initialize(repeating: nil, count: count)
    }
    deinit {
        base.deinitialize(count: count)
        base.deallocate()
    }
    subscript(i: Int) -> T? {
        get { base[i] }
        set { base[i] = newValue }
    }
    var values: [T?] { (0..<count).map { base[$0] } }
}

/// Deterministic generator for batch sampling.
struct SplitMix64: Sendable {
    var state: UInt64
    init(seed: UInt64) { state = seed }
    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
}
