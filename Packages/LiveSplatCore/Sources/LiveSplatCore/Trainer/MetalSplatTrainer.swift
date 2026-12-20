// Metal trainer (M4), UNTESTED on hardware so far: runs the kernels of
// Shaders/SplatTraining.metal with the batches, learning rates and Adam of
// SplatTrainer, which is the test oracle (MetalTrainerTests, macOS).
//
// One command buffer per (view, patch) render up to the tile counts, which
// are read back to size the sort; then binning, forward, loss and backward.
// Adam runs once per step. Exposure correction (T7) works like the CPU
// trainer; pose correction does not run on the GPU yet. Not yet on the GPU: the flatness term and the
// per-render buffer reuse (buffers are allocated per render in this first
// version). Storage is shared (unified memory), parameters
// in fp32, camera images in fp16.

#if canImport(Metal)
import Foundation
import Metal

public enum MetalTrainerError: Error {
    case noDevice, shaderMissing, functionMissing(String), allocationFailed, commandFailed, tooManyTiles
}

public final class MetalSplatTrainer {
    public let device: any MTLDevice
    public var parameters: SplatTrainer.Parameters
    public private(set) var step = 0
    public let extent: Float

    private let queue: any MTLCommandQueue
    private let pipelines: [String: any MTLComputePipelineState]
    private let cameras: [RenderCamera]
    private let cameraSizes: [CameraIntrinsics]
    private let targets: any MTLBuffer
    private var targetOffsets: [Int] = []
    private var sampler: SplatTrainer.BatchSampler
    /// T7 on the GPU: exposure per view (gain and bias). Pose corrections
    /// stay CPU only; `optimizePoses` is ignored here.
    public private(set) var corrections: [ViewCorrection]
    private var exposureMoments: [[Float]]
    private var exposureSteps: [Int]
    private var exposureGradients: [Int: ViewGradient] = [:]

    private var count = 0
    private var shDegree = 0
    // Parameters, gradients, Adam moments: positions, logScales, rotations, logits, shDC.
    private var values: [any MTLBuffer] = []
    private var grads: [any MTLBuffer] = []
    private var moment1: [any MTLBuffer] = []
    private var moment2: [any MTLBuffer] = []
    private var shRest: (any MTLBuffer)!
    private var records: (any MTLBuffer)!
    private var counts: (any MTLBuffer)!
    private var screen: (any MTLBuffer)!
    private let weights: any MTLBuffer
    private static let strides = [3, 3, 4, 1, 3]

    /// Intermediate buffers of the last render, kept when `captureStages` is
    /// set (tests compare each stage with the CPU reference).
    struct Stages {
        var records: [Float] = []
        var counts: [UInt32] = []
        var offsets: [UInt32] = []
        var splats: [UInt32] = []
        var tileKeys: [UInt32] = []
        var ranges: [UInt32] = []
        var finalT: [Float] = []
    }
    var captureStages = false
    private(set) var stages = Stages()

    struct Uniforms {
        var view: (SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>)
        var intrinsics: SIMD4<Float>
        var cameraNear: SIMD4<Float>
        var sizes: SIMD4<UInt32>
        var patch: SIMD4<UInt32>
        var tiles: SIMD4<UInt32>
        var background: SIMD4<Float>
        var loss: SIMD4<Float>
        var gain: SIMD4<Float>
        var bias: SIMD4<Float>
    }

    struct SortParams {
        var count: UInt32
        var shift: UInt32
        var blockCount: UInt32
        var pad: UInt32 = 0
    }

    struct AdamParams {
        var learningRate: Float
        var beta1: Float
        var beta2: Float
        var epsilon: Float
        var biasCorrection1: Float
        var biasCorrection2: Float
        var count: UInt32
        var pad: UInt32 = 0
    }

    public convenience init(cloud: GaussianCloud, views: [TrainingView], parameters: SplatTrainer.Parameters = .init(),
                            device: (any MTLDevice)? = MTLCreateSystemDefaultDevice()) throws {
        try self.init(cloud: cloud, cameras: views.map(\.camera), parameters: parameters, device: device) { views[$0].image }
    }

    /// Loads the camera images one at a time (`image(i)` at the size of
    /// `cameras[i]`) straight into the fp16 target buffer, so only one fp32
    /// image is in memory at once (E60): 6 bytes per pixel in total.
    public init(cloud: GaussianCloud, cameras: [RenderCamera], parameters: SplatTrainer.Parameters = .init(),
                device: (any MTLDevice)? = MTLCreateSystemDefaultDevice(),
                image: (Int) throws -> ColorImage) throws {
        guard let device, let queue = device.makeCommandQueue() else { throw MetalTrainerError.noDevice }
        precondition(!cameras.isEmpty)
        self.device = device
        self.queue = queue
        self.parameters = parameters
        // Not yet on the GPU: error-driven patches (T4), coarse phase (T8).
        self.parameters.errorSampling = 0
        self.parameters.coarseSteps = 0
        self.cameras = cameras
        let sizes = cameras.map(\.intrinsics)
        cameraSizes = sizes
        corrections = .init(repeating: ViewCorrection(), count: cameras.count)
        exposureMoments = .init(repeating: .init(repeating: 0, count: 12), count: cameras.count)
        exposureSteps = .init(repeating: 0, count: cameras.count)
        extent = SplatTrainer.sceneExtent(cameras: cameras)
        sampler = SplatTrainer.BatchSampler(seed: parameters.seed)

        // Training kernels plus the radix sort of the renderer, same math mode as the CPU.
        let options = MTLCompileOptions()
        options.mathMode = .safe
        var pipelines: [String: any MTLComputePipelineState] = [:]
        for (file, names) in [
            ("SplatTraining", ["train_project", "train_emit", "train_gather", "train_ranges", "train_forward",
                               "loss_prepare", "blur_h", "blur_v", "ssim_terms", "ssim_combine",
                               "train_backward_pixels", "train_backward_project", "train_adam", "train_normalize_rotations"]),
            ("GaussianSplat", ["radix_histogram", "radix_scan", "radix_scatter"]),
        ] {
            guard let url = Bundle.module.url(forResource: file, withExtension: "metal") else { throw MetalTrainerError.shaderMissing }
            let library = try device.makeLibrary(source: String(contentsOf: url, encoding: .utf8), options: options)
            for name in names {
                guard let f = library.makeFunction(name: name) else { throw MetalTrainerError.functionMissing(name) }
                pipelines[name] = try device.makeComputePipelineState(function: f)
            }
        }
        self.pipelines = pipelines

        // Camera images as fp16, one after another, written in place.
        // Offsets live in a local until every stored property is set: a closure may not capture self earlier.
        var offsets: [Int] = []
        var total = 0
        for k in sizes {
            offsets.append(total)
            total += k.width * k.height * 3
        }
        guard let targets = device.makeBuffer(length: max(16, total * 2), options: .storageModeShared),
              let weights = PhotometricLoss.kernel.withUnsafeBytes({ device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared) })
        else { throw MetalTrainerError.allocationFailed }
        let half = targets.contents().bindMemory(to: Float16.self, capacity: total)
        for (i, k) in sizes.enumerated() {
            let img = try autoreleasepool { try image(i) }
            precondition(img.width == k.width && img.height == k.height, "image size differs from its camera")
            img.rgb.withUnsafeBufferPointer { src in
                let dst = half + offsets[i]
                for j in 0..<src.count { dst[j] = Float16(src[j]) }
            }
        }
        self.targets = targets
        self.weights = weights
        self.targetOffsets = offsets
        var start = cloud
        SplatTrainer.normalizeRotations(&start)
        try load(start, moment1: nil, moment2: nil)
    }

    // MARK: Buffers

    private func buffer(_ a: [Float]) throws -> any MTLBuffer {
        let b = a.isEmpty
            ? device.makeBuffer(length: 16, options: .storageModeShared)
            : a.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared) }
        guard let b else { throw MetalTrainerError.allocationFailed }
        return b
    }

    private func zeros(_ length: Int) throws -> any MTLBuffer {
        guard let b = device.makeBuffer(length: max(16, length), options: .storageModeShared) else { throw MetalTrainerError.allocationFailed }
        memset(b.contents(), 0, b.length)
        return b
    }

    private func read(_ b: any MTLBuffer, count: Int) -> [Float] {
        Array(UnsafeBufferPointer(start: b.contents().assumingMemoryBound(to: Float.self), count: count))
    }

    private func load(_ cloud: GaussianCloud, moment1 m1: CloudGradients?, moment2 m2: CloudGradients?) throws {
        count = cloud.count
        shDegree = cloud.shDegree
        func groups(_ c: CloudGradients) -> [[Float]] { [c.positions, c.logScales, c.rotations, c.logitOpacities, c.shDC] }
        values = try [cloud.positions, cloud.logScales, cloud.rotations, cloud.logitOpacities, cloud.shDC].map(buffer)
        grads = try Self.strides.map { try zeros($0 * count * 4) }
        moment1 = try m1.map { try groups($0).map(buffer) } ?? Self.strides.map { try zeros($0 * count * 4) }
        moment2 = try m2.map { try groups($0).map(buffer) } ?? Self.strides.map { try zeros($0 * count * 4) }
        shRest = try buffer(cloud.shRest)
        records = try zeros(count * 16 * 4)
        counts = try zeros(count * 4)
        screen = try zeros(count * 9 * 4)
    }

    private func gradients(from buffers: [any MTLBuffer]) -> CloudGradients {
        var g = CloudGradients(count: count)
        g.positions = read(buffers[0], count: count * 3)
        g.logScales = read(buffers[1], count: count * 3)
        g.rotations = read(buffers[2], count: count * 4)
        g.logitOpacities = read(buffers[3], count: count)
        g.shDC = read(buffers[4], count: count * 3)
        return g
    }

    /// Current parameters (copied from the shared buffers).
    public var cloud: GaussianCloud {
        var c = GaussianCloud(count: count, shDegree: shDegree)
        c.positions = read(values[0], count: count * 3)
        c.logScales = read(values[1], count: count * 3)
        c.rotations = read(values[2], count: count * 4)
        c.logitOpacities = read(values[3], count: count)
        c.shDC = read(values[4], count: count * 3)
        c.shRest = read(shRest, count: c.shRest.count)
        return c
    }

    // MARK: Dispatch helpers

    /// Command buffers are autoreleased and keep every buffer they used
    /// alive; without a pool per command (a command-line loop, one long
    /// background task) each step's buffers stayed until the process ended
    /// and filled the memory of the Mac. Hence the pool here and per step.
    private func run(_ body: (any MTLComputeCommandEncoder) throws -> Void) throws {
        try autoreleasepool { try runInPool(body) }
    }

    private func runInPool(_ body: (any MTLComputeCommandEncoder) throws -> Void) throws {
        guard let cb = queue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder() else { throw MetalTrainerError.commandFailed }
        try body(enc)
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        if cb.status != .completed { throw MetalTrainerError.commandFailed }
    }

    private func dispatch1D(_ enc: any MTLComputeCommandEncoder, _ name: String, _ n: Int) {
        let p = pipelines[name]!
        enc.setComputePipelineState(p)
        let w = p.threadExecutionWidth
        enc.dispatchThreadgroups(MTLSize(width: (max(n, 1) + w - 1) / w, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: w, height: 1, depth: 1))
    }

    private func dispatch2D(_ enc: any MTLComputeCommandEncoder, _ name: String, _ w: Int, _ h: Int, _ d: Int = 1) {
        let p = pipelines[name]!
        enc.setComputePipelineState(p)
        enc.dispatchThreadgroups(MTLSize(width: (w + 15) / 16, height: (h + 15) / 16, depth: d),
                                 threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
    }

    private func uniforms(view v: Int, patch: DifferentiableRasterizer.Patch, scale: Float) -> Uniforms {
        let camera = cameras[v]
        let m = camera.view
        let k = camera.intrinsics
        let s = Projection.tileSize
        return Uniforms(
            view: (m.c0, m.c1, m.c2, m.c3),
            intrinsics: SIMD4(k.fx, k.fy, k.cx, k.cy),
            cameraNear: SIMD4(camera.position, camera.near),
            sizes: SIMD4(UInt32(k.width), UInt32(k.height), UInt32(count), UInt32(shDegree)),
            patch: SIMD4(UInt32(patch.x0), UInt32(patch.y0), UInt32(patch.x1), UInt32(patch.y1)),
            tiles: SIMD4(UInt32((k.width + s - 1) / s), UInt32((k.height + s - 1) / s), UInt32(targetOffsets[v]), 0),
            background: SIMD4(parameters.background, scale),
            loss: SIMD4(parameters.ssimWeight, 0, 0, 0),
            gain: SIMD4(exp(corrections[v].logGain.x), exp(corrections[v].logGain.y), exp(corrections[v].logGain.z), 1),
            bias: SIMD4(corrections[v].bias, 0))
    }

    /// Stable LSD radix sort of `count` keys with values, `passes` x 8 bits;
    /// an even number of passes ends in buffer 0.
    private func sort(_ enc: any MTLComputeCommandEncoder, keys: [any MTLBuffer], values: [any MTLBuffer], counters: any MTLBuffer,
                      count n: Int, passes: Int) {
        let blocks = (n + RadixSort.blockSize - 1) / RadixSort.blockSize
        let groups = MTLSize(width: blocks, height: 1, depth: 1)
        let threads = MTLSize(width: RadixSort.blockSize, height: 1, depth: 1)
        var total = UInt32(RadixSort.buckets * blocks)
        let scan = pipelines["radix_scan"]!
        var source = 0
        for pass in 0..<passes {
            var params = SortParams(count: UInt32(n), shift: UInt32(pass * RadixSort.radixBits), blockCount: UInt32(blocks))
            enc.setComputePipelineState(pipelines["radix_histogram"]!)
            enc.setBuffer(keys[source], offset: 0, index: 0)
            enc.setBuffer(counters, offset: 0, index: 1)
            enc.setBytes(&params, length: MemoryLayout<SortParams>.stride, index: 2)
            enc.dispatchThreadgroups(groups, threadsPerThreadgroup: threads)
            enc.setComputePipelineState(scan)
            enc.setBuffer(counters, offset: 0, index: 0)
            enc.setBytes(&total, length: 4, index: 1)
            enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: min(1024, scan.maxTotalThreadsPerThreadgroup), height: 1, depth: 1))
            enc.setComputePipelineState(pipelines["radix_scatter"]!)
            enc.setBuffer(keys[source], offset: 0, index: 0)
            enc.setBuffer(values[source], offset: 0, index: 1)
            enc.setBuffer(keys[1 - source], offset: 0, index: 2)
            enc.setBuffer(values[1 - source], offset: 0, index: 3)
            enc.setBuffer(counters, offset: 0, index: 4)
            enc.setBytes(&params, length: MemoryLayout<SortParams>.stride, index: 5)
            enc.dispatchThreadgroups(groups, threadsPerThreadgroup: threads)
            source = 1 - source
        }
    }

    // MARK: Render, loss, backward

    /// Forward pass of one patch; with `backward`, also loss and gradients
    /// (added to the step's gradient buffers). Returns the rendered patch.
    @discardableResult
    func render(view v: Int, patch: DifferentiableRasterizer.Patch, scale: Float, backward: Bool) throws -> [Float] {
        var u = uniforms(view: v, patch: patch, scale: scale)
        guard u.tiles.x * u.tiles.y <= 65536 else { throw MetalTrainerError.tooManyTiles }
        let n = count
        let offsets = try zeros(n * 4)

        // 1. Project and count tiles; exclusive scan of the counts.
        try run { enc in
            enc.setBuffer(values[0], offset: 0, index: 0)
            enc.setBuffer(values[1], offset: 0, index: 1)
            enc.setBuffer(values[2], offset: 0, index: 2)
            enc.setBuffer(values[3], offset: 0, index: 3)
            enc.setBuffer(values[4], offset: 0, index: 4)
            enc.setBuffer(shRest, offset: 0, index: 5)
            enc.setBytes(&u, length: MemoryLayout<Uniforms>.stride, index: 6)
            enc.setBuffer(records, offset: 0, index: 7)
            enc.setBuffer(counts, offset: 0, index: 8)
            dispatch1D(enc, "train_project", n)
        }
        // The scan kernel of the sort works in place; copy the counts first.
        memcpy(offsets.contents(), counts.contents(), n * 4)
        var total32 = UInt32(n)
        try run { enc in
            let scan = pipelines["radix_scan"]!
            enc.setComputePipelineState(scan)
            enc.setBuffer(offsets, offset: 0, index: 0)
            enc.setBytes(&total32, length: 4, index: 1)
            enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: min(1024, scan.maxTotalThreadsPerThreadgroup), height: 1, depth: 1))
        }
        let countPtr = counts.contents().assumingMemoryBound(to: UInt32.self)
        let offsetPtr = offsets.contents().assumingMemoryBound(to: UInt32.self)
        let pairs = n == 0 ? 0 : Int(offsetPtr[n - 1] + countPtr[n - 1])

        let pw = patch.width, ph = patch.height, pixels = pw * ph
        let image = try zeros(pixels * 3 * 4)
        let finalT = try zeros(pixels * 4)
        let ends = try zeros(pixels * 4)
        let tileCount = Int(u.tiles.x * u.tiles.y)
        let ranges = try zeros(tileCount * 8)
        let depthKeys = try [zeros(pairs * 4), zeros(pairs * 4)]
        let order = try [zeros(pairs * 4), zeros(pairs * 4)]
        let pairTile = try zeros(pairs * 4), pairSplat = try zeros(pairs * 4)
        let tileKeys = try [zeros(pairs * 4), zeros(pairs * 4)]
        let splats = try [zeros(pairs * 4), zeros(pairs * 4)]
        let blocks = (pairs + RadixSort.blockSize - 1) / RadixSort.blockSize
        let counters = try zeros(RadixSort.buckets * max(1, blocks) * 4)
        var pairs32 = UInt32(pairs)

        try run { enc in
            if pairs > 0 {
                // 2. Pairs, sorted by depth, then (stable) by tile.
                enc.setBuffer(records, offset: 0, index: 0)
                enc.setBuffer(offsets, offset: 0, index: 1)
                enc.setBuffer(depthKeys[0], offset: 0, index: 2)
                enc.setBuffer(order[0], offset: 0, index: 3)
                enc.setBuffer(pairTile, offset: 0, index: 4)
                enc.setBuffer(pairSplat, offset: 0, index: 5)
                enc.setBytes(&u, length: MemoryLayout<Uniforms>.stride, index: 6)
                dispatch1D(enc, "train_emit", n)
                sort(enc, keys: depthKeys, values: order, counters: counters, count: pairs, passes: 4)
                enc.setBuffer(order[0], offset: 0, index: 0)
                enc.setBuffer(pairTile, offset: 0, index: 1)
                enc.setBuffer(pairSplat, offset: 0, index: 2)
                enc.setBuffer(tileKeys[0], offset: 0, index: 3)
                enc.setBuffer(splats[0], offset: 0, index: 4)
                enc.setBytes(&pairs32, length: 4, index: 5)
                dispatch1D(enc, "train_gather", pairs)
                sort(enc, keys: tileKeys, values: splats, counters: counters, count: pairs, passes: 2)
                enc.setBuffer(tileKeys[0], offset: 0, index: 0)
                enc.setBuffer(ranges, offset: 0, index: 1)
                enc.setBytes(&pairs32, length: 4, index: 2)
                dispatch1D(enc, "train_ranges", pairs)
            }
            // 3. Forward.
            enc.setBuffer(records, offset: 0, index: 0)
            enc.setBuffer(splats[0], offset: 0, index: 1)
            enc.setBuffer(ranges, offset: 0, index: 2)
            enc.setBytes(&u, length: MemoryLayout<Uniforms>.stride, index: 3)
            enc.setBuffer(image, offset: 0, index: 4)
            enc.setBuffer(finalT, offset: 0, index: 5)
            enc.setBuffer(ends, offset: 0, index: 6)
            dispatch2D(enc, "train_forward", pw, ph)
        }
        let rendered = read(image, count: pixels * 3)
        if captureStages {
            func words(_ b: any MTLBuffer, _ c: Int) -> [UInt32] {
                Array(UnsafeBufferPointer(start: b.contents().assumingMemoryBound(to: UInt32.self), count: c))
            }
            stages = Stages(records: read(records, count: n * 16), counts: words(counts, n), offsets: words(offsets, n),
                            splats: words(splats[0], pairs), tileKeys: words(tileKeys[0], pairs),
                            ranges: words(ranges, tileCount * 2), finalT: read(finalT, count: pixels))
        }
        guard backward else { return rendered }

        let planes = try zeros(15 * pixels * 4), tmp = try zeros(15 * pixels * 4), moments = try zeros(15 * pixels * 4)
        let terms = try zeros(9 * pixels * 4), blurred = try zeros(9 * pixels * 4)
        let dImage = try zeros(pixels * 3 * 4)
        var size = SIMD2<UInt32>(UInt32(pw), UInt32(ph))
        try run { enc in
            // 4. Loss gradient.
            enc.setBuffer(image, offset: 0, index: 0)
            enc.setBuffer(targets, offset: 0, index: 1)
            enc.setBytes(&u, length: MemoryLayout<Uniforms>.stride, index: 2)
            enc.setBuffer(planes, offset: 0, index: 3)
            enc.setBuffer(dImage, offset: 0, index: 4)
            dispatch2D(enc, "loss_prepare", pw, ph)
            if parameters.ssimWeight > 0 {
                func blur(_ input: any MTLBuffer, _ output: any MTLBuffer, planes count: Int) {
                    for (name, src, dst) in [("blur_h", input, tmp), ("blur_v", tmp, output)] {
                        enc.setBuffer(src, offset: 0, index: 0)
                        enc.setBuffer(dst, offset: 0, index: 1)
                        enc.setBuffer(weights, offset: 0, index: 2)
                        enc.setBytes(&size, length: 8, index: 3)
                        dispatch2D(enc, name, pw, ph, count)
                    }
                }
                blur(planes, moments, planes: 15)
                enc.setBuffer(moments, offset: 0, index: 0)
                enc.setBytes(&u, length: MemoryLayout<Uniforms>.stride, index: 1)
                enc.setBuffer(terms, offset: 0, index: 2)
                dispatch2D(enc, "ssim_terms", pw, ph)
                blur(terms, blurred, planes: 9)
                enc.setBuffer(blurred, offset: 0, index: 0)
                enc.setBuffer(planes, offset: 0, index: 1)
                enc.setBytes(&u, length: MemoryLayout<Uniforms>.stride, index: 2)
                enc.setBuffer(dImage, offset: 0, index: 3)
                dispatch2D(enc, "ssim_combine", pw, ph)
            }
        }
        if parameters.optimizeExposure {
            // dImage holds dL/d(corrected image): sum the exposure gradient
            // on the CPU (a patch is small) and chain to the raw image.
            let g = dImage.contents().assumingMemoryBound(to: Float.self)
            let x = image.contents().assumingMemoryBound(to: Float.self)
            let gain = SIMD3(u.gain.x, u.gain.y, u.gain.z)
            var vg = exposureGradients[v] ?? ViewGradient()
            for k in 0..<(pixels * 3) {
                let c = k % 3
                vg.logGain[c] += g[k] * gain[c] * x[k]
                vg.bias[c] += g[k]
                g[k] *= gain[c]
            }
            exposureGradients[v] = vg
        }
        try run { enc in
            // 5. Backward per pixel, then per splat.
            enc.setBuffer(records, offset: 0, index: 0)
            enc.setBuffer(splats[0], offset: 0, index: 1)
            enc.setBuffer(ranges, offset: 0, index: 2)
            enc.setBytes(&u, length: MemoryLayout<Uniforms>.stride, index: 3)
            enc.setBuffer(finalT, offset: 0, index: 4)
            enc.setBuffer(ends, offset: 0, index: 5)
            enc.setBuffer(dImage, offset: 0, index: 6)
            enc.setBuffer(screen, offset: 0, index: 7)
            dispatch2D(enc, "train_backward_pixels", pw, ph)
            enc.setBuffer(values[0], offset: 0, index: 0)
            enc.setBuffer(values[1], offset: 0, index: 1)
            enc.setBuffer(values[2], offset: 0, index: 2)
            enc.setBuffer(records, offset: 0, index: 3)
            enc.setBuffer(screen, offset: 0, index: 4)
            enc.setBytes(&u, length: MemoryLayout<Uniforms>.stride, index: 5)
            for (k, g) in grads.enumerated() { enc.setBuffer(g, offset: 0, index: 6 + k) }
            dispatch1D(enc, "train_backward_project", n)
        }
        return rendered
    }

    /// Forward render of one patch (for tests and previews).
    public func render(view: Int, patch: DifferentiableRasterizer.Patch) throws -> [Float] {
        try render(view: view, patch: patch, scale: 1, backward: false)
    }

    /// Gradients of one batch without an update (for tests); clears them afterwards.
    public func gradients(batch: SplatTrainer.Batch) throws -> CloudGradients {
        try accumulate(batch)
        let g = gradients(from: grads)
        for b in grads { memset(b.contents(), 0, b.length) }
        return g
    }

    private func accumulate(_ batch: SplatTrainer.Batch) throws {
        let total = batch.reduce(0) { $0 + $1.patches.count }
        let scale = 1 / Float(max(1, total))
        for entry in batch {
            for patch in entry.patches { try render(view: entry.view, patch: patch, scale: scale, backward: true) }
        }
    }

    // MARK: Step

    public func trainStep() throws {
        let batch = sampler.next(cameras: cameraSizes, parameters: parameters)
        exposureGradients = [:]
        try accumulate(batch)
        if parameters.optimizeExposure && step >= parameters.correctionWarmup {
            for (v, g) in exposureGradients where v != 0 { updateExposure(v, g) }
        }
        step += 1
        let p = parameters
        let bc1 = 1 - pow(p.beta1, Float(step)), bc2 = 1 - pow(p.beta2, Float(step))
        let rates = [SplatTrainer.positionLearningRate(step: step, extent: extent, parameters: p),
                     p.logScale, p.rotation, p.logitOpacity, p.shDC]
        try run { enc in
            for k in 0..<5 {
                let n = Self.strides[k] * count
                var a = AdamParams(learningRate: rates[k], beta1: p.beta1, beta2: p.beta2, epsilon: p.epsilon,
                                   biasCorrection1: bc1, biasCorrection2: bc2, count: UInt32(n))
                enc.setBuffer(values[k], offset: 0, index: 0)
                enc.setBuffer(grads[k], offset: 0, index: 1)
                enc.setBuffer(moment1[k], offset: 0, index: 2)
                enc.setBuffer(moment2[k], offset: 0, index: 3)
                enc.setBytes(&a, length: MemoryLayout<AdamParams>.stride, index: 4)
                dispatch1D(enc, "train_adam", n)
            }
            var n32 = UInt32(count)
            enc.setBuffer(values[2], offset: 0, index: 0)
            enc.setBytes(&n32, length: 4, index: 1)
            dispatch1D(enc, "train_normalize_rotations", count)
        }
        if p.pruneEvery > 0 && step % p.pruneEvery == 0 { try prune() }
    }

    /// Exposure gradients of one batch with the given corrections (tests).
    func exposureGradients(batch: SplatTrainer.Batch, corrections c: [ViewCorrection]) throws -> [Int: ViewGradient] {
        corrections = c
        exposureGradients = [:]
        try accumulate(batch)
        for b in grads { memset(b.contents(), 0, b.length) }
        return exposureGradients
    }

    /// Adam on one view's exposure, as SplatTrainer.updateCorrection.
    private func updateExposure(_ v: Int, _ g: ViewGradient) {
        let p = parameters
        exposureSteps[v] += 1
        let t = Float(exposureSteps[v])
        let bc1 = 1 - pow(p.beta1, t), bc2 = 1 - pow(p.beta2, t)
        let grads: [Float] = [g.logGain.x, g.logGain.y, g.logGain.z, g.bias.x, g.bias.y, g.bias.z]
        var delta = [Float](repeating: 0, count: 6)
        for k in 0..<6 {
            let m = p.beta1 * exposureMoments[v][k] + (1 - p.beta1) * grads[k]
            let s = p.beta2 * exposureMoments[v][6 + k] + (1 - p.beta2) * grads[k] * grads[k]
            exposureMoments[v][k] = m
            exposureMoments[v][6 + k] = s
            delta[k] = -p.exposure / bc1 * m / (s.squareRoot() / bc2.squareRoot() + 1e-12)
        }
        corrections[v].logGain += SIMD3(delta[0], delta[1], delta[2])
        corrections[v].bias += SIMD3(delta[3], delta[4], delta[5])
    }

    public func train(steps: Int) throws {
        for _ in 0..<steps { try autoreleasepool { try trainStep() } }
    }

    /// Removes splats below the opacity threshold (on the CPU, then re-uploads).
    @discardableResult
    public func prune() throws -> Int {
        var c = cloud
        let drop = (0..<c.count).filter { c.opacity($0) < parameters.pruneOpacity }
        guard !drop.isEmpty else { return 0 }
        var m1 = gradients(from: moment1), m2 = gradients(from: moment2)
        c.remove(drop)
        m1.remove(drop)
        m2.remove(drop)
        try load(c, moment1: m1, moment2: m2)
        return drop.count
    }
}
#endif
