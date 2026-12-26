// GPU trainer (E64): one full keyframe per step, only the visible splats
// projected, sorted and updated. Runs Shaders/SceneTraining.metal.
//
// Replaces the patch trainer of M4, which projected every splat 16 times per
// step, waited 64 times for the GPU and had neither densification nor view
// dependent color. Order of work per step in SceneTraining.metal.
//
// Around the gradient steps:
//   - coarse to fine: half resolution first
//   - LiDAR depth keeps splats on the measured surfaces, fading out
//   - exposure gain per keyframe, solved directly from the images
//   - small camera corrections per keyframe
//   - densification and pruning (SplatDensifier)
//   - SH bands switched on one after another
//
// Memory: 4 bytes per photo pixel (plus a quarter for the half resolution),
// 3 x stride floats per splat. Rendering and training math in fp32.

#if canImport(Metal)
import Foundation
import Metal

public enum SceneTrainerError: Error, CustomStringConvertible {
    case noDevice, shaderMissing, functionMissing(String), allocationFailed, commandFailed(String), noViews
    public var description: String {
        switch self {
        case .noDevice: return "no Metal device"
        case .shaderMissing: return "shader source missing"
        case .functionMissing(let name): return "shader function \(name) missing"
        case .allocationFailed: return "not enough GPU memory"
        case .commandFailed(let why): return "GPU command failed: \(why)"
        case .noViews: return "no keyframes to train on"
        }
    }
}

public final class SceneTrainer {
    public struct Parameters: Sendable {
        /// Step sizes; positions scale with the scene extent and decay to
        /// `positionFinal` at the end of the run. Much larger than in 3DGS: a phone
        /// manages one to three thousand steps, not 30 000 (measured, Bench/README.md).
        public var positionInitial: Float = 0.004
        public var positionFinal: Float = 0.000_05
        public var logScale: Float = 0.03
        public var rotation: Float = 0.01
        public var logitOpacity: Float = 0.2
        public var shDC: Float = 0.04
        public var shRest: Float = 0.004
        public var beta1: Float = 0.9
        public var beta2: Float = 0.999

        public var ssimWeight: Float = 0.2
        /// LiDAR term: weight at the start and at the end of the run.
        public var depthWeight: Float = 0.5
        public var depthWeightFinal: Float = 0.15
        /// Free play around the measured surface: constant (m) and per meter.
        public var depthTolerance: Float = 0.015
        public var depthToleranceRelative: Float = 0.01
        public var opacityDecay: Float = 0.01
        public var scaleDecay: Float = 0.01

        public var shDegree = 2
        /// Shares of the run after which bands 1, 2, 3 join in.
        public var shStarts: [Double] = [0.2, 0.4, 0.6]
        /// Half resolution until this share of the run (0 = never).
        public var coarseUntil = 0.25
        /// Earliest position in the schedule it will be asked for; after
        /// `coarseUntil` the half-size photos are not needed.
        public var startsAt = 0.0

        /// Blur (pixels) at which a photo counts half in the loss / is visited half as often; 0 = off.
        public var blurLoss: Float = 3
        public var blurSampling: Float = 1.5
        /// No photo counts less than this: some areas are only in blurred ones.
        public var blurFloor: Float = 0.2

        public var densifyEvery = 150
        public var densifyFrom = 0.04
        public var densifyUntil = 0.6
        public var densifier = SplatDensifier()
        /// Shares of the run after which floating splats are removed.
        public var clearAt: [Double] = [0.3, 0.6]
        public var floating = FloatingSplats()

        public var optimizeExposure = true
        public var optimizePoses = true
        /// Share of the run after which the cameras move.
        public var posesFrom = 0.1
        public var poseRotation: Float = 0.000_1
        public var poseTranslation: Float = 0.000_2
        /// Width of the whole photos if the views are cutouts of them; nil = as the first view.
        public var photoWidth: Int?
        public var seed: UInt64 = 1
        public init() {}
    }

    /// A camera with its photo; images are loaded one at a time.
    public struct View: Sendable {
        public var camera: RenderCamera
        /// LiDAR depth in meters (0 = no trustworthy measurement).
        public var depth: DepthMap?
        /// Exposure to start with (photo = gain * rendered).
        public var gain: SIMD3<Float>
        /// Motion blur of the photo in its pixels, 0 if unknown.
        public var blur: Float
        public init(camera: RenderCamera, depth: DepthMap?, gain: SIMD3<Float> = .one, blur: Float = 0) {
            self.camera = camera
            self.depth = depth
            self.gain = gain
            self.blur = blur
        }
    }

    public struct Stats: Sendable {
        public var visible = 0
        public var pairs = 0
        /// Mean squared error of the step's image after exposure.
        public var mse: Float = 0
    }

    public let device: any MTLDevice
    public var parameters: Parameters
    public private(set) var step = 0
    /// How fast the two backward kernels are here; nil before the first step.
    public private(set) var backwardTiming: ScanReconstructor.BackwardTiming?
    private var compared = false
    public private(set) var count = 0
    public private(set) var lastStats = Stats()
    public let extent: Float
    /// Exposure per keyframe: photo = gain * rendered.
    public private(set) var gains: [SIMD3<Float>]
    /// Camera corrections: view' = correction * view.
    public private(set) var poseCorrections: [Pose]

    struct Uniforms {
        var view: (SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>)
        var intrinsics: SIMD4<Float>
        var cameraNear: SIMD4<Float>
        var sizes: SIMD4<UInt32>
        var tiles: SIMD4<UInt32>
        var source: SIMD4<UInt32>
        var counts: SIMD4<UInt32>
        var loss: SIMD4<Float>
        var gain: SIMD4<Float>
        var rates: SIMD4<Float>
        var rates2: SIMD4<Float>
        var adam: SIMD4<Float>
    }

    private struct SortParams {
        var count: UInt32
        var shift: UInt32
        var blockCount: UInt32
        var pad: UInt32 = 0
    }

    private let queue: any MTLCommandQueue
    private let pipelines: [String: any MTLComputePipelineState]
    private let cameras: [RenderCamera]
    private let photos: any MTLBuffer
    private var photoOffsets: [(full: Int, half: Int)] = []
    private let depths: any MTLBuffer
    private var depthOffsets: [(offset: Int, width: Int, height: Int)] = []
    private let weights: any MTLBuffer
    private let stride: Int
    private let shDegree: Int
    private var params: any MTLBuffer
    private var moment1: any MTLBuffer
    private var moment2: any MTLBuffer
    private var stats: any MTLBuffer
    private var screen: any MTLBuffer
    private var scratch: [String: any MTLBuffer] = [:]
    private var order: [Int] = []
    private var clearings = 0
    private let blurs: [Float]
    /// Visits a view is owed; it comes up when there is a whole one.
    private var credit: [Float]
    private var random: SplitMix64
    private var poseMoments: [(SIMD3<Float>, SIMD3<Float>, SIMD3<Float>, SIMD3<Float>, Int)]
    private var lastDensify = 0

    private static let kernels = [
        "scan_reduce", "scan_down", "scene_project", "scene_compact", "scene_pair_counts", "scene_emit", "scene_clear", "scene_ranges",
        "scene_forward", "scene_loss_prepare", "scene_row_sums", "scene_blur_h", "scene_blur_v", "scene_ssim_terms", "scene_loss_combine",
        "scene_backward", "scene_update", "scene_pose_reduce",
    ]

    public init(cloud: consuming GaussianCloud, views: [View], parameters: Parameters = .init(),
                device: (any MTLDevice)? = MTLCreateSystemDefaultDevice(),
                mask: (Int) throws -> PersonMask? = { _ in nil },
                image: (Int) throws -> ColorImage) throws {
        guard let device, let queue = device.makeCommandQueue() else { throw SceneTrainerError.noDevice }
        guard !views.isEmpty else { throw SceneTrainerError.noViews }
        self.device = device
        self.queue = queue
        self.parameters = parameters
        cameras = views.map(\.camera)
        extent = Self.sceneExtent(cameras: views.map(\.camera))
        gains = views.map(\.gain)
        blurs = views.map(\.blur)
        credit = .init(repeating: 1, count: views.count) // everyone is in the first round
        poseCorrections = .init(repeating: .identity, count: views.count)
        poseMoments = .init(repeating: (.zero, .zero, .zero, .zero, 0), count: views.count)
        random = SplitMix64(seed: parameters.seed)
        let shDegree = min(3, max(0, parameters.shDegree))
        let stride = SplatDensifier.baseStride + GaussianCloud.restCoefficients(forDegree: shDegree) * 3
        self.shDegree = shDegree
        self.stride = stride

        let options = MTLCompileOptions()
        options.mathMode = .safe
        var pipelines: [String: any MTLComputePipelineState] = [:]
        for (file, names) in [("SceneTraining", Self.kernels), ("GaussianSplat", ["radix_histogram", "radix_scatter"])] {
            guard let url = Bundle.module.url(forResource: file, withExtension: "metal") else { throw SceneTrainerError.shaderMissing }
            let library = try device.makeLibrary(source: String(contentsOf: url, encoding: .utf8), options: options)
            for name in names {
                guard let f = library.makeFunction(name: name) else { throw SceneTrainerError.functionMissing(name) }
                pipelines[name] = try device.makeComputePipelineState(function: f)
            }
            // Needs SIMD reductions; where they are missing the plain kernel does the work.
            if let f = library.makeFunction(name: Self.groupedKernel) { pipelines[Self.groupedKernel] = try? device.makeComputePipelineState(function: f) }
        }
        self.pipelines = pipelines

        func make(_ length: Int) throws -> any MTLBuffer {
            guard let b = device.makeBuffer(length: max(16, length), options: .storageModeShared) else { throw SceneTrainerError.allocationFailed }
            memset(b.contents(), 0, b.length)
            return b
        }

        // Splats first: their copy is given back before the photos need the room.
        let count = cloud.count
        self.count = count
        params = try make(count * stride * 4)
        moment1 = try make(count * stride * 4)
        moment2 = try make(count * stride * 4)
        stats = try make(count * 16)
        screen = try make(count * 40)
        cloud.normalizeRotations()
        Self.interleave(cloud, degree: shDegree, into: params.contents().bindMemory(to: Float.self, capacity: max(1, count * stride)), stride: stride)
        cloud = GaussianCloud(count: 0, shDegree: 0)

        // Photos: full resolution, then the 2 x 2 box average, packed RGBA8.
        let halves = parameters.startsAt < parameters.coarseUntil
        var offsets: [(full: Int, half: Int)] = [], total = 0
        for v in views {
            let k = v.camera.intrinsics
            offsets.append((total, total + k.width * k.height))
            total += k.width * k.height + (halves ? (k.width / 2) * (k.height / 2) : 0)
        }
        let photos = try make(total * 4)
        let packed = photos.contents().bindMemory(to: UInt32.self, capacity: total)
        for (i, v) in views.enumerated() {
            try drainingPool {
                let img = try image(i), k = v.camera.intrinsics
                precondition(img.width == k.width && img.height == k.height, "image size differs from its camera")
                Self.pack(img, full: packed + offsets[i].full, half: halves ? packed + offsets[i].half : nil)
                if let m = try mask(i) { Self.hide(m, width: img.width, height: img.height, full: packed + offsets[i].full, half: halves ? packed + offsets[i].half : nil) }
            }
        }
        self.photos = photos
        photoOffsets = offsets

        var depthTotal = 0, places: [(offset: Int, width: Int, height: Int)] = []
        for v in views {
            places.append((depthTotal, v.depth?.width ?? 0, v.depth?.height ?? 0))
            depthTotal += v.depth?.meters.count ?? 0
        }
        let depths = try make(depthTotal * 2)
        let half = depths.contents().bindMemory(to: Float16.self, capacity: max(1, depthTotal))
        for (i, v) in views.enumerated() {
            guard let d = v.depth else { continue }
            for (j, z) in d.meters.enumerated() { half[places[i].offset + j] = z.isFinite && z > 0 ? Float16(z) : 0 }
        }
        self.depths = depths
        depthOffsets = places
        let weights = try make(PhotometricLoss.kernel.count * 4)
        self.weights = weights
        PhotometricLoss.kernel.withUnsafeBytes { _ = memcpy(weights.contents(), $0.baseAddress!, $0.count) }

    }

    private static func pack(_ img: ColorImage, full: UnsafeMutablePointer<UInt32>, half: UnsafeMutablePointer<UInt32>?) {
        @inline(__always) func rgba(_ r: Float, _ g: Float, _ b: Float) -> UInt32 {
            @inline(__always) func byte(_ v: Float) -> UInt32 { UInt32(min(max(v, 0), 1) * 255 + 0.5) }
            return byte(r) | byte(g) << 8 | byte(b) << 16 | 0xFF00_0000
        }
        let w = img.width, h = img.height
        img.rgb.withUnsafeBufferPointer { p in
            for i in 0..<(w * h) { full[i] = rgba(p[i * 3], p[i * 3 + 1], p[i * 3 + 2]) }
            guard let half else { return }
            for y in 0..<(h / 2) {
                for x in 0..<(w / 2) {
                    let a = (2 * y * w + 2 * x) * 3, b = a + w * 3
                    @inline(__always) func mean(_ c: Int) -> Float { 0.25 * (p[a + c] + p[a + 3 + c] + p[b + c] + p[b + 3 + c]) }
                    half[y * (w / 2) + x] = rgba(mean(0), mean(1), mean(2))
                }
            }
        }
    }

    /// Alpha 0 takes a pixel out of the loss; a half-size pixel goes with any of its four.
    private static func hide(_ mask: PersonMask, width w: Int, height h: Int, full: UnsafeMutablePointer<UInt32>, half: UnsafeMutablePointer<UInt32>?) {
        for y in 0..<h {
            for x in 0..<w where mask.hides(x, y, width: w, height: h) {
                full[y * w + x] &= 0x00FF_FFFF
                if let half, x / 2 < w / 2, y / 2 < h / 2 { half[y / 2 * (w / 2) + x / 2] &= 0x00FF_FFFF }
            }
        }
    }

    static func interleave(_ c: GaussianCloud, degree: Int, into p: UnsafeMutablePointer<Float>, stride: Int) {
        let from = c.restCoefficients * 3, keep = min(from, stride - SplatDensifier.baseStride)
        for i in 0..<c.count {
            let s = p + i * stride
            for k in 0..<3 { s[k] = c.positions[i * 3 + k]; s[3 + k] = c.logScales[i * 3 + k]; s[11 + k] = c.shDC[i * 3 + k] }
            for k in 0..<4 { s[6 + k] = c.rotations[i * 4 + k] }
            s[10] = c.logitOpacities[i]
            for k in 0..<keep { s[14 + k] = c.shRest[i * from + k] }
        }
    }

    /// Current splats (copied).
    public var cloud: GaussianCloud {
        var c = GaussianCloud(count: count, shDegree: shDegree)
        let p = params.contents().assumingMemoryBound(to: Float.self), rest = c.restCoefficients * 3
        for i in 0..<count {
            let s = p + i * stride
            for k in 0..<3 { c.positions[i * 3 + k] = s[k]; c.logScales[i * 3 + k] = s[3 + k]; c.shDC[i * 3 + k] = s[11 + k] }
            for k in 0..<4 { c.rotations[i * 4 + k] = s[6 + k] }
            c.logitOpacities[i] = s[10]
            for k in 0..<rest { c.shRest[i * rest + k] = s[14 + k] }
        }
        return c
    }

    /// Current splats, packed for the viewer (E89).
    public func prepared(shDegree degree: Int? = nil) -> PreparedSplats {
        PreparedSplats(interleaved: params.contents().assumingMemoryBound(to: Float.self), stride: stride, count: count,
                       shDegree: min(shDegree, degree ?? shDegree))
    }

    /// Highest SH degree of the splats.
    public var degree: Int { shDegree }

    /// Width of the whole photos (cutouts are narrower).
    public var photoWidth: Int { parameters.photoWidth ?? cameras[0].intrinsics.width }

    /// Camera of a keyframe with its correction.
    public func camera(_ v: Int) -> RenderCamera {
        guard poseCorrections[v] != .identity else { return cameras[v] }
        var c = cameras[v]
        c.pose = (poseCorrections[v] * c.view).inverse
        return c
    }

    // MARK: Commands

    /// Reused working buffer, grown with some headroom.
    private func work(_ name: String, _ length: Int) throws -> any MTLBuffer {
        if let b = scratch[name], b.length >= length { return b }
        scratch[name] = nil
        guard let b = device.makeBuffer(length: max(256, length + length / 4), options: .storageModeShared) else { throw SceneTrainerError.allocationFailed }
        scratch[name] = b
        return b
    }

    private func run(_ body: (any MTLComputeCommandEncoder) throws -> Void) throws {
        guard let commands = queue.makeCommandBuffer(), let encoder = commands.makeComputeCommandEncoder() else { throw SceneTrainerError.commandFailed("no command buffer") }
        do { try body(encoder) } catch { encoder.endEncoding(); throw error }
        encoder.endEncoding()
        commands.commit()
        commands.waitUntilCompleted()
        if commands.status != .completed { throw SceneTrainerError.commandFailed(commands.error.map { "\($0)" } ?? "unknown") }
    }

    private enum Argument {
        case buffer(any MTLBuffer)
        case uniforms(Uniforms)
        case uint(UInt32)
        case uint2(SIMD2<UInt32>)
        case sort(SortParams)
    }

    private func bind(_ encoder: any MTLComputeCommandEncoder, _ name: String, _ arguments: [Argument]) -> any MTLComputePipelineState {
        let p = pipelines[name]!
        encoder.setComputePipelineState(p)
        for (i, a) in arguments.enumerated() {
            switch a {
            case .buffer(let b): encoder.setBuffer(b, offset: 0, index: i)
            case .uniforms(var u): encoder.setBytes(&u, length: MemoryLayout<Uniforms>.stride, index: i)
            case .uint(var u): encoder.setBytes(&u, length: 4, index: i)
            case .uint2(var u): encoder.setBytes(&u, length: 8, index: i)
            case .sort(var u): encoder.setBytes(&u, length: MemoryLayout<SortParams>.stride, index: i)
            }
        }
        return p
    }

    private func each(_ encoder: any MTLComputeCommandEncoder, _ name: String, _ n: Int, _ arguments: [Argument]) {
        let p = bind(encoder, name, arguments), w = p.threadExecutionWidth
        encoder.dispatchThreadgroups(MTLSize(width: (max(n, 1) + w - 1) / w, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: w, height: 1, depth: 1))
    }

    private func each(_ encoder: any MTLComputeCommandEncoder, _ name: String, _ w: Int, _ h: Int, planes: Int = 1, _ arguments: [Argument]) {
        // Kernels with many registers may allow fewer than 256 threads per group.
        let side = bind(encoder, name, arguments).maxTotalThreadsPerThreadgroup >= 256 ? 16 : 8
        encoder.dispatchThreadgroups(MTLSize(width: (w + side - 1) / side, height: (h + side - 1) / side, depth: planes),
                                     threadsPerThreadgroup: MTLSize(width: side, height: side, depth: 1))
    }

    /// Sums `n` values over levels of 256; the total ends in the returned
    /// buffer. With `prefix`, `values` becomes its exclusive prefix sum.
    @discardableResult
    private func scan(_ encoder: any MTLComputeCommandEncoder, _ values: any MTLBuffer, _ n: Int, name: String, prefix: Bool) throws -> any MTLBuffer {
        var levels: [(any MTLBuffer, Int)] = [(values, n)]
        repeat {
            let (input, size) = levels.last!
            let blocks = max(1, (size + 255) / 256)
            let sums = try work("scan-\(name)-\(levels.count)", blocks * 4)
            each(encoder, "scan_reduce", blocks, [.buffer(input), .buffer(sums), .uint(UInt32(size))])
            levels.append((sums, blocks))
        } while levels.last!.1 > 1
        let total = levels.last!.0
        if prefix {
            // The top level is a single sum, so the level below starts at 0.
            for l in Swift.stride(from: levels.count - 2, through: 0, by: -1) {
                let (target, size) = levels[l]
                each(encoder, "scan_down", max(1, (size + 255) / 256),
                     [.buffer(target), .buffer(levels[l + 1].0), .uint2(SIMD2(UInt32(size), l == levels.count - 2 ? 1 : 0))])
            }
        }
        return total
    }

    /// Stable radix sort, `passes` x 8 bits; an even number ends in buffers 0.
    private func sort(_ encoder: any MTLComputeCommandEncoder, keys: [any MTLBuffer], values: [any MTLBuffer], count n: Int, passes: Int, name: String) throws {
        let blocks = (n + RadixSort.blockSize - 1) / RadixSort.blockSize
        let counters = try work("counters-\(name)", RadixSort.buckets * blocks * 4)
        let groups = MTLSize(width: blocks, height: 1, depth: 1), threads = MTLSize(width: RadixSort.blockSize, height: 1, depth: 1)
        for pass in 0..<passes {
            let p = SortParams(count: UInt32(n), shift: UInt32(pass * 8), blockCount: UInt32(blocks))
            let a = pass & 1, b = 1 - a
            _ = bind(encoder, "radix_histogram", [.buffer(keys[a]), .buffer(counters), .sort(p)])
            encoder.dispatchThreadgroups(groups, threadsPerThreadgroup: threads)
            try scan(encoder, counters, RadixSort.buckets * blocks, name: "\(name)", prefix: true)
            _ = bind(encoder, "radix_scatter", [.buffer(keys[a]), .buffer(values[a]), .buffer(keys[b]), .buffer(values[b]), .buffer(counters), .sort(p)])
            encoder.dispatchThreadgroups(groups, threadsPerThreadgroup: threads)
        }
    }

    private func uniforms(camera: RenderCamera, view v: Int?, half: Bool, train: Bool, fraction: Double) -> Uniforms {
        let p = parameters
        let k = half ? camera.intrinsics.scaled(toWidth: camera.intrinsics.width / 2, height: camera.intrinsics.height / 2) : camera.intrinsics
        let m = camera.view, f = Float(min(max(fraction, 0), 1))
        let degree = min(shDegree, train ? p.shStarts.prefix { fraction >= $0 }.count : shDegree)
        let position = p.positionInitial * pow(p.positionFinal / p.positionInitial, f) * extent
        let fade = 1 - 0.8 * max(0, (f - 0.7) / 0.3) // calmer end of the run
        var source = SIMD4<UInt32>.zero
        var gain = SIMD3<Float>.one, weight: Float = 1
        if let v {
            weight = Self.blurWeight(blurs[v], half: p.blurLoss, floor: p.blurFloor)
            source.x = UInt32(half ? photoOffsets[v].half : photoOffsets[v].full)
            let d = depthOffsets[v]
            source.y = UInt32(d.offset); source.z = UInt32(d.width); source.w = UInt32(d.height)
            gain = gains[v]
        }
        return Uniforms(
            view: (m.c0, m.c1, m.c2, m.c3), intrinsics: SIMD4(k.fx, k.fy, k.cx, k.cy), cameraNear: SIMD4(camera.position, camera.near),
            sizes: SIMD4(UInt32(k.width), UInt32(k.height), UInt32(count), UInt32(stride)),
            tiles: SIMD4(UInt32((k.width + 15) / 16), UInt32((k.height + 15) / 16), UInt32(degree), weight.bitPattern),
            source: source, counts: .zero,
            loss: SIMD4(p.ssimWeight, p.depthWeight * pow(p.depthWeightFinal / max(p.depthWeight, 1e-6), f), p.depthTolerance, p.depthToleranceRelative),
            gain: SIMD4(gain, Self.lossScale),
            rates: SIMD4(position, p.logScale * fade, p.rotation * fade, p.logitOpacity * fade),
            rates2: SIMD4(p.shDC * fade, p.shRest * fade, p.opacityDecay, p.scaleDecay),
            adam: SIMD4(p.beta1, p.beta2, 1e-12, 1))
    }

    /// Keeps gradients per splat well inside fp32; Adam does not see it.
    static let lossScale: Float = 1024

    /// Projection, sorting, tile lists; fills `u.counts`. Two command buffers' worth
    /// of work, the second is left to the caller through `then`.
    private func rasterize(_ u: inout Uniforms, then: (any MTLComputeCommandEncoder, Uniforms) throws -> Void) throws {
        let n = count
        let records = try work("records", n * 64), flags = try work("flags", n * 4), counts = try work("counts", n * 4)
        let keys = try [work("depth-keys-0", n * 4), work("depth-keys-1", n * 4)]
        let visible = try [work("visible-0", n * 4), work("visible-1", n * 4)]
        var totals: (any MTLBuffer, any MTLBuffer)!
        let first = u
        try run { e in
            each(e, "scene_project", n, [.buffer(params), .uniforms(first), .buffer(records), .buffer(flags), .buffer(counts)])
            let seen = try scan(e, flags, n, name: "flags", prefix: true)
            each(e, "scene_compact", n, [.buffer(records), .buffer(flags), .buffer(keys[0]), .buffer(visible[0]), .uniforms(first)])
            totals = (seen, try scan(e, counts, n, name: "counts", prefix: false))
        }
        let v = Int(totals.0.contents().load(as: UInt32.self)), pairs = Int(totals.1.contents().load(as: UInt32.self))
        u.counts.x = UInt32(v)
        u.counts.y = UInt32(pairs)
        lastStats.visible = v
        lastStats.pairs = pairs
        let ready = u
        let pixels = Int(u.sizes.x * u.sizes.y), tiles = Int(u.tiles.x * u.tiles.y)
        let image = try work("image", pixels * 12), finalT = try work("final", pixels * 4), ends = try work("ends", pixels * 4)
        let ranges = try work("ranges", tiles * 8), pairOffsets = try work("pair-offsets", v * 4)
        let tileKeys = try [work("tile-keys-0", pairs * 4), work("tile-keys-1", pairs * 4)]
        let splats = try [work("splats-0", pairs * 4), work("splats-1", pairs * 4)]
        try run { e in
            each(e, "scene_clear", tiles * 2, [.buffer(ranges), .uint(UInt32(tiles * 2))])
            if v > 0, pairs > 0 {
                try sort(e, keys: keys, values: visible, count: v, passes: 4, name: "depth")
                each(e, "scene_pair_counts", v, [.buffer(visible[0]), .buffer(counts), .buffer(pairOffsets), .uniforms(ready)])
                try scan(e, pairOffsets, v, name: "pairs", prefix: true)
                each(e, "scene_emit", v, [.buffer(records), .buffer(visible[0]), .buffer(pairOffsets), .buffer(tileKeys[0]), .buffer(splats[0]), .uniforms(ready)])
                try sort(e, keys: tileKeys, values: splats, count: pairs, passes: 2, name: "tiles")
                each(e, "scene_ranges", pairs, [.buffer(tileKeys[0]), .buffer(ranges), .uniforms(ready)])
            }
            each(e, "scene_forward", Int(ready.sizes.x), Int(ready.sizes.y),
                 [.buffer(records), .buffer(splats[0]), .buffer(ranges), .uniforms(ready), .buffer(image), .buffer(finalT), .buffer(ends)])
            try then(e, ready)
        }
    }

    /// Loss, backward pass and update after `rasterize`.
    private func encodeTraining(_ e: any MTLComputeCommandEncoder, _ u: Uniforms) throws {
        try encodeLoss(e, u)
        try encodeBackward(e, u, grouped: backwardTiming?.usesGroups ?? false)
        try encodeUpdate(e, u)
    }

    private func encodeLoss(_ e: any MTLComputeCommandEncoder, _ u: Uniforms) throws {
        let w = Int(u.sizes.x), h = Int(u.sizes.y), pixels = w * h
        let image = try work("image", 0)
        let planes = try work("planes", pixels * 60), tmp = try work("blur", pixels * 60), moments = try work("moments", pixels * 60)
        let gradient = try work("gradient", pixels * 12), rows = try work("rows", h * 40)
        each(e, "scene_loss_prepare", w, h, [.buffer(image), .buffer(photos), .uniforms(u), .buffer(planes), .buffer(gradient)])
        each(e, "scene_row_sums", h, [.buffer(image), .buffer(photos), .uniforms(u), .buffer(rows)])
        if u.loss.x > 0 {
            let size = SIMD2(u.sizes.x, u.sizes.y)
            func blur(_ input: any MTLBuffer, _ output: any MTLBuffer, _ n: Int) {
                each(e, "scene_blur_h", w, h, planes: n, [.buffer(input), .buffer(tmp), .buffer(weights), .uint2(size)])
                each(e, "scene_blur_v", w, h, planes: n, [.buffer(tmp), .buffer(output), .buffer(weights), .uint2(size)])
            }
            let terms = try work("terms", pixels * 36)
            blur(planes, moments, 15)
            each(e, "scene_ssim_terms", w, h, [.buffer(moments), .uniforms(u), .buffer(terms)])
            blur(terms, moments, 9)
        }
        each(e, "scene_loss_combine", w, h, [.buffer(moments), .buffer(planes), .uniforms(u), .buffer(gradient), .buffer(photos)])
    }

    private func encodeBackward(_ e: any MTLComputeCommandEncoder, _ u: Uniforms, grouped: Bool) throws {
        each(e, grouped ? Self.groupedKernel : "scene_backward", Int(u.sizes.x), Int(u.sizes.y),
             [.buffer(try work("records", 0)), .buffer(try work("splats-0", 0)), .buffer(try work("ranges", 0)), .uniforms(u),
              .buffer(try work("final", 0)), .buffer(try work("ends", 0)), .buffer(try work("gradient", 0)), .buffer(depths), .buffer(screen)])
    }

    static let groupedKernel = "scene_backward_grouped"

    /// Runs both backward kernels on the photo just rasterized and remembers the
    /// faster one, unless they disagree (E86). Six passes once per training.
    private func compareBackward(_ u: Uniforms) throws {
        guard pipelines[Self.groupedKernel] != nil, u.counts.x > 0 else { return }
        let n = count * 10, sums = screen.contents().assumingMemoryBound(to: Float.self)
        var times = [Double.infinity, .infinity], single: [Float] = []
        var apart = [Double](repeating: 0, count: 10), size = apart
        for turn in 0..<3 {
            for grouped in [false, true] {
                memset(screen.contents(), 0, n * 4)
                let start = DispatchTime.now().uptimeNanoseconds
                try run { try encodeBackward($0, u, grouped: grouped) }
                let k = grouped ? 1 : 0
                times[k] = min(times[k], Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6)
                guard turn == 0 else { continue }
                if grouped {
                    for i in 0..<n {
                        apart[i % 10] += Double(abs(single[i] - sums[i]))
                        size[i % 10] += Double(abs(single[i]))
                    }
                } else {
                    single = Array(UnsafeBufferPointer(start: sums, count: n))
                }
            }
        }
        memset(screen.contents(), 0, n * 4)
        // NaN counts as completely different.
        let worst = zip(apart, size).map { a, s in a == 0 ? 0 : a / s }.reduce(0) { $1.isFinite ? max($0, $1) : .infinity }
        backwardTiming = .init(single: times[0], grouped: times[1], difference: worst.isFinite ? worst : 1)
    }

    private func encodeUpdate(_ e: any MTLComputeCommandEncoder, _ u: Uniforms) throws {
        let v = Int(u.counts.x), records = try work("records", 0)
        let poseGradients = try work("pose-gradients", v * 24), poseSums = try work("pose-sums", (v + 255) / 256 * 24)
        guard v > 0 else { return }
        each(e, "scene_update", v, [.buffer(params), .buffer(moment1), .buffer(moment2), .buffer(records), .buffer(screen), .buffer(stats),
                                    .buffer(try work("visible-0", 0)), .buffer(poseGradients), .uniforms(u)])
        each(e, "scene_pose_reduce", (v + 255) / 256, [.buffer(poseGradients), .buffer(poseSums), .uniforms(u)])
    }

    /// 3DGS: 1.1 x the largest camera distance from the camera centroid.
    static func sceneExtent(cameras: [RenderCamera]) -> Float {
        let centroid = cameras.map(\.position).reduce(SIMD3<Float>.zero, +) / Float(max(1, cameras.count))
        return max(1.1 * (cameras.map { length($0.position - centroid) }.max() ?? 0), 0.1)
    }

    // MARK: Steps

    /// One step on the next keyframe. `fraction` (0...1) is the position in
    /// the whole run and drives every schedule, so a time budget works as
    /// well as a step budget.
    public func trainStep(fraction: Double) throws {
        try drainingPool {
            if order.isEmpty { order = nextRound() }
            let v = order.removeLast()
            var u = uniforms(camera: camera(v), view: v, half: isCoarse(fraction), train: true, fraction: fraction)
            if compared {
                try rasterize(&u, then: encodeTraining)
            } else {
                compared = true
                try rasterize(&u, then: encodeLoss)
                try compareBackward(u)
                try run {
                    try encodeBackward($0, u, grouped: backwardTiming?.usesGroups ?? false)
                    try encodeUpdate($0, u)
                }
            }
            step += 1
            finishStep(view: v, u, fraction: fraction)
            let p = parameters
            let due = p.clearAt.count { fraction >= $0 }
            if due > clearings {
                clearings = due
                clearFloating()
                lastDensify = step - p.densifyEvery
            }
            if step - lastDensify >= p.densifyEvery, fraction >= p.densifyFrom {
                lastDensify = step
                // Nobody reads them now, and a second copy of the splats needs the room.
                freeWork()
                try densify(grow: fraction < p.densifyUntil, half: isCoarse(fraction))
            }
        }
    }

    private func isCoarse(_ fraction: Double) -> Bool { fraction < parameters.coarseUntil && parameters.startsAt < parameters.coarseUntil }

    /// Gives back what only a step needs; the next one makes it again.
    func freeWork() { scratch.removeAll() }

    /// Before another round over the later part of the schedule: floating
    /// splats are cleared again, as when a finished model is continued.
    func restartSchedule() { clearings = 0 }

    /// Weight of a photo with `blur`, 0.5 at `half`.
    static func blurWeight(_ blur: Float, half: Float, floor: Float) -> Float {
        half > 0 ? max(floor, 1 / (1 + (blur / half) * (blur / half))) : 1
    }

    /// Views of the next round over the scan, blurred ones not in every round.
    func nextRound() -> [Int] {
        var round: [Int] = []
        while round.isEmpty {
            for v in cameras.indices {
                credit[v] += Self.blurWeight(blurs[v], half: parameters.blurSampling, floor: parameters.blurFloor)
                if credit[v] >= 1 { credit[v] -= 1; round.append(v) }
            }
        }
        return round.shuffled(using: &random)
    }

    private func finishStep(view v: Int, _ u: Uniforms, fraction: Double) {
        let h = Int(u.sizes.y)
        guard let rows = scratch["rows"] else { return }
        let r = rows.contents().assumingMemoryBound(to: Float.self)
        var sums = [Double](repeating: 0, count: 10)
        for y in 0..<h { for k in 0..<10 { sums[k] += Double(r[y * 10 + k]) } }
        lastStats.mse = Float((sums[6] + sums[7] + sums[8]) / max(1, 3 * sums[9]))
        if parameters.optimizeExposure, step > cameras.count / 2 {
            var gain = gains[v]
            let enough = 0.001 * Double(u.sizes.x * u.sizes.y)
            for c in 0..<3 where sums[3 + c] > enough {
                let fit = Float(sums[c] / sums[3 + c])
                gain[c] += 0.3 * (min(max(fit, 0.4), 2.5) - gain[c])
            }
            gains[v] = gain
            // The mean stays 1: brightness belongs to the splats.
            if step % cameras.count == 0 {
                var mean = SIMD3<Float>.zero
                for g in gains { mean += SIMD3(log(g.x), log(g.y), log(g.z)) }
                mean /= Float(gains.count)
                let scale = SIMD3(exp(-mean.x), exp(-mean.y), exp(-mean.z))
                for i in gains.indices { gains[i] *= scale }
            }
        }
        if parameters.optimizePoses, fraction >= parameters.posesFrom, u.counts.x > 0, let buffer = scratch["pose-sums"] {
            let s = buffer.contents().assumingMemoryBound(to: Float.self)
            var g = [Double](repeating: 0, count: 6)
            for b in 0..<(Int(u.counts.x) + 255) / 256 { for k in 0..<6 { g[k] += Double(s[b * 6 + k]) } }
            movePose(v, SIMD3(Float(g[0]), Float(g[1]), Float(g[2])), SIMD3(Float(g[3]), Float(g[4]), Float(g[5])), fraction: Float(fraction))
        }
    }

    private func movePose(_ v: Int, _ rotation: SIMD3<Float>, _ translation: SIMD3<Float>, fraction: Float) {
        guard rotation.x.isFinite, translation.x.isFinite else { return }
        var (mr, mt, vr, vt, n) = poseMoments[v]
        n += 1
        // Few visits per keyframe: a shorter memory than the splats.
        let b1: Float = 0.8, b2: Float = 0.95
        mr = b1 * mr + (1 - b1) * rotation; mt = b1 * mt + (1 - b1) * translation
        vr = b2 * vr + (1 - b2) * rotation * rotation; vt = b2 * vt + (1 - b2) * translation * translation
        poseMoments[v] = (mr, mt, vr, vt, n)
        let c1 = 1 - pow(b1, Float(n)), c2 = 1 - pow(b2, Float(n)), fade = 1 - 0.9 * fraction
        func delta(_ m: SIMD3<Float>, _ s: SIMD3<Float>, _ rate: Float) -> SIMD3<Float> {
            -rate * fade * (m / c1) / ((s / c2).squareRoot() + 1e-12)
        }
        poseCorrections[v] = Pose.exp(rotation: delta(mr, vr, parameters.poseRotation), translation: delta(mt, vt, parameters.poseTranslation)) * poseCorrections[v]
    }

    /// Makes splats in measured free space invisible; `densify` then removes them.
    private func clearFloating() {
        let p = params.contents().assumingMemoryBound(to: Float.self), z = depths.contents().assumingMemoryBound(to: Float16.self)
        let surfaces = cameras.indices.compactMap { v -> FloatingSplats.Surface? in
            let d = depthOffsets[v]
            guard d.width > 0 else { return nil }
            let map = DepthMap(width: d.width, height: d.height, meters: (0..<(d.width * d.height)).map { Float(z[d.offset + $0]) })
            return FloatingSplats.Surface(camera: camera(v), depth: map)
        }
        var positions = [Float](repeating: 0, count: count * 3)
        for i in 0..<count { for k in 0..<3 { positions[i * 3 + k] = p[i * stride + k] } }
        for (i, floats) in parameters.floating.find(positions: positions, surfaces: surfaces).enumerated() where floats { p[i * stride + 10] = -20 }
    }

    /// Prunes and adds splats; the optimizer state moves along.
    func densify(grow: Bool, half: Bool) throws {
        let p = params.contents().assumingMemoryBound(to: Float.self), st = stats.contents().assumingMemoryBound(to: Float.self)
        // 3DGS measures the gradient in normalized image coordinates of a mean loss.
        let toNormalized = Float(photoWidth) / (half ? 4 : 2) / Self.lossScale
        let (plan, children) = parameters.densifier.plan(params: p, count: count, stride: stride, grow: grow, gradient: { i in
            st[i * 4 + 2] > 0 ? st[i * 4 + 1] / st[i * 4 + 2] * toNormalized : 0
        }, random: &random)
        let next = plan.source.count
        if next == count, plan.firstNew == count {
            for i in 0..<count { st[i * 4 + 1] = 0; st[i * 4 + 2] = 0; st[i * 4 + 3] = 0 }
            return
        }
        /// One buffer at a time, so the peak stays at one extra copy.
        func moved(_ old: any MTLBuffer, _ width: Int, fresh: [Float]?) throws -> any MTLBuffer {
            guard let b = device.makeBuffer(length: max(16, next * width * 4), options: .storageModeShared) else { throw SceneTrainerError.allocationFailed }
            let from = old.contents().assumingMemoryBound(to: Float.self), to = b.contents().bindMemory(to: Float.self, capacity: max(1, next * width))
            for j in 0..<plan.firstNew { (to + j * width).update(from: from + Int(plan.source[j]) * width, count: width) }
            let rest = (next - plan.firstNew) * width
            if rest > 0 {
                if let fresh { fresh.withUnsafeBufferPointer { (to + plan.firstNew * width).update(from: $0.baseAddress!, count: rest) } }
                else { memset(to + plan.firstNew * width, 0, rest * 4) }
            }
            return b
        }
        params = try moved(params, stride, fresh: children)
        moment1 = try moved(moment1, stride, fresh: nil)
        moment2 = try moved(moment2, stride, fresh: nil)
        stats = try moved(stats, 4, fresh: nil)
        let s = stats.contents().assumingMemoryBound(to: Float.self)
        for i in 0..<next { s[i * 4 + 1] = 0; s[i * 4 + 2] = 0; s[i * 4 + 3] = 0 }
        guard let screen = device.makeBuffer(length: max(16, next * 40), options: .storageModeShared) else { throw SceneTrainerError.allocationFailed }
        memset(screen.contents(), 0, screen.length)
        self.screen = screen
        count = next
    }

    // MARK: Output and tests

    /// Rendered image without exposure, all SH bands.
    public func render(_ camera: RenderCamera) throws -> ColorImage {
        try drainingPool {
            var u = uniforms(camera: camera, view: nil, half: false, train: false, fraction: 1)
            try rasterize(&u) { _, _ in }
            let w = Int(u.sizes.x), h = Int(u.sizes.y)
            let p = scratch["image"]!.contents().assumingMemoryBound(to: Float.self)
            return ColorImage(width: w, height: h, rgb: Array(UnsafeBufferPointer(start: p, count: w * h * 3)))
        }
    }

    /// PSNR of a keyframe's photo against the render at full width, after the
    /// best exposure per channel: comparable between two states of the splats.
    public func photoPSNR(_ v: Int) throws -> Double {
        let picture = try render(camera(v)), n = picture.width * picture.height
        let photo = photos.contents().assumingMemoryBound(to: UInt32.self) + photoOffsets[v].full
        var sum = 0.0
        for c in 0..<3 {
            func target(_ i: Int) -> Double { Double(photo[i] >> UInt32(8 * c) & 255) / 255 }
            var xy = 0.0, xx = 1e-9
            for i in 0..<n where photo[i] >> 24 != 0 {
                let x = Double(picture.rgb[i * 3 + c])
                xy += x * target(i)
                xx += x * x
            }
            let gain = min(max(xy / xx, 0.4), 2.5)
            for i in 0..<n where photo[i] >> 24 != 0 {
                let d = gain * Double(picture.rgb[i * 3 + c]) - target(i)
                sum += d * d
            }
        }
        let used = (0..<n).count { photo[$0] >> 24 != 0 }
        return ScanReconstructor.psnr(sum / Double(max(1, 3 * used)))
    }

    /// Raw gradient of one view's loss (interleaved, scaled by `lossScale`)
    /// and of its camera, without an update.
    func gradients(view v: Int, fraction: Double, grouped: Bool = false) throws -> (splats: [Float], camera: [Float]) {
        memset(moment1.contents(), 0, moment1.length)
        var u = uniforms(camera: camera(v), view: v, half: isCoarse(fraction), train: true, fraction: fraction)
        u.adam.w = 0
        try rasterize(&u) { e, ready in
            try encodeLoss(e, ready)
            try encodeBackward(e, ready, grouped: grouped)
            try encodeUpdate(e, ready)
        }
        let g = moment1.contents().assumingMemoryBound(to: Float.self)
        let out = Array(UnsafeBufferPointer(start: g, count: count * stride))
        memset(moment1.contents(), 0, moment1.length)
        let s = scratch["pose-sums"]!.contents().assumingMemoryBound(to: Float.self)
        var camera = [Float](repeating: 0, count: 6)
        for b in 0..<(Int(u.counts.x) + 255) / 256 { for k in 0..<6 { camera[k] += s[b * 6 + k] } }
        return (out, camera)
    }

    var floatsPerSplat: Int { stride }
}
#endif
