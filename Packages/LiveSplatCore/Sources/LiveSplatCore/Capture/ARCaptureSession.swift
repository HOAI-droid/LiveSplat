// ARKit capture for phase 1 (M1): runs world tracking with LiDAR scene depth,
// fixes exposure (at most 1/120 s, E58), white balance and focus after one
// second of automatic adjustment, picks keyframes and writes them as a Nerfstudio dataset.
//
// Threads: ARKit delivers frames on `frameQueue`, where the keyframe decision
// runs (budget below 1 ms). Encoding and file writes run on `ioQueue`. At most
// one frame is held by the selector and at most `maxPendingWrites` by the
// writer, so ARKit's frame pool is never exhausted.

#if os(iOS) && canImport(ARKit)
import ARKit
import AVFoundation
import CoreImage
import Foundation
import ImageIO

public struct CaptureStatus: Equatable, Sendable {
    public enum Phase: Equatable, Sendable {
        case idle
        /// Automatic exposure is settling (first second).
        case warmingUp
        case recording
        case finishing
        case finished(URL)
        case failed(String)
    }

    public var phase: Phase = .idle
    public var tracking: TrackingQuality = .initializing
    public var keyframes = 0
    public var exposureLocked = false
    /// Windows in which every frame was too blurred ("slower" hint).
    public var blurryWindows = 0
    /// Keyframes skipped because writing fell behind.
    public var droppedKeyframes = 0
    public var startPoints = 0
    /// Instant splats shown in the camera image (M3).
    public var splats = 0
    /// Time for upsampling and splatting the last keyframe.
    public var instantMilliseconds: Double = 0
    /// Where depth is upsampled live ("GPU" or "CPU") and why not GPU.
    public var depthBackend = ""
    public var depthBackendNote: String?
    /// Hint for the person scanning (ScanAdvisor), nil when all is well.
    public var hint: ScanHint?
    /// Live training steps (M6), 0 when live training is off.
    public var trainingSteps = 0

    public init() {}
}

public final class ARCaptureSession: NSObject, ARSessionDelegate, @unchecked Sendable {
    public let session = ARSession()
    public static let maxPendingWrites = 2
    public static let warmUpSeconds: Double = 1

    private let frameQueue = DispatchQueue(label: "livesplat.capture.frames", qos: .userInteractive)
    private let ioQueue = DispatchQueue(label: "livesplat.capture.io", qos: .userInitiated)
    private let onStatus: @Sendable (CaptureStatus) -> Void
    private let onSplats: (@Sendable (GaussianCloud) -> Void)?

    // Confined to frameQueue.
    private var status = CaptureStatus()
    private var selector = KeyframeSelector<FrameBox>()
    private var firstTimestamp: Double?
    private var pendingWrites = 0
    private var cachedSceneDepth: Float?
    private var frameCounter = 0
    private var advisor = ScanAdvisor(maxBlurPixels: 2, maxDepth: 5)
    private var motion = BlurEstimator()
    private var live: LiveInstantSplats?
    private var lastFrameTimestamp: Double?
    private var expectedFrameInterval = 1.0 / 60

    // Confined to ioQueue.
    private var writer: NerfstudioDatasetWriter?
    private var startPoints = StartPointCloud()
    private var instant: LiveInstantSplats?
    private var mode: ScanMode = .room
    private let ciContext = CIContext(options: [.cacheIntermediates: false])

    /// - Parameters:
    ///   - onStatus: called on a background queue whenever the status changes.
    ///   - onSplats: called on a background queue with the instant splats
    ///     after each processed keyframe; nil turns instant splats off.
    public init(onStatus: @escaping @Sendable (CaptureStatus) -> Void,
                onSplats: (@Sendable (GaussianCloud) -> Void)? = nil) {
        self.onStatus = onStatus
        self.onSplats = onSplats
        super.init()
        session.delegate = self
        session.delegateQueue = frameQueue
    }

    public static var isSupported: Bool {
        ARWorldTrackingConfiguration.isSupported
            && ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth)
    }

    public static func videoFormat(for quality: CaptureQuality) -> ARConfiguration.VideoFormat? {
        switch quality {
        case .detail4K:
            return ARWorldTrackingConfiguration.recommendedVideoFormatFor4KResolution
        case .standard1440p:
            return ARWorldTrackingConfiguration.supportedVideoFormats
                .filter { $0.imageResolution.width == 1920 && $0.imageResolution.height == 1440 }
                .max { $0.framesPerSecond < $1.framesPerSecond }
        }
    }

    /// Starts a new scan into `directory`.
    /// - Parameter liveTraining: trains the instant splats during the scan
    ///   (M6, experimental): CPU slices limited by LiveTrainingBudget.
    public func start(mode: ScanMode, quality: CaptureQuality, directory: URL, appVersion: String,
                      policy: KeyframePolicy? = nil, liveTraining: Bool = false) throws {
        let configuration = ARWorldTrackingConfiguration()
        if let format = Self.videoFormat(for: quality) {
            configuration.videoFormat = format
        }
        // Default blur limit by the width the scan will be trained at.
        let policy = policy ?? KeyframePolicy.forCapture(
            width: Int(configuration.videoFormat.imageResolution.width), mode: mode)
        let metadata = CaptureMetadata(
            appVersion: appVersion,
            device: DeviceInfo.modelIdentifier,
            mode: mode,
            quality: quality,
            startedAt: Date(),
            policy: policy
        )
        let writer = try NerfstudioDatasetWriter(directory: directory, metadata: metadata)

        configuration.frameSemantics = [.sceneDepth]
        configuration.isAutoFocusEnabled = true // locked after the warm-up
        configuration.environmentTexturing = .none
        // Planes are a second source for the export alignment (planes.json).
        configuration.planeDetection = [.horizontal, .vertical]

        let depthBackend = onSplats == nil ? nil : DepthBackend.best(parameters: LiveInstantSplats.depthParameters(maxDepth: mode.maxDepthMeters))
        let instant = onSplats.map { onSplats in
            LiveInstantSplats(maxDepth: mode.maxDepthMeters, maxSplats: min(SplatBudget.current().maxSplats, 2_000_000),
                              training: liveTraining ? LiveInstantSplats.Training() : nil, depth: depthBackend) { [weak self] snapshot in
                onSplats(snapshot.cloud)
                guard let self else { return }
                frameQueue.async { [self] in
                    status.splats = snapshot.cloud.count
                    status.instantMilliseconds = snapshot.lastMilliseconds
                    status.trainingSteps = snapshot.trainingSteps
                    publish()
                }
            }
        }
        ioQueue.sync {
            self.writer = writer
            self.startPoints = StartPointCloud()
            self.instant = instant
            self.mode = mode
        }
        frameQueue.sync {
            status = CaptureStatus()
            status.phase = .warmingUp
            status.depthBackend = depthBackend?.name ?? ""
            status.depthBackendNote = depthBackend?.note
            selector = KeyframeSelector(policy: policy)
            firstTimestamp = nil
            meteredExposure = 0
            pendingWrites = 0
            cachedSceneDepth = nil
            frameCounter = 0
            advisor = ScanAdvisor(maxBlurPixels: policy.maxBlurPixels, maxDepth: mode.maxDepthMeters)
            live = instant
            lastFrameTimestamp = nil
            expectedFrameInterval = 1 / Double(max(1, configuration.videoFormat.framesPerSecond))
            motion.reset()
            publish()
        }
        session.run(configuration, options: [.resetTracking, .removeExistingAnchors])
    }

    /// Ends the scan; the status turns `.finished` once all files are written.
    public func stop() {
        frameQueue.async { [self] in
            guard status.phase == .recording || status.phase == .warmingUp else { return }
            if let last = selector.flush() {
                enqueue(last)
            }
            status.phase = .finishing
            publish()
            let planes = Self.planes(session.currentFrame?.anchors ?? [])
            session.pause()
            ioQueue.async { [self] in
                let result: CaptureStatus.Phase
                do {
                    guard let writer else { throw NerfstudioDatasetWriter.WriterError.noFrames }
                    let url = try writer.finish(startPoints: startPoints.points, instantSplats: instant?.finish())
                    // Optional extra: a missing planes.json only costs the second alignment source.
                    if !planes.isEmpty { try? ScanPlanes(planes: planes).write(to: url.deletingLastPathComponent()) }
                    result = .finished(url.deletingLastPathComponent())
                } catch {
                    result = .failed(String(describing: error))
                }
                writer = nil
                instant = nil
                frameQueue.async { [self] in
                    status.phase = result
                    publish()
                }
            }
        }
    }

    /// ARKit plane anchors as platform independent planes (world space).
    static func planes(_ anchors: [ARAnchor]) -> [ScanPlane] {
        anchors.compactMap { anchor -> ScanPlane? in
            guard let plane = anchor as? ARPlaneAnchor else { return nil }
            let t = plane.transform
            let c = t * SIMD4<Float>(plane.center.x, plane.center.y, plane.center.z, 1)
            let n = SIMD3<Float>(t.columns.1.x, t.columns.1.y, t.columns.1.z)
            let kind: ScanPlane.Kind
            switch plane.classification {
            case .floor: kind = .floor
            case .wall: kind = .wall
            case .ceiling: kind = .ceiling
            case .table: kind = .table
            case .seat: kind = .seat
            case .door: kind = .door
            case .window: kind = .window
            default: kind = .none
            }
            return ScanPlane(kind: kind, vertical: plane.alignment == .vertical, center: SIMD3(c.x, c.y, c.z),
                             normal: n, extent: SIMD2(plane.planeExtent.width, plane.planeExtent.height))
        }
    }

    // MARK: ARSessionDelegate (frameQueue)

    public func session(_ session: ARSession, didUpdate frame: ARFrame) {
        let tracking = Self.quality(frame.camera.trackingState)
        if tracking != status.tracking {
            status.tracking = tracking
            publish()
        }
        switch status.phase {
        case .warmingUp:
            let first = firstTimestamp ?? frame.timestamp
            firstTimestamp = first
            if frame.timestamp - first >= Self.warmUpSeconds, tracking == .normal {
                lockCamera()
                status.phase = .recording
                publish()
            }
            return
        case .recording:
            break
        default:
            return
        }

        frameCounter += 1
        // Late camera frames make the live trainer back off.
        if let last = lastFrameTimestamp { live?.reportFrame(interval: frame.timestamp - last, expected: expectedFrameInterval) }
        lastFrameTimestamp = frame.timestamp
        if frameCounter % 6 == 1, let depth = frame.sceneDepth?.depthMap {
            cachedSceneDepth = FrameConverter.depthMap(depth).sparseMedian()
        }
        let camera = frame.camera
        let sample = FrameSample(
            timestamp: frame.timestamp,
            pose: Pose(camera.transform),
            focalLengthPixels: camera.intrinsics.columns.0.x,
            exposureDuration: camera.exposureDuration,
            sceneDepth: cachedSceneDepth,
            sharpness: FrameConverter.sharpness(frame.capturedImage),
            trackingNormal: tracking == .normal
        )
        let blurryBefore = selector.blurryWindows
        if let keyframe = selector.process(sample, payload: FrameBox(frame)) {
            enqueue(keyframe)
        }
        var changed = false
        if selector.blurryWindows != blurryBefore {
            status.blurryWindows = selector.blurryWindows
            changed = true
        }
        let blur = motion.blur(for: sample)
        if advisor.observe(ScanAdvisor.Observation(
            timestamp: frame.timestamp, tracking: tracking, blurPixels: blur, exposureSeconds: max(camera.exposureDuration, meteredExposure),
            sceneDepth: cachedSceneDepth, keyframes: selector.keyframeCount, blurryWindows: selector.blurryWindows)) {
            status.hint = advisor.hint
            changed = true
        }
        if changed { publish() }
    }

    public func session(_ session: ARSession, didFailWithError error: any Error) {
        status.phase = .failed(error.localizedDescription)
        publish()
    }

    // MARK: Private

    private func enqueue(_ keyframe: SelectedKeyframe<FrameBox>) {
        guard pendingWrites < Self.maxPendingWrites else {
            status.droppedKeyframes += 1
            publish()
            return
        }
        pendingWrites += 1
        status.keyframes += 1
        publish()
        ioQueue.async { [self] in
            let added = write(keyframe)
            frameQueue.async { [self] in
                pendingWrites -= 1
                status.startPoints += added
                publish()
            }
        }
    }

    /// Converts and writes one keyframe (ioQueue). Returns the number of new start points.
    private func write(_ keyframe: SelectedKeyframe<FrameBox>) -> Int {
        guard let writer else { return 0 }
        let frame = keyframe.payload.frame
        let image = frame.capturedImage
        let intrinsics = CameraIntrinsics(
            frame.camera.intrinsics,
            width: CVPixelBufferGetWidth(image),
            height: CVPixelBufferGetHeight(image)
        )
        guard let jpeg = FrameConverter.jpeg(image, context: ciContext) else { return 0 }
        let depth = frame.sceneDepth.map { FrameConverter.depthMap($0.depthMap) }
        let confidence = frame.sceneDepth?.confidenceMap.map { FrameConverter.confidenceMap($0) }
        let record = KeyframeRecord(
            index: keyframe.index,
            timestamp: frame.timestamp,
            cameraToWorld: keyframe.sample.pose,
            intrinsics: intrinsics,
            image: jpeg,
            depth: depth,
            confidence: confidence,
            blurPixels: keyframe.blurPixels,
            sharpness: keyframe.sample.sharpness
        )
        do {
            try writer.add(record)
        } catch {
            return 0
        }
        guard var depth else { return 0 }
        if let instant, let color = FrameConverter.colorImage(image, width: LiveInstantSplats.workingWidth) {
            instant.submit(LiveInstantSplats.Input(
                color: color,
                depth: depth,
                confidence: confidence,
                intrinsics: intrinsics.scaled(toWidth: color.width, height: color.height),
                cameraToWorld: keyframe.sample.pose))
        }
        let maxDepth = mode.maxDepthMeters
        depth.meters = depth.meters.map { $0 <= maxDepth ? $0 : 0 }
        return FrameConverter.withColorSampler(image) { sample in
            startPoints.add(depth: depth, confidence: confidence, intrinsics: intrinsics, cameraToWorld: keyframe.sample.pose, color: sample)
        } ?? 0
    }

    /// Shortens long metered exposures before the lock (higher ISO, same brightness).
    private let exposureLimit = ExposureLimit()
    /// Exposure chosen by the automatic metering at the lock (0 before).
    private var meteredExposure: Double = 0

    /// Fixes exposure, white balance and focus at their current values; a
    /// long exposure is first traded for ISO (`exposureLimit`).
    private func lockCamera() {
        guard let device = ARWorldTrackingConfiguration.configurableCaptureDeviceForPrimaryCamera else { return }
        do {
            try device.lockForConfiguration()
        } catch {
            return
        }
        var exposure = device.exposureDuration.seconds
        // The scan hints judge the light by the metered exposure, not the shortened one.
        meteredExposure = exposure
        var iso = device.iso
        let format = device.activeFormat
        if device.isExposureModeSupported(.custom),
           let short = exposureLimit.adjusted(duration: exposure, iso: iso, minISO: format.minISO, maxISO: format.maxISO,
                                              minDuration: format.minExposureDuration.seconds) {
            // Custom mode holds the values fixed like .locked (E58).
            let duration = min(short.duration, format.maxExposureDuration.seconds)
            device.setExposureModeCustom(duration: CMTime(seconds: duration, preferredTimescale: 1_000_000),
                                         iso: min(max(short.iso, format.minISO), format.maxISO), completionHandler: nil)
            exposure = duration
            iso = short.iso
        } else if device.isExposureModeSupported(.locked) {
            device.exposureMode = .locked
        }
        if device.isWhiteBalanceModeSupported(.locked) { device.whiteBalanceMode = .locked }
        if device.isFocusModeSupported(.locked) { device.focusMode = .locked }
        let raw = device.deviceWhiteBalanceGains
        let gains = [raw.redGain, raw.greenGain, raw.blueGain]
        device.unlockForConfiguration()

        status.exposureLocked = true
        ioQueue.async { [self] in
            writer?.metadata.exposureDurationSeconds = exposure
            writer?.metadata.iso = iso
            writer?.metadata.whiteBalanceGains = gains
        }
    }

    private func publish() {
        onStatus(status)
    }

    private static func quality(_ state: ARCamera.TrackingState) -> TrackingQuality {
        switch state {
        case .normal: return .normal
        case .notAvailable: return .notAvailable
        case .limited(let reason):
            switch reason {
            case .initializing: return .initializing
            case .excessiveMotion: return .excessiveMotion
            case .insufficientFeatures: return .insufficientFeatures
            case .relocalizing: return .relocalizing
            @unknown default: return .insufficientFeatures
            }
        }
    }
}

/// ARFrame is not Sendable; it is only ever touched by one queue at a time.
struct FrameBox: @unchecked Sendable {
    let frame: ARFrame
    init(_ frame: ARFrame) { self.frame = frame }
}

/// Copies and converts ARKit pixel buffers.
enum FrameConverter {
    static func jpeg(_ buffer: CVPixelBuffer, context: CIContext, quality: Double = 0.95) -> Data? {
        guard let space = CGColorSpace(name: CGColorSpace.sRGB) else { return nil }
        let key = CIImageRepresentationOption(rawValue: kCGImageDestinationLossyCompressionQuality as String)
        return context.jpegRepresentation(of: CIImage(cvPixelBuffer: buffer), colorSpace: space, options: [key: quality])
    }

    static func depthMap(_ buffer: CVPixelBuffer) -> DepthMap {
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        let width = CVPixelBufferGetWidth(buffer)
        let height = CVPixelBufferGetHeight(buffer)
        let bytesPerRow = CVPixelBufferGetBytesPerRow(buffer)
        var meters = [Float](repeating: 0, count: width * height)
        if let base = CVPixelBufferGetBaseAddress(buffer) {
            for y in 0..<height {
                let row = base.advanced(by: y * bytesPerRow).assumingMemoryBound(to: Float32.self)
                for x in 0..<width { meters[y * width + x] = row[x] }
            }
        }
        return DepthMap(width: width, height: height, meters: meters)
    }

    static func confidenceMap(_ buffer: CVPixelBuffer) -> ConfidenceMap {
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        let width = CVPixelBufferGetWidth(buffer)
        let height = CVPixelBufferGetHeight(buffer)
        let bytesPerRow = CVPixelBufferGetBytesPerRow(buffer)
        var values = [UInt8](repeating: 0, count: width * height)
        if let base = CVPixelBufferGetBaseAddress(buffer) {
            for y in 0..<height {
                let row = base.advanced(by: y * bytesPerRow).assumingMemoryBound(to: UInt8.self)
                for x in 0..<width { values[y * width + x] = row[x] }
            }
        }
        return ConfidenceMap(width: width, height: height, values: values)
    }

    /// Edge score of the luma plane, about 240 samples per row.
    static func sharpness(_ buffer: CVPixelBuffer) -> Float? {
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        guard CVPixelBufferGetPlaneCount(buffer) >= 2,
              let base = CVPixelBufferGetBaseAddressOfPlane(buffer, 0) else { return nil }
        let width = CVPixelBufferGetWidthOfPlane(buffer, 0)
        let height = CVPixelBufferGetHeightOfPlane(buffer, 0)
        let bytesPerRow = CVPixelBufferGetBytesPerRowOfPlane(buffer, 0)
        let luma = UnsafeBufferPointer(start: base.assumingMemoryBound(to: UInt8.self), count: bytesPerRow * height)
        return Sharpness.laplacianVariance(luma: luma, width: width, height: height, bytesPerRow: bytesPerRow, step: max(4, width / 240))
    }

    /// Box-filtered RGB copy of the bi-planar YCbCr image at `width`
    /// (e.g. 1920 x 1440 -> 480 x 360): luma averaged over each block,
    /// chroma from the block center.
    static func colorImage(_ buffer: CVPixelBuffer, width: Int) -> ColorImage? {
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        guard CVPixelBufferGetPlaneCount(buffer) >= 2,
              let yBase = CVPixelBufferGetBaseAddressOfPlane(buffer, 0),
              let cBase = CVPixelBufferGetBaseAddressOfPlane(buffer, 1) else { return nil }
        let fullWidth = CVPixelBufferGetWidthOfPlane(buffer, 0)
        let fullHeight = CVPixelBufferGetHeightOfPlane(buffer, 0)
        let factor = max(1, fullWidth / width)
        let w = fullWidth / factor, h = fullHeight / factor
        let yRow = CVPixelBufferGetBytesPerRowOfPlane(buffer, 0)
        let cRow = CVPixelBufferGetBytesPerRowOfPlane(buffer, 1)
        let yPlane = yBase.assumingMemoryBound(to: UInt8.self)
        let cPlane = cBase.assumingMemoryBound(to: UInt8.self)
        var image = ColorImage(width: w, height: h)
        let norm = 1 / Float(factor * factor)
        for y in 0..<h {
            for x in 0..<w {
                var sum = 0
                for dy in 0..<factor {
                    let row = (y * factor + dy) * yRow + x * factor
                    for dx in 0..<factor { sum += Int(yPlane[row + dx]) }
                }
                let cx = x * factor + factor / 2, cy = y * factor + factor / 2
                let c = (cy / 2) * cRow + (cx / 2) * 2
                let luma = UInt8(min(255, Float(sum) * norm))
                let rgb = YCbCr.toRGB(y: luma, cb: cPlane[c], cr: cPlane[c + 1])
                image[x, y] = SIMD3(Float(rgb.x), Float(rgb.y), Float(rgb.z)) / 255
            }
        }
        return image
    }

    /// Calls `body` with an RGB lookup into the bi-planar YCbCr image.
    static func withColorSampler<R>(_ buffer: CVPixelBuffer, _ body: ((Float, Float) -> SIMD3<UInt8>) -> R) -> R? {
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        guard CVPixelBufferGetPlaneCount(buffer) >= 2,
              let yBase = CVPixelBufferGetBaseAddressOfPlane(buffer, 0),
              let cBase = CVPixelBufferGetBaseAddressOfPlane(buffer, 1) else { return nil }
        let width = CVPixelBufferGetWidthOfPlane(buffer, 0)
        let height = CVPixelBufferGetHeightOfPlane(buffer, 0)
        let yRow = CVPixelBufferGetBytesPerRowOfPlane(buffer, 0)
        let cRow = CVPixelBufferGetBytesPerRowOfPlane(buffer, 1)
        let yPlane = yBase.assumingMemoryBound(to: UInt8.self)
        let cPlane = cBase.assumingMemoryBound(to: UInt8.self)
        return body { u, v in
            let x = min(max(Int(u), 0), width - 1)
            let y = min(max(Int(v), 0), height - 1)
            let c = (y / 2) * cRow + (x / 2) * 2
            return YCbCr.toRGB(y: yPlane[y * yRow + x], cb: cPlane[c], cr: cPlane[c + 1])
        }
    }
}
#endif
