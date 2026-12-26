// Work that needs only one photo at a time, done while the scan still runs
// (E96): where people are, and the features for the pose alignment. What is
// not done when the scan ends, the reconstruction does itself.
//
// One photo at a time with low priority, and none at all while the phone is
// hot: camera image and tracking come first. The results stay in memory; if
// the app ends in between, nothing is lost but time.

import Foundation

public final class ScanPreparation: @unchecked Sendable {
    /// Photos after which the size of the feature squares is settled.
    static let patchAfter = 8
    /// How much it may differ from the size the finished scan would choose. The
    /// first photos are up to 1.4 times off on real scans, and the alignment is
    /// as good with half as with 1.7 times the size.
    static let patchTolerance: Float = 1.6
    /// Room for features, about 240 KB per photo.
    static let budget = 160 << 20

    public let scan: URL
    private let detector: PersonDetector?
    private let maker: ScanReconstructor
    private let rest: @Sendable () -> Bool
    private let queue = DispatchQueue(label: "livesplat.preparation", qos: .utility)

    /// What is known about one photo.
    struct Photo: Sendable {
        /// Mask as it is stored, nil if nobody is in the photo; only if people were looked for.
        var mask: Data?
        var searched: Bool
        var features: PreparedFeatures?
    }

    private let lock = NSLock()
    private var photos: [String: Photo] = [:]
    private var stopped = false
    // Confined to the queue.
    private var waiting: [ScanFrameInfo] = []
    private var depths: [Float] = []
    private var patch: Float?
    private var used = 0

    /// - Parameters:
    ///   - detector: nil if people are to stay in the model.
    ///   - rest: true while the phone should not do anything extra.
    public init(scan: URL, detector: PersonDetector?, loadImage: ScanReconstructor.ImageLoader? = nil,
                rest: @escaping @Sendable () -> Bool = { BackgroundTraining.shouldRest }) {
        self.scan = scan
        self.detector = detector
        self.rest = rest
        maker = ScanReconstructor(scan: scan, loadImage: loadImage)
    }

    /// A photo whose files are written.
    public func add(_ frame: ScanFrameInfo) {
        queue.async { [self] in
            waiting.append(frame)
            while !waiting.isEmpty, !isStopped, !rest() {
                let next = waiting.removeFirst()
                drainingPool { prepare(next) }
            }
        }
    }

    /// The scan is over: waits for the photo at hand and leaves the others.
    public func stop() {
        lock.withLock { stopped = true }
        queue.sync { waiting = [] }
    }

    private var isStopped: Bool { lock.withLock { stopped } }

    private func prepare(_ frame: ScanFrameInfo) {
        // What fails here is tried again, and reported, by the reconstruction.
        guard let photo = try? maker.image(frame, width: 960), let lidar = try? maker.depth(frame, maxDepth: .infinity) else { return }
        var out = Photo(mask: nil, searched: false), depth = lidar.0
        if let detector {
            do {
                if let found = try maker.people(in: frame, photo: photo, depth: depth, detector: detector) {
                    out.mask = found.png
                    depth = found.removed(from: depth)
                }
                out.searched = true
            } catch { return }
        }
        lock.withLock { photos[frame.imagePath] = out }

        let settings = maker.parameters.aligner
        if patch == nil {
            if let d = depth.sparseMedian() { depths.append(d) }
            // The first photos wait until it is known how far away things are here.
            guard depths.count >= Self.patchAfter else { return late.append(frame) }
            depths.sort()
            patch = settings.patch(depth: depths[depths.count / 2])
            let early = late
            late = []
            for f in early where !isStopped {
                guard let photo = try? maker.image(f, width: 960), var lidar = try? maker.depth(f, maxDepth: .infinity) else { continue }
                if let png = lock.withLock({ photos[f.imagePath]?.mask }), let mask = try? PersonMask(png: png) { lidar.0 = mask.removed(from: lidar.0) }
                extract(f, photo, lidar.0, lidar.1, settings)
            }
        }
        extract(frame, photo, depth, lidar.1, settings)
    }

    private var late: [ScanFrameInfo] = []

    private func extract(_ f: ScanFrameInfo, _ photo: ColorImage, _ depth: DepthMap, _ confidence: ConfidenceMap?, _ settings: SceneAligner.Parameters) {
        guard let patch, used < Self.budget else { return }
        let frame = AlignmentFrame(luma: photo.luma, depth: depth, confidence: confidence,
                                   intrinsics: f.intrinsics.scaled(toWidth: photo.width, height: photo.height), cameraToWorld: f.cameraToWorld)
        let found = PreparedFeatures(settings.extractor(patch: patch).extract(frame, pyramid: ImagePyramid(frame.luma)), patch: patch, pose: f.cameraToWorld)
        used += found.bytes
        lock.withLock { photos[f.imagePath]?.features = found }
    }

    // MARK: Results

    /// Number of photos in which people were looked for, and with features.
    public var counts: (people: Int, features: Int) {
        lock.withLock { (photos.values.count { $0.searched }, photos.values.count { $0.features != nil }) }
    }

    /// The mask file for a photo, `.some(nil)` if nobody is in it, nil if not known.
    func mask(_ f: ScanFrameInfo) -> Data?? {
        lock.withLock { photos[f.imagePath].flatMap { $0.searched ? .some($0.mask) : nil } }
    }

    /// Features of a photo if they were made from the same depth: with the same people left out.
    func features(_ f: ScanFrameInfo) -> PreparedFeatures? {
        lock.withLock { photos[f.imagePath].flatMap { ($0.mask != nil) == (f.maskPath != nil) ? $0.features : nil } }
    }

    // MARK: From the scan to the reconstruction

    private static let shelf = Shelf()
    private final class Shelf: @unchecked Sendable {
        let lock = NSLock()
        var last: ScanPreparation?
    }

    /// Keeps the preparation of the scan being recorded until it is computed.
    /// The one before is not needed any more and ends; nil if nothing will be computed.
    public static func keep(_ preparation: ScanPreparation?) {
        let old = shelf.lock.withLock { () -> ScanPreparation? in
            defer { shelf.last = preparation }
            return shelf.last
        }
        if let old, old !== preparation { old.lock.withLock { old.stopped = true } }
    }

    /// The one kept if it belongs to this scan; it is gone from here afterwards either way.
    public static func take(for scan: URL) -> ScanPreparation? {
        let last = shelf.lock.withLock { () -> ScanPreparation? in
            defer { shelf.last = nil }
            return shelf.last
        }
        return last?.scan.standardizedFileURL.path == scan.standardizedFileURL.path ? last : nil
    }
}

/// Features found beforehand, with descriptors in a byte per value.
public struct PreparedFeatures: Sendable {
    var patch: Float
    var pose: Pose
    private var features: [Feature]
    private var descriptors: [UInt8]
    private var intrinsics: CameraIntrinsics

    /// Values are at most about 0.4 after the clipping.
    private static let scale: Float = 510

    init(_ f: FrameFeatures, patch: Float, pose: Pose) {
        self.patch = patch
        self.pose = pose
        features = f.features
        intrinsics = f.intrinsics
        descriptors = f.descriptors.map { UInt8(min($0 * Self.scale + 0.5, 255)) }
    }

    var bytes: Int { features.count * MemoryLayout<Feature>.stride + descriptors.count }

    var frame: FrameFeatures {
        FrameFeatures(features: features, descriptors: descriptors.map { Float($0) / Self.scale }, intrinsics: intrinsics)
    }

    /// Descriptors have axes fixed in the world; a camera turned since then saw others.
    func fits(patch: Float, pose: Pose) -> Bool {
        guard patch == self.patch else { return false }
        let a = self.pose, b = pose
        let trace = (a.c0 * b.c0).sum() + (a.c1 * b.c1).sum() + (a.c2 * b.c2).sum()
        return trace > 2.999 // 1.8 degrees
    }
}
