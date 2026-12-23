// Finds the place of an earlier scan again (E84), so that new photos continue
// it in its own coordinates: the same surface spots in a new camera image and
// in the earlier keyframes give the way from the new session to the old one.
//
// ARKit's saved world maps would do this too, but only for scans that were
// recorded with one, and nobody could check them without a device. This works
// with every scan that has photos and depth.
//
// Both worlds are level (ARKit aligns them with gravity), so what is unknown
// is a turn about the vertical and a shift.
//
// Platform independent, tested under Linux.

import Foundation

public struct PlaceFinder: Sendable {
    public struct Parameters: Sendable {
        /// Earlier keyframes to compare with, spread over the scan.
        public var maxKeyframes = 60
        public var maxFeatures = 500
        /// Turns tried for spots on floors and tables.
        public var turns = 12
        /// Spots that must agree in one image.
        public var minInliers = 18
        /// Largest difference between the two verticals (degrees).
        public var maxTilt: Float = 4
        public init() {}
    }

    /// Width of the images to compare.
    public static let width = 640

    /// One image's answer: new world to old world.
    public struct Estimate: Sendable {
        public var pose: Pose
        public var inliers: Int
        /// Middle of the agreeing spots in the old world.
        public var center: SIMD3<Float>
    }

    private struct Known: Sendable {
        var features: FrameFeatures
        var pose: Pose
    }

    public var parameters: Parameters
    private var extractor = FeatureExtractor()
    private var aligner = SceneAligner()
    private var known: [Known] = []
    public var keyframes: Int { known.count }

    /// `frame(i)` loads one keyframe of the earlier scan with its corrected pose.
    public init(count: Int, parameters p: Parameters = .init(), frame: @escaping @Sendable (Int) throws -> AlignmentFrame) throws {
        parameters = p
        let used = Array(Set((0..<min(count, p.maxKeyframes)).map { $0 * count / min(count, p.maxKeyframes) })).sorted()
        let depths = used.isEmpty ? [] : try [used.count / 6, used.count / 2, used.count * 5 / 6].compactMap { try frame(used[$0]).depth.sparseMedian() }.sorted()
        let a = SceneAligner.Parameters()
        extractor.maxFeatures = p.maxFeatures
        extractor.patchMeters = min(max((depths.isEmpty ? 1.5 : depths[depths.count / 2]) * a.patchShare, a.patchLimits.0), a.patchLimits.1)
        aligner.parameters.minInliers = p.minInliers
        let ex = extractor
        known = try parallelMap(used.count) { i in
            Result { () throws -> Known in
                let f = try frame(used[i])
                return Known(features: ex.extract(f, pyramid: ImagePyramid(f.luma)), pose: f.cameraToWorld)
            }
        }.map { try $0.get() }
    }

    /// Where the new world lies in the old one, judged from one image; nil if
    /// the image shows nothing known.
    public func locate(_ frame: AlignmentFrame) -> Estimate? {
        let pyramid = ImagePyramid(frame.luma), pose = frame.cameraToWorld
        let features = extractor.extract(frame, pyramid: pyramid)
        guard features.features.count >= parameters.minInliers else { return nil }
        let level = features.features.filter { abs(pose.rotate($0.normal).y) >= 0.8 }.count
        let angles = (0..<parameters.turns).map { Float($0) * 2 * .pi / Float(parameters.turns) }
        let turned = parallelMap(angles.count) { i in
            level > 0 ? extractor.turned(features, pyramid: pyramid, pose: pose, angle: angles[i]) : features
        }
        let k = known, a = aligner, n = angles.count
        let found = parallelMap(k.count * n) { job -> (matches: [(Int, Int)], keyframe: Int) in
            let keyframe = job / n, turn = Pose.exp(rotation: [0, angles[job % n], 0], translation: .zero)
            return (a.match(turned[job % n], turn * pose, k[keyframe].features, k[keyframe].pose, gate: .infinity), keyframe)
        }
        // The best keyframe leads; others that say the same add their spots.
        let order = found.filter { !$0.matches.isEmpty }.sorted { $0.matches.count > $1.matches.count }
        func spots(_ x: (matches: [(Int, Int)], keyframe: Int)) -> ([SIMD3<Float>], [SIMD3<Float>]) {
            (x.matches.map { pose.transform(features.features[$0.0].point) },
             x.matches.map { k[x.keyframe].pose.transform(k[x.keyframe].features.features[$0.1].point) })
        }
        guard let first = order.first else { return nil }
        var (new, old) = spots(first)
        guard let raw = SceneAligner.rigid(new, old), Self.tilt(raw) <= parameters.maxTilt, var best = Self.level(new, old) else { return nil }
        for other in order.dropFirst().prefix(8) {
            let (n2, o2) = spots(other)
            let errors = zip(n2, o2).map { length(best.transform($0) - $1) }.sorted()
            guard errors[errors.count / 2] < 0.08 else { continue }
            new += n2
            old += o2
            best = Self.level(new, old) ?? best
        }
        return Estimate(pose: best, inliers: new.count, center: old.reduce(.zero, +) / Float(old.count))
    }

    /// Degrees between the vertical and where it is moved to.
    private static func tilt(_ t: Pose) -> Float {
        acos(min(1, max(-1, t.rotate([0, 1, 0]).y))) * 180 / .pi
    }

    /// Least-squares turn about the vertical and shift, b = T a.
    static func level(_ a: [SIMD3<Float>], _ b: [SIMD3<Float>]) -> Pose? {
        guard a.count >= 3 else { return nil }
        let ca = a.reduce(.zero, +) / Float(a.count), cb = b.reduce(.zero, +) / Float(b.count)
        var s: Float = 0, c: Float = 0
        for (p, q) in zip(a, b) {
            let x = p - ca, y = q - cb
            c += x.x * y.x + x.z * y.z
            s += x.z * y.x - x.x * y.z
        }
        guard s * s + c * c > 1e-12 else { return nil }
        var t = Pose.exp(rotation: [0, atan2(s, c), 0], translation: .zero)
        t.translation = cb - t.rotate(ca)
        return t
    }
}

extension GrayImage {
    /// Averages `step` x `step` pixels of a camera's luma plane.
    init(luma: UnsafeBufferPointer<UInt8>, width: Int, height: Int, bytesPerRow: Int, step: Int) {
        let w = width / step, h = height / step, scale = 1 / Float(255 * step * step)
        var values = [Float](repeating: 0, count: w * h)
        for y in 0..<h {
            for x in 0..<w {
                var sum = 0
                for j in 0..<step {
                    let row = (y * step + j) * bytesPerRow + x * step
                    for i in 0..<step { sum += Int(luma[row + i]) }
                }
                values[y * w + x] = Float(sum) * scale
            }
        }
        self.init(width: w, height: h, values: values)
    }
}

/// Accepts a place only when several images agree on it: one image can be
/// fooled by things that look alike.
public struct PlaceVote: Sendable {
    public private(set) var estimates: [PlaceFinder.Estimate] = []
    /// Images that must agree, and how closely (m, at the spots seen).
    public var needed = 3
    public var tolerance: Float = 0.08

    public init() {}

    /// The place once it is certain.
    public mutating func add(_ e: PlaceFinder.Estimate) -> Pose? {
        estimates.append(e)
        if estimates.count > 12 { estimates.removeFirst() }
        let agreeing = estimates.filter { other in
            [e.center, other.center].allSatisfy { length(e.pose.transform(other.pose.inverse.transform($0)) - $0) < tolerance }
        }
        guard agreeing.count >= needed else { return nil }
        // Mean turn and shift, weighted by the number of spots.
        let total = Float(agreeing.reduce(0) { $0 + $1.inliers })
        let center = agreeing.reduce(SIMD3<Float>.zero) { $0 + $1.center * Float($1.inliers) } / total
        let start = e.pose.inverse.transform(center)
        var s: Float = 0, c: Float = 0, shifted = SIMD3<Float>.zero
        for a in agreeing {
            let w = Float(a.inliers), x = a.pose.rotate([0, 0, 1])
            s += w * x.x
            c += w * x.z
            shifted += w * a.pose.transform(start)
        }
        var t = Pose.exp(rotation: [0, atan2(s, c), 0], translation: .zero)
        t.translation = shifted / total - t.rotate(start)
        return t
    }
}
