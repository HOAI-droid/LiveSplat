// What a finished computation leaves behind so that more training can start
// from it instead of from scratch (E66).
//
// The splats themselves are in the result file. Missing there: the scales
// before DetailLimit widened them, the cameras and exposures the training
// ended with, and how far the schedule had come. That is 12 bytes per splat
// plus little per keyframe.

import Foundation

public struct TrainingState: Codable, Sendable {
    public struct Camera: Codable, Sendable {
        /// Image path in the dataset; keyframes held out of the training stay out.
        public var image: String
        /// Camera to world, 4 x 4, column-major.
        public var pose: [Float]
        /// Exposure: photo = gain * rendered.
        public var gain: [Float]
    }

    public var version = 1
    public var cameras: [Camera]
    /// Log scales before the detail limit, 3 little-endian floats per splat.
    public var logScales: Data
    /// Ties the state to its result file.
    public var fingerprint: UInt64
    /// Position in the training schedule (0...1) the run came to.
    public var reached: Double
    /// Training so far, all runs together.
    public var steps: Int
    public var seconds: Double

    public static let file = "training_state.plist"

    public init(cameras: [Camera], logScales: [Float], result: GaussianCloud, reached: Double, steps: Int, seconds: Double) {
        self.cameras = cameras
        self.logScales = logScales.withUnsafeBytes { Data($0) }
        fingerprint = Self.fingerprint(result)
        self.reached = reached
        self.steps = steps
        self.seconds = seconds
    }

    public func write(to scan: URL) throws {
        let encoder = PropertyListEncoder()
        encoder.outputFormat = .binary
        try encoder.encode(self).write(to: scan.appendingPathComponent(Self.file), options: .atomic)
    }

    public static func read(from scan: URL) throws -> TrainingState {
        try PropertyListDecoder().decode(TrainingState.self, from: Data(contentsOf: scan.appendingPathComponent(file)))
    }

    /// The splats as the training left them, or nil if `result` is not the
    /// file this state was written with.
    public func restore(_ result: GaussianCloud) -> GaussianCloud? {
        guard logScales.count == result.count * 12, Self.fingerprint(result) == fingerprint else { return nil }
        var cloud = result
        cloud.logScales = [Float](unsafeUninitializedCapacity: result.count * 3) { buffer, n in
            n = logScales.copyBytes(to: UnsafeMutableRawBufferPointer(buffer)) / 4
        }
        return cloud
    }

    /// FNV-1a over count and positions, which survive writing and reading unchanged.
    static func fingerprint(_ cloud: GaussianCloud) -> UInt64 {
        var h: UInt64 = 0xcbf2_9ce4_8422_2325
        func add(_ v: UInt64) { h = (h ^ v) &* 0x100_0000_01b3 }
        add(UInt64(cloud.count))
        for p in cloud.positions { add(UInt64(p.bitPattern)) }
        return h
    }
}

extension TrainingState.Camera {
    init(image: String, pose: Pose, gain: SIMD3<Float>) {
        self.image = image
        self.pose = [pose.c0, pose.c1, pose.c2, pose.c3].flatMap { [$0.x, $0.y, $0.z, $0.w] }
        self.gain = [gain.x, gain.y, gain.z]
    }

    var values: (pose: Pose, gain: SIMD3<Float>)? {
        guard pose.count == 16, gain.count == 3, pose.allSatisfy(\.isFinite), gain.allSatisfy({ $0.isFinite && $0 > 0 }) else { return nil }
        func column(_ i: Int) -> SIMD4<Float> { SIMD4(pose[i * 4], pose[i * 4 + 1], pose[i * 4 + 2], pose[i * 4 + 3]) }
        return (Pose(c0: column(0), c1: column(1), c2: column(2), c3: column(3)), SIMD3(gain[0], gain[1], gain[2]))
    }
}
