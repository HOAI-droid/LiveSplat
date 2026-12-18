// LiDAR depth and confidence of one frame, copied out of ARKit's buffers.

import Foundation

/// Depth in meters, row-major. 0 or non-finite = no measurement.
public struct DepthMap: Hashable, Sendable {
    public var width: Int
    public var height: Int
    public var meters: [Float]

    public init(width: Int, height: Int, meters: [Float]) {
        precondition(meters.count == width * height)
        self.width = width
        self.height = height
        self.meters = meters
    }

    public subscript(x: Int, y: Int) -> Float { meters[y * width + x] }

    /// Median of the valid depths, sampled sparsely. Used for the
    /// translational blur estimate.
    public func sparseMedian(step: Int = 4) -> Float? {
        var values: [Float] = []
        values.reserveCapacity((width / step + 1) * (height / step + 1))
        var y = 0
        while y < height {
            var x = 0
            while x < width {
                let d = self[x, y]
                if d.isFinite && d > 0 { values.append(d) }
                x += step
            }
            y += step
        }
        guard !values.isEmpty else { return nil }
        values.sort()
        return values[values.count / 2]
    }

    /// Millimeters as 16-bit values (Nerfstudio convention, scale 0.001).
    /// Invalid or out-of-range depths become 0.
    public func millimeters() -> [UInt16] {
        meters.map { d in
            guard d.isFinite, d > 0 else { return 0 }
            let mm = (d * 1000).rounded()
            return mm >= Float(UInt16.max) ? 0 : UInt16(mm)
        }
    }
}

/// ARKit confidence per depth pixel: 0 low, 1 medium, 2 high.
public struct ConfidenceMap: Hashable, Sendable {
    public var width: Int
    public var height: Int
    public var values: [UInt8]

    public init(width: Int, height: Int, values: [UInt8]) {
        precondition(values.count == width * height)
        self.width = width
        self.height = height
        self.values = values
    }

    public static let high: UInt8 = 2
}
