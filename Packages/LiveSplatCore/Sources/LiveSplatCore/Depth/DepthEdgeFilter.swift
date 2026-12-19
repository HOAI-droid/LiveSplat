// Removes LiDAR samples at depth edges before upsampling (E59). The sensor
// footprint and ARKit's smoothing mix foreground and background at
// silhouettes: such "flying pixels" lie between the two surfaces and turn
// into disks floating in the air (flakes along edges). Two rules, both on the
// 3 x 3 neighbourhood of a source pixel:
//   - flying: the neighbourhood spans a depth jump and the pixel is neither
//     near its nearest nor its farthest depth;
//   - uncertain edge (off by default): the neighbourhood spans a jump and
//     the pixel is below `minEdgeConfidence`.
// Removed samples become 0 (no depth). The gap is one or two LiDAR pixels
// wide; other keyframes see the edge from other angles and fill it.

public struct DepthEdgeFilter: Hashable, Sendable {
    public struct Parameters: Hashable, Sendable {
        /// A neighbourhood spans a jump when max - min exceeds this part of min plus `jumpAbsolute`.
        public var jumpRelative: Float = 0.05
        public var jumpAbsolute: Float = 0.03
        /// A pixel is flying when it is more than this share of the jump away from both ends.
        public var flyingShare: Float = 0.1
        /// At a jump, keep only samples of at least this confidence (2 = high).
        /// Off by default: on simulated edges it removed more depth without
        /// fewer floaters (E59); to be checked with real ARKit confidence.
        public var minEdgeConfidence: UInt8 = 0

        public init() {}
    }

    public struct Report: Hashable, Sendable {
        public var flying = 0
        public var uncertain = 0
        public var removed: Int { flying + uncertain }
    }

    public var parameters: Parameters

    public init(parameters: Parameters = Parameters()) {
        self.parameters = parameters
    }

    public func apply(_ depth: DepthMap, confidence: ConfidenceMap?) -> (DepthMap, Report) {
        let w = depth.width, h = depth.height
        let src = depth.meters
        var out = src
        var report = Report()
        let p = parameters
        let conf = confidence.flatMap { $0.width == w && $0.height == h ? $0.values : nil }
        for y in 0..<h {
            for x in 0..<w {
                let d = src[y * w + x]
                guard d > 0 else { continue }
                var lo = Float.infinity, hi: Float = 0
                for ny in max(0, y - 1)...min(h - 1, y + 1) {
                    for nx in max(0, x - 1)...min(w - 1, x + 1) {
                        let v = src[ny * w + nx]
                        guard v > 0 else { continue }
                        lo = min(lo, v)
                        hi = max(hi, v)
                    }
                }
                let jump = hi - lo
                guard jump > p.jumpRelative * lo + p.jumpAbsolute else { continue }
                if d - lo > p.flyingShare * jump, hi - d > p.flyingShare * jump {
                    out[y * w + x] = 0
                    report.flying += 1
                } else if let conf, conf[y * w + x] < p.minEdgeConfidence {
                    out[y * w + x] = 0
                    report.uncertain += 1
                }
            }
        }
        return (DepthMap(width: w, height: h, meters: out), report)
    }
}
