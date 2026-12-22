// Scan coverage (E65): which surfaces have been photographed often enough and
// from different directions. Shown as dots over the camera image during the
// scan, amber until a spot is good for sharp splats, then green. Replaces the
// live splats, whose quality was limited by ARKit's drift anyway.
//
// Platform independent; about 25,000 cells for a room at 6 cm.

import Foundation

public struct CoverageMap: Sendable {
    public struct Parameters: Sendable {
        public var cellSize: Float = 0.06
        /// Keyframes that must have seen a spot, and the widest angle between their views.
        public var minViews = 4
        public var minAngleDegrees: Float = 12
        /// Every n-th depth pixel in x and y.
        public var stride = 2
        public var maxCells = 60_000
        public init() {}
    }

    private struct Cell: Sendable {
        var position: SIMD3<Float>
        /// Direction to the first camera, and the smallest cosine to any later one.
        var first: SIMD3<Float>
        var cosine: Float = 1
        var views = 0
    }

    public let parameters: Parameters
    private var cells: [Cell] = []
    private var index: [SIMD3<Int32>: Int32] = [:]
    private let minCosine: Float

    public init(parameters: Parameters = .init()) {
        self.parameters = parameters
        minCosine = cos(parameters.minAngleDegrees * .pi / 180)
    }

    /// Parameters for a scan mode: components are small and need finer cells.
    public static func parameters(for mode: ScanMode) -> Parameters {
        var p = Parameters()
        if mode == .component { p.cellSize = 0.025 }
        return p
    }

    public var count: Int { cells.count }
    public private(set) var covered = 0
    /// Share of the seen surface that is good (0...1).
    public var share: Float { cells.isEmpty ? 0 : Float(covered) / Float(cells.count) }

    /// Adds the high-confidence depth of one keyframe. Known cells are
    /// projected into it, so whether they count does not depend on how the
    /// depth samples fall; surface without a cell nearby gets new ones.
    public mutating func add(depth: DepthMap, confidence: ConfidenceMap?, intrinsics: CameraIntrinsics, cameraToWorld: Pose, maxDepth: Float) {
        let k = intrinsics.scaled(toWidth: depth.width, height: depth.height), step = max(1, parameters.stride)
        let eye = cameraToWorld.translation, worldToCamera = cameraToWorld.inverse
        func measured(_ x: Int, _ y: Int) -> Float? {
            let d = depth[x, y]
            guard d.isFinite, d > 0, d <= maxDepth else { return nil }
            if let confidence, confidence.values[y * depth.width + x] < ConfidenceMap.high { return nil }
            return d
        }
        for i in cells.indices {
            let q = worldToCamera.transform(cells[i].position), z = -q.z
            guard z > 0.05 else { continue }
            let u = k.cx + k.fx * q.x / z, v = k.cy - k.fy * q.y / z
            guard u >= 0, v >= 0, u < Float(depth.width), v < Float(depth.height), let d = measured(Int(u), Int(v)),
                  abs(d - z) < 0.5 * parameters.cellSize + 0.03 * z else { continue }
            let before = isGood(cells[i])
            cells[i].views += 1
            cells[i].cosine = min(cells[i].cosine, dot(cells[i].first, normalize(eye - cells[i].position)))
            if !before, isGood(cells[i]) { covered += 1 }
        }
        for y in Swift.stride(from: step / 2, to: depth.height, by: step) {
            for x in Swift.stride(from: step / 2, to: depth.width, by: step) {
                guard cells.count < parameters.maxCells else { return }
                guard let d = measured(x, y) else { continue }
                let p = cameraToWorld.transform(k.unproject(u: Float(x) + 0.5, v: Float(y) + 0.5, depth: d))
                let key = SIMD3<Int32>((p / parameters.cellSize).rounded(.down))
                guard index[key] == nil, !hasNeighbor(p, key) else { continue }
                index[key] = Int32(cells.count)
                cells.append(Cell(position: p, first: normalize(eye - p), views: 1))
            }
        }
    }

    /// Sensor noise around a cell border must not open a second layer of cells.
    private func hasNeighbor(_ p: SIMD3<Float>, _ key: SIMD3<Int32>) -> Bool {
        let near = 0.7 * parameters.cellSize
        for z in Int32(-1)...1 {
            for y in Int32(-1)...1 {
                for x in Int32(-1)...1 {
                    if let i = index[key &+ SIMD3(x, y, z)], length(cells[Int(i)].position - p) < near { return true }
                }
            }
        }
        return false
    }

    private func isGood(_ c: Cell) -> Bool { c.views >= parameters.minViews && c.cosine <= minCosine }

    public static let goodColor = SIMD3<Float>(0.19, 0.82, 0.35)
    public static let openColor = SIMD3<Float>(1, 0.62, 0.04)

    /// Dots for the overlay: small round splats, green where covered.
    public var dots: GaussianCloud {
        var cloud = GaussianCloud(count: cells.count, shDegree: 0)
        let radius = log(parameters.cellSize * 0.14), opacity = GaussianCloud.logit(0.9)
        for (i, c) in cells.enumerated() {
            let good = isGood(c), color = ((good ? Self.goodColor : Self.openColor) - 0.5) / GaussianCloud.shC0
            for a in 0..<3 {
                cloud.positions[i * 3 + a] = c.position[a]
                cloud.logScales[i * 3 + a] = radius
                cloud.shDC[i * 3 + a] = color[a]
            }
            cloud.logitOpacities[i] = opacity
        }
        return cloud
    }
}
