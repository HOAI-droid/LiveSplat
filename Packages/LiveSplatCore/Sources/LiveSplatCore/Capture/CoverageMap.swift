// Scan coverage (E65, E78): which surfaces have been photographed often enough,
// from different directions, and close and still enough for fine detail. Shown
// as dots over the camera image during the scan:
//
//   orange  needs more photos or another direction
//   yellow  enough of them, but all from too far away or blurred
//   green   good
//
// What a photo can show is the size of a training pixel on the surface, made
// wider by its motion blur. Platform independent; 30,000 to 140,000 cells for a room.

import Foundation

public struct CoverageMap: Sendable {
    public struct Parameters: Sendable {
        public var cellSize: Float = 0.03
        /// Keyframes that must have seen a spot, and the widest angle between their views.
        public var minViews = 4
        public var minAngleDegrees: Float = 12
        /// Every n-th depth pixel in x and y.
        public var stride = 2
        /// Beyond this many the cells get coarser, so later areas still get dots.
        public var maxCells = 150_000
        /// Coarsest detail (m) that counts as sharp; two photos must reach it.
        public var detail: Float = 0.004
        /// Width of the photos in training; decides how large a pixel is.
        public var trainingWidth = ScanImage.workingWidth(for: .room)
        public init() {}
    }

    public enum State: Int, CaseIterable, Sendable {
        case open, coarse, good
    }

    private struct Cell: Sendable {
        var position: SIMD3<Float>
        /// Direction to the first camera, and the smallest cosine to any later one.
        var first: SIMD3<Float>
        var cosine: Float = 1
        var views = 0
        /// Finest detail (m) in any photo, and in a second one.
        var finest = SIMD2<Float>(repeating: .infinity)

        mutating func see(_ detail: Float) {
            if detail < finest.x { finest = SIMD2(detail, finest.x) } else if detail < finest.y { finest.y = detail }
        }
    }

    /// `cellSize` grows when there are too many cells.
    public private(set) var parameters: Parameters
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
        p.trainingWidth = ScanImage.workingWidth(for: mode)
        switch mode {
        case .component: (p.cellSize, p.detail) = (0.012, 0.0008)
        case .room: break
        case .facade: (p.cellSize, p.detail) = (0.05, 0.008)
        }
        return p
    }

    public var count: Int { cells.count }
    public private(set) var covered = 0
    /// Share of the seen surface that is good (0...1).
    public var share: Float { cells.isEmpty ? 0 : Float(covered) / Float(cells.count) }

    /// Adds the high-confidence depth of one keyframe. Known cells are
    /// projected into it, so whether they count does not depend on how the
    /// depth samples fall; surface without a cell nearby gets new ones.
    /// `blurPixels`: motion blur in pixels of the photo (`intrinsics`).
    public mutating func add(depth: DepthMap, confidence: ConfidenceMap?, intrinsics: CameraIntrinsics, cameraToWorld: Pose, maxDepth: Float,
                             blurPixels: Float = 0) {
        let perMeter = Self.detail(intrinsics, blurPixels: blurPixels, trainingWidth: parameters.trainingWidth)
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
            let before = state(cells[i]) == .good
            cells[i].views += 1
            cells[i].see(z * perMeter)
            cells[i].cosine = min(cells[i].cosine, dot(cells[i].first, normalize(eye - cells[i].position)))
            if !before, state(cells[i]) == .good { covered += 1 }
        }
        for y in Swift.stride(from: step / 2, to: depth.height, by: step) {
            for x in Swift.stride(from: step / 2, to: depth.width, by: step) {
                guard let d = measured(x, y) else { continue }
                if cells.count >= parameters.maxCells { coarsen() }
                let p = cameraToWorld.transform(k.unproject(u: Float(x) + 0.5, v: Float(y) + 0.5, depth: d))
                let key = SIMD3<Int32>((p / parameters.cellSize).rounded(.down))
                guard index[key] == nil, !hasNeighbor(p, key) else { continue }
                index[key] = Int32(cells.count)
                cells.append(Cell(position: p, first: normalize(eye - p), views: 1, finest: SIMD2(d * perMeter, .infinity)))
            }
        }
    }

    /// Finest detail a photo shows per meter of distance: a training pixel and
    /// the streak of its blur add like their variances.
    public static func detail(_ k: CameraIntrinsics, blurPixels: Float, trainingWidth: Int) -> Float {
        let training = Float(min(trainingWidth, k.width)) / Float(max(1, k.width)), blur = blurPixels * training
        return (1 + blur * blur).squareRoot() / (k.fx * training)
    }

    /// Merges the cells into ones half as wide again; of those that fall together the best stays.
    private mutating func coarsen() {
        parameters.cellSize *= 1.5
        let old = cells
        cells = []
        index = [:]
        for c in old {
            let key = SIMD3<Int32>((c.position / parameters.cellSize).rounded(.down))
            if let i = index[key].map(Int.init) {
                let a = (state(c).rawValue, c.views), b = (state(cells[i]).rawValue, cells[i].views)
                if a > b { cells[i] = c }
            } else {
                index[key] = Int32(cells.count)
                cells.append(c)
            }
        }
        covered = cells.reduce(0) { $0 + (state($1) == .good ? 1 : 0) }
    }

    /// State of the surface at a point; nil where no cell is near.
    public func state(at p: SIMD3<Float>) -> State? { cell(at: p).map(state) }

    /// Finest detail (m) that two photos show at a point.
    public func detail(at p: SIMD3<Float>) -> Float? { cell(at: p)?.finest.y }

    private func cell(at p: SIMD3<Float>) -> Cell? {
        let key = SIMD3<Int32>((p / parameters.cellSize).rounded(.down))
        var best: (distance: Float, cell: Int)?
        for z in Int32(-1)...1 { for y in Int32(-1)...1 { for x in Int32(-1)...1 {
            guard let i = index[key &+ SIMD3(x, y, z)].map(Int.init) else { continue }
            let l = length(cells[i].position - p)
            if l < best?.distance ?? 1.5 * parameters.cellSize { best = (l, i) }
        } } }
        return best.map { cells[$0.cell] }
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

    private func state(_ c: Cell) -> State {
        c.views < parameters.minViews || c.cosine > minCosine ? .open : c.finest.y > parameters.detail ? .coarse : .good
    }

    public static func color(_ s: State) -> SIMD3<Float> {
        switch s {
        case .open: SIMD3(1, 0.38, 0.08)
        case .coarse: SIMD3(1, 0.88, 0.12)
        case .good: SIMD3(0.19, 0.82, 0.35)
        }
    }

    /// Dots for the overlay: small round splats in the color of their state.
    public var dots: GaussianCloud {
        var cloud = GaussianCloud(count: cells.count, shDegree: 0)
        let radius = log(parameters.cellSize * 0.16), opacity = GaussianCloud.logit(0.9)
        for (i, c) in cells.enumerated() {
            let color = (Self.color(state(c)) - 0.5) / GaussianCloud.shC0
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
