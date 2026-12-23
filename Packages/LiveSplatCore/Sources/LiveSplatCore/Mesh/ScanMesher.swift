// From a finished scan to a textured triangle mesh (E75):
//
//   1. depth maps from the photos' places: LiDAR where the splats agree, else the splats
//   2. fused into one surface (SurfaceVolume)
//   3. cleaned and simplified (TriangleMesh, MeshSimplifier)
//   4. textured with the photos (MeshTexturer)

import Foundation

public struct ScanMesher: Sendable {
    public struct Parameters: Sendable {
        /// Edge of a voxel (m); nil = as fine as scan and memory allow.
        public var voxel: Float?
        public var triangles = 400_000
        /// Depth maps used at most, and their width.
        public var maxViews = 160
        public var depthWidth = 640
        /// Memory for the volume.
        public var volumeBytes = 700 * 1_048_576
        /// LiDAR counts alone up to the first and not at all beyond the second
        /// difference to the splats (share of the distance).
        public var agree: (Float, Float) = (0.012, 0.03)
        /// Rounds of smoothing before simplifying.
        public var smoothing = 3
        /// Makes large flat surfaces flat; nil leaves them as measured.
        public var flatten: PlaneFlattener.Parameters? = .init()
        public var texture = MeshTexturer.Parameters()
        public init() {}
    }

    public enum Phase: String, Sendable { case depth, surface, simplify, texture }

    public struct Report: Sendable {
        public var voxel: Float = 0
        public var rawTriangles = 0
        /// Flat surfaces found and their area (m²).
        public var flat = PlaneFlattener.Report()
        public var seconds: [Phase: Double] = [:]
    }

    /// Depth of the model's surface seen by a camera.
    public typealias Depth = (RenderCamera) throws -> DepthMap

    /// A photo with the camera and exposure the training ended with.
    public struct View: Sendable {
        public var frame: ScanFrameInfo
        /// Photo = gain * color of the model.
        public var gain: SIMD3<Float>
    }

    public var parameters: Parameters
    public init(parameters: Parameters = .init()) { self.parameters = parameters }

    /// The photos of a scan with the best cameras known. Photos kept out of
    /// the training (measurements) are left out.
    public static func views(_ scan: ScanReconstructor) throws -> [View] {
        let frames = try ScanDatasetReader.frames(root: scan.scan)
        guard let state = try? TrainingState.read(from: scan.scan) else { return frames.map { View(frame: $0, gain: .one) } }
        let known = Dictionary(state.cameras.map { ($0.image, $0) }, uniquingKeysWith: { a, _ in a })
        let out = frames.compactMap { f -> View? in
            guard let camera = known[f.imagePath]?.values else { return nil }
            var f = f
            f.cameraToWorld = camera.pose
            return View(frame: f, gain: camera.gain)
        }
        return out.isEmpty ? frames.map { View(frame: $0, gain: .one) } : out
    }

    /// LiDAR is calm on surfaces but misses thin things and edges; the splats
    /// know those from the photos but are restless on plain walls.
    static func combined(_ splats: DepthMap, _ lidar: DepthMap, _ confidence: ConfidenceMap?, _ k: CameraIntrinsics, agree: (Float, Float)) -> DepthMap {
        let low = k.scaled(toWidth: lidar.width, height: lidar.height), slope = SurfaceVolume.slopes(lidar, low)
        let sx = Float(lidar.width) / Float(splats.width), sy = Float(lidar.height) / Float(splats.height)
        var out = splats
        for y in 0..<splats.height {
            for x in 0..<splats.width {
                let i = y * splats.width + x, d = splats.meters[i]
                let u = (Float(x) + 0.5) * sx, v = (Float(y) + 0.5) * sy, j = Int(v) * lidar.width + Int(u)
                let m = lidar.meters[j], s = slope[j]
                guard d > 0, m > 0, s.x > 0, (confidence?.values[j] ?? 2) >= 2 else { continue }
                let inverse = 1 / m + (u - Float(Int(u)) - 0.5) * s.y + (v - Float(Int(v)) - 0.5) * s.z
                guard inverse > 0 else { continue }
                let here = 1 / inverse, off = abs(here - d) / here
                let share = min(max((agree.1 - off) / (agree.1 - agree.0), 0), 1)
                out.meters[i] = here * share + d * (1 - share)
            }
        }
        return out
    }

    /// Steps 1 to 3. `keep` limits the mesh to the visible part of the model
    /// and `bounds` encloses it; nil if there is no surface or it was stopped.
    public func shape(_ scan: ScanReconstructor, views: [View], bounds: (min: SIMD3<Float>, max: SIMD3<Float>)? = nil, keep: (@Sendable (SIMD3<Float>) -> Bool)? = nil,
                      maxDepth: Float, depth: Depth, progress: (Phase, Double) -> Bool = { _, _ in true }) throws -> (TriangleMesh, Report)? {
        var report = Report()
        let p = parameters, step = max(1, Double(views.count) / Double(max(1, p.maxViews)))
        let used = (0..<min(views.count, p.maxViews)).map { views[Int(Double($0) * step)].frame }
        guard !used.isEmpty else { return nil }
        func size(_ f: ScanFrameInfo) -> CameraIntrinsics {
            f.intrinsics.scaled(toWidth: p.depthWidth, height: p.depthWidth * f.intrinsics.height / f.intrinsics.width)
        }
        let clock = ContinuousClock()
        var begin = clock.now

        func measured(_ f: ScanFrameInfo) throws -> DepthMap {
            var map = try depth(RenderCamera(pose: f.cameraToWorld, intrinsics: size(f), near: 0.05))
            if f.depthPath != nil, p.agree.1 > 0 {
                let (lidar, confidence) = try scan.depth(f, maxDepth: maxDepth)
                map = Self.combined(map, DepthEdgeFilter().apply(lidar, confidence: confidence).0, confidence, size(f), agree: p.agree)
            }
            for i in map.meters.indices where map.meters[i] > maxDepth { map.meters[i] = 0 }
            return map
        }
        // Voxel size: what a pixel sees at the usual distance, coarser if the memory asks for it.
        var maps: [(DepthMap, CameraIntrinsics, Pose)] = []
        for i in stride(from: 0, to: used.count, by: max(1, used.count / 24)) {
            maps.append((try measured(used[i]), size(used[i]), used[i].cameraToWorld))
            guard progress(.depth, 0) else { return nil }
        }
        // For a part of the scene, only what the photos show of that part counts.
        func pixelSizes(_ map: DepthMap, _ k: CameraIntrinsics, _ pose: Pose) -> [Float] {
            stride(from: 0, to: map.meters.count, by: 97).compactMap { i in
                let m = map.meters[i]
                guard m > 0 else { return nil }
                if let bounds {
                    let p = pose.transform(k.unproject(u: Float(i % map.width) + 0.5, v: Float(i / map.width) + 0.5, depth: m))
                    guard (0..<3).allSatisfy({ p[$0] >= bounds.min[$0] && p[$0] <= bounds.max[$0] }) else { return nil }
                }
                return m / k.fx
            }
        }
        let seen = maps.flatMap { pixelSizes($0.0, $0.1, $0.2) }.sorted()
        guard let pixel = seen.isEmpty ? nil : seen[seen.count / 2] else { return nil }
        var voxel = p.voxel ?? max(0.0015, 3 * pixel)
        while true {
            let need = SurfaceVolume.blocksNeeded(voxel: voxel, truncation: 4 * voxel, bounds: bounds, maps: maps)
            // The sample misses some places.
            if Double(need) * 1.3 * Double(SurfaceVolume.bytesPerBlock) <= Double(p.volumeBytes) || voxel > 0.1 { break }
            voxel *= 1.15
        }
        report.voxel = voxel
        maps = []

        var volume = SurfaceVolume(voxel: voxel, truncation: 4 * voxel, bounds: bounds)
        for (n, f) in used.enumerated() {
            guard progress(.depth, Double(n) / Double(used.count)) else { return nil }
            try drainingPool { volume.add(try measured(f), intrinsics: size(f), cameraToWorld: f.cameraToWorld) }
        }
        report.seconds[.depth] = elapsed(begin.duration(to: clock.now))
        begin = clock.now
        guard progress(.surface, 0) else { return nil }
        var mesh = volume.mesh()
        volume = SurfaceVolume(voxel: voxel, truncation: voxel) // frees the memory
        if let keep {
            let inside = mesh.positions.map(keep)
            mesh = mesh.filtered { t in let f = mesh.triangles[t]; return inside[Int(f.x)] && inside[Int(f.y)] && inside[Int(f.z)] }
        }
        report.rawTriangles = mesh.triangles.count
        mesh = mesh.withoutCrumbs(area: 400 * voxel * voxel).closingHoles(upTo: 40 * voxel).smoothed(rounds: p.smoothing)
        if let flatten = p.flatten { (mesh, report.flat) = PlaneFlattener(parameters: flatten).flatten(mesh) }
        report.seconds[.surface] = elapsed(begin.duration(to: clock.now))
        guard !mesh.triangles.isEmpty, progress(.simplify, 0) else { return nil }
        begin = clock.now
        var go = true
        let simplifier = MeshSimplifier(tolerance: voxel / 8, maxEdge: 16 * voxel, target: p.triangles)
        mesh = simplifier.simplify(mesh) { f in
            go = progress(.simplify, f)
            return go
        }
        report.seconds[.simplify] = elapsed(begin.duration(to: clock.now))
        return go ? (mesh, report) : nil
    }
}
