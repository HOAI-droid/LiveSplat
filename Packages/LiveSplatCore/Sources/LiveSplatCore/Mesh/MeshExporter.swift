// The whole way from a trained scan to a mesh file (E75), as the app and the
// bench use it.

import Foundation

public struct MeshExportOptions: Equatable, Sendable {
    public enum Detail: String, CaseIterable, Codable, Sendable {
        /// For phones, AR and the web.
        case light
        /// For Blender, renderings and CAD references.
        case fine
        /// As much as the scan holds; large files.
        case maximum

        public var triangles: Int {
            switch self {
            case .light: 100_000
            case .fine: 400_000
            case .maximum: 1_000_000
            }
        }
        public var textureSize: Int { self == .light ? 4096 : 8192 }
        public var texturePages: Int { self == .maximum ? 2 : 1 }
    }

    public var format = MeshFormat.glb
    public var detail = Detail.fine
    /// Large flat surfaces without dents (E76).
    public var flatten = true
    /// Floor on Y = 0, walls parallel to the axes.
    public var align = true
    /// Clip box and cuts of the viewer, in coordinates of the scan.
    public var clip: ClipBox?
    public var cuts: [SplatCut] = []
    /// Correction from the reference measure.
    public var scale: Float = 1
    /// As in `SplatExportOptions`, in coordinates of the scan.
    public var wallNormal: SIMD3<Float>?
    public var planes: [ScanPlane] = []
    public init() {}

    public func keeps(_ p: SIMD3<Float>) -> Bool { clip?.contains(p) ?? true && cuts.allSatisfy { $0.keeps(p) } }
}

public enum MeshExporter {
    public struct Result: Sendable {
        public var url: URL
        public var bytes: Int
        public var triangles: Int
        /// Voxel and texture pixel (m).
        public var voxel: Float
        public var pixel: Float?
        /// Share of the surface no photo shows.
        public var unseen: Float
        public var alignment: SceneAlignment
    }

    public enum Failure: Error { case noSurface }

    /// Share of the whole work that is done once a phase is done.
    private static func overall(_ phase: ScanMesher.Phase, _ f: Double, textured: Bool) -> Double {
        let (start, end): (Double, Double) = switch phase {
        case .depth: (0, 0.4)
        case .surface: (0.4, 0.5)
        case .simplify: (0.5, textured ? 0.75 : 0.97)
        case .texture: (0.75, 0.93)
        }
        return start + (end - start) * min(max(f, 0), 1)
    }

    /// Parameters of a quality step, smaller where memory is short.
    public static func parameters(_ o: MeshExportOptions, available: UInt64 = SplatBudget.availableMemory()) -> ScanMesher.Parameters {
        var p = ScanMesher.Parameters()
        p.triangles = o.detail.triangles
        if !o.flatten { p.flatten = nil }
        p.texture.size = o.detail.textureSize
        p.texture.pages = available < 1_600 * 1_048_576 ? 1 : o.detail.texturePages
        p.volumeBytes = min(p.volumeBytes, max(100 * 1_048_576, Int(clamping: available / 3)))
        return p
    }

    /// - Parameters:
    ///   - depth: surface of the whole model seen by a camera: `SplatSnapshots.depth`
    ///     on the GPU, `CPURasterizer.depth` elsewhere.
    ///   - progress: phase and overall share done; false stops the export (result nil).
    public static func export(_ scan: ScanReconstructor, cloud: GaussianCloud, name: String, to directory: URL, options o: MeshExportOptions,
                              parameters: ScanMesher.Parameters? = nil, depth: ScanMesher.Depth,
                              progress: (ScanMesher.Phase, Double) -> Bool = { _, _ in true }) throws -> Result? {
        let p = parameters ?? Self.parameters(o), textured = o.format.hasTexture
        let cut = o.clip != nil || !o.cuts.isEmpty, rest = cut ? cloud.clipped(to: o.clip, cuts: o.cuts) : cloud
        guard rest.count > 0 else { throw Failure.noSurface }
        let views = try ScanMesher.views(scan), mode = ScanDatasetReader.mode(root: scan.scan)
        var stopped = false
        func go(_ phase: ScanMesher.Phase, _ f: Double) -> Bool {
            if !progress(phase, overall(phase, f, textured: textured)) { stopped = true }
            return !stopped
        }
        let box = cut ? bounds(rest, o.clip) : nil
        var keep: (@Sendable (SIMD3<Float>) -> Bool)?
        if cut { keep = { o.keeps($0) } }
        guard let (shape, report) = try ScanMesher(parameters: p).shape(scan, views: views, bounds: box, keep: keep, maxDepth: mode?.maxDepthMeters ?? 5,
                                                                        depth: depth, progress: { go($0, $1) }) else {
            if stopped { return nil }
            throw Failure.noSurface
        }
        var mesh: TexturedMesh?, painted: MeshTexturer.Report?
        if textured {
            guard let done = try MeshTexturer(parameters: p.texture).texture(shape, views: views, scan: scan, voxel: report.voxel, progress: { go(.texture, $0) }) else { return nil }
            (mesh, painted) = done
        }
        var alignment = SceneAlignment.identity
        if o.align { alignment = .estimate(rest.scaled(by: o.scale), wallNormal: o.wallNormal, planes: o.planes.map { $0.scaled(by: o.scale) }) }
        let origin = alignment.apply(.zero), final = alignment
        func move(_ v: SIMD3<Float>) -> SIMD3<Float> { final.apply(v * o.scale) }
        var moved = shape
        moved.positions = shape.positions.map(move)
        let placed = mesh?.moved(move, turn: { final.apply($0) - origin })
        mesh = nil
        guard go(.texture, 1) else { return nil }

        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let url = directory.appendingPathComponent(name).appendingPathExtension(o.format.fileExtension)
        try MeshFile.write(placed, shape: moved, format: o.format, to: url)
        let bytes = (try? FileManager.default.attributesOfItem(atPath: url.path)[.size] as? Int) ?? 0
        return Result(url: url, bytes: bytes, triangles: shape.triangles.count, voxel: report.voxel * o.scale, pixel: painted.map { $0.pixel * o.scale },
                      unseen: painted?.unseen ?? 0, alignment: alignment)
    }

    /// Box around the splats that are left, inside the clip box.
    private static func bounds(_ cloud: GaussianCloud, _ clip: ClipBox?) -> (min: SIMD3<Float>, max: SIMD3<Float>) {
        var (lo, hi) = MeshFile.bounds((0..<cloud.count).map { cloud.position($0) })
        for a in 0..<3 {
            lo[a] = max(lo[a] - 0.05, clip?.min[a] ?? -.infinity)
            hi[a] = min(hi[a] + 0.05, clip?.max[a] ?? .infinity)
        }
        return (lo, hi)
    }
}
