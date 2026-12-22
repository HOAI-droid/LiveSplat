// Viewer state kept next to a scan (M8): saved views for presentations and
// the clip box for floor plans and sections. The splat files stay untouched.

import Foundation

/// Where per-file data lives: in a scan folder one file shared by the
/// instant and trained splats (same coordinates), else `<file>.<suffix>`.
public enum Sidecar {
    public static func url(for file: URL, scanFile: String, suffix: String) -> URL {
        let folder = file.deletingLastPathComponent()
        if FileManager.default.fileExists(atPath: folder.appendingPathComponent("transforms.json").path) {
            return folder.appendingPathComponent(scanFile)
        }
        return file.deletingPathExtension().appendingPathExtension(suffix)
    }
}

/// Axis-aligned box in the file's coordinates; splats whose centers lie
/// outside are hidden (and left out of exports while the box is on).
public struct ClipBox: Codable, Equatable, Sendable {
    public var min: SIMD3<Float>
    public var max: SIMD3<Float>

    public init(min: SIMD3<Float>, max: SIMD3<Float>) {
        self.min = min
        self.max = max
    }

    public func contains(_ p: SIMD3<Float>) -> Bool {
        p.x >= min.x && p.y >= min.y && p.z >= min.z && p.x <= max.x && p.y <= max.y && p.z <= max.z
    }

    /// Box around the central 98 % of the centers on every axis, so a few
    /// stray splats do not stretch the sliders.
    public static func around(_ cloud: GaussianCloud) -> ClipBox {
        guard cloud.count > 0 else { return ClipBox(min: .zero, max: .zero) }
        var lo = SIMD3<Float>(), hi = SIMD3<Float>()
        for a in 0..<3 {
            let values = (0..<cloud.count).map { cloud.positions[$0 * 3 + a] }.sorted()
            lo[a] = values[Int(0.01 * Float(values.count - 1))]
            hi[a] = values[Int(0.99 * Float(values.count - 1))]
        }
        return ClipBox(min: lo, max: hi)
    }

    /// Floor plan: everything from below the floor up to `cutHeight` above it.
    /// The floor comes from the flat splats (SceneAlignment), else the bounds.
    public static func floorPlan(_ cloud: GaussianCloud, cutHeight: Float = 1.2) -> ClipBox {
        var box = around(cloud)
        let floor = SceneAlignment.estimate(cloud).floorHeight ?? box.min.y
        box.min.y = floor - 0.05
        box.max.y = Swift.min(box.max.y, floor + cutHeight)
        return box
    }
}

public extension GaussianCloud {
    /// The splats whose centers lie inside the box, in their original order.
    func clipped(to box: ClipBox) -> GaussianCloud {
        subset((0..<count).filter { box.contains(position($0)) })
    }
}

public struct SavedView: Codable, Equatable, Identifiable, Sendable {
    public var id = UUID()
    public var name: String
    public var orbit: OrbitCamera
    /// Clip box shown with this view, nil for the whole scene.
    public var clip: ClipBox?

    public init(name: String, orbit: OrbitCamera, clip: ClipBox? = nil) {
        self.name = name
        self.orbit = orbit
        self.clip = clip
    }
}

public struct ViewerNotes: Codable, Equatable, Sendable {
    public var views: [SavedView] = []
    /// Current clip box; nil when clipping is off.
    public var clip: ClipBox?
    /// Horizontal normal of the wall chosen as axis for exports (nil = automatic).
    public var wallNormal: SIMD3<Float>?
    /// What was cut away with the shapes, in order (E74).
    public var cuts: [SplatCut] = []

    public init() {}

    /// Tolerates files from before a property existed.
    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        views = try c.decodeIfPresent([SavedView].self, forKey: .views) ?? []
        clip = try c.decodeIfPresent(ClipBox.self, forKey: .clip)
        wallNormal = try c.decodeIfPresent(SIMD3<Float>.self, forKey: .wallNormal)
        cuts = try c.decodeIfPresent([SplatCut].self, forKey: .cuts) ?? []
    }

    /// "Ansicht 3" for the next unnamed view.
    public func nextName(prefix: String) -> String {
        var n = views.count + 1
        while views.contains(where: { $0.name == "\(prefix) \(n)" }) { n += 1 }
        return "\(prefix) \(n)"
    }

    public static func sidecar(for file: URL) -> URL {
        Sidecar.url(for: file, scanFile: "views.json", suffix: "views.json")
    }

    public static func load(for file: URL) -> ViewerNotes {
        guard let data = try? Data(contentsOf: sidecar(for: file)),
              let notes = try? JSONDecoder().decode(ViewerNotes.self, from: data) else { return ViewerNotes() }
        return notes
    }

    public func save(for file: URL) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(self).write(to: Self.sidecar(for: file), options: .atomic)
    }
}
