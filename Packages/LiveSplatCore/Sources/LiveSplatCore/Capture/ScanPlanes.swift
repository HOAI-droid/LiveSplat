// Planes ARKit detected during a scan (floor, walls, tables), stored as
// planes.json next to transforms.json. They are a second source for the
// export alignment (M8): ARKit fits them over many frames, so they stay
// reliable where the splats are thin, e.g. bare floors.
//
// Platform independent; the capture session converts ARPlaneAnchor on iOS.

import Foundation

public struct ScanPlane: Codable, Equatable, Sendable {
    public enum Kind: String, Codable, Sendable {
        case floor, wall, ceiling, table, seat, door, window, none
    }

    public var kind: Kind
    public var vertical: Bool
    /// Center in world coordinates (meters, Y up).
    public var center: SIMD3<Float>
    /// Unit normal in world coordinates (the anchor's Y axis).
    public var normal: SIMD3<Float>
    /// Width and length of the detected extent.
    public var extent: SIMD2<Float>

    public init(kind: Kind, vertical: Bool, center: SIMD3<Float>, normal: SIMD3<Float>, extent: SIMD2<Float>) {
        self.kind = kind
        self.vertical = vertical
        self.center = center
        self.normal = normal
        self.extent = extent
    }

    public var area: Float { extent.x * extent.y }

    public func scaled(by s: Float) -> ScanPlane {
        var p = self
        p.center *= s
        p.extent *= s
        return p
    }
}

public struct ScanPlanes: Codable, Equatable, Sendable {
    public static let fileName = "planes.json"
    public var planes: [ScanPlane]

    public init(planes: [ScanPlane]) { self.planes = planes }

    /// Planes of the scan that `file` belongs to, empty if none were stored.
    public static func load(near file: URL) -> [ScanPlane] {
        let url = file.deletingLastPathComponent().appendingPathComponent(fileName)
        guard let data = try? Data(contentsOf: url),
              let planes = try? JSONDecoder().decode(ScanPlanes.self, from: data) else { return [] }
        return planes.planes
    }

    public func write(to directory: URL) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(self).write(to: directory.appendingPathComponent(Self.fileName), options: .atomic)
    }

    /// Floor height and wall direction from the planes alone.
    public struct Alignment: Equatable, Sendable {
        public var floorHeight: Float?
        public var yaw: Float?
        public var wallConfidence: Float
    }

    /// Floor: the largest upward plane classified as floor, else the lowest
    /// upward plane of at least `minimumFloorArea`. Walls: area-weighted mean
    /// of 4θ over the vertical planes, like the splat estimate (E46).
    public static func alignment(_ planes: [ScanPlane], minimumFloorArea: Float = 1, minimumWallArea: Float = 1) -> Alignment {
        let up = planes.filter { !$0.vertical && $0.normal.y > 0.9 }
        var floor = up.filter { $0.kind == .floor }.max { $0.area < $1.area }
        if floor == nil {
            floor = up.filter { $0.area >= minimumFloorArea }.min { $0.center.y < $1.center.y }
        }
        var c4: Double = 0, s4: Double = 0, total: Double = 0
        for p in planes where p.vertical && abs(p.normal.y) < 0.3 {
            let theta = Double(atan2(p.normal.z, p.normal.x))
            let w = Double(p.area)
            c4 += w * cos(4 * theta)
            s4 += w * sin(4 * theta)
            total += w
        }
        let confidence = total > 0 ? Float((c4 * c4 + s4 * s4).squareRoot() / total) : 0
        let yaw: Float? = total >= Double(minimumWallArea) && confidence >= 0.2 ? Float(atan2(s4, c4) / 4) : nil
        return Alignment(floorHeight: floor?.center.y, yaw: yaw, wallConfidence: yaw == nil ? 0 : confidence)
    }
}
