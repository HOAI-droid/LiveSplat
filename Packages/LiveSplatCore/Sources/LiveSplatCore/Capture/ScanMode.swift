// Scan modes from docs/KONZEPT.md ("Scan-Modi").

import Foundation

public enum ScanMode: String, Codable, CaseIterable, Identifiable, Sendable {
    case component
    case room
    case facade

    public var id: String { rawValue }

    /// Video format used by default; M1 measures 1440p against 4K.
    public var defaultQuality: CaptureQuality {
        switch self {
        case .component: return .detail4K
        case .room, .facade: return .standard1440p
        }
    }

    /// LiDAR depth beyond this distance is not used for start points
    /// (facades: only reliable up to about 5 m).
    public var maxDepthMeters: Float {
        switch self {
        case .component: return 3
        case .room: return 5
        case .facade: return 5
        }
    }
}

public enum CaptureQuality: String, Codable, CaseIterable, Identifiable, Sendable {
    /// 1920 x 1440, 4:3, 60 Hz.
    case standard1440p
    /// 3840 x 2160, 30 Hz.
    case detail4K

    public var id: String { rawValue }
}
