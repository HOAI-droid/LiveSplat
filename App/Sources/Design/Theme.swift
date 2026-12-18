import LiveSplatCore
import SwiftUI

/// Visual constants of the concept design (iOS 26, Liquid Glass).
enum Theme {
    static let accent = Color(red: 10 / 255, green: 108 / 255, blue: 255 / 255)
    static let recording = Color(red: 1, green: 69 / 255, blue: 58 / 255)
    static let warning = Color(red: 1, green: 214 / 255, blue: 10 / 255)
    static let coverage = Color(red: 48 / 255, green: 209 / 255, blue: 88 / 255)
    static let measure = Color(red: 1, green: 159 / 255, blue: 10 / 255)

    static let cardRadius: CGFloat = 22
    static let thumbnailRadius: CGFloat = 20
    static let screenPadding: CGFloat = 20
}

extension ScanMode {
    var symbol: String {
        switch self {
        case .component: "cube"
        case .room: "house"
        case .facade: "building.2"
        }
    }
}

extension CaptureQuality {
    var shortTitle: LocalizedStringKey {
        switch self {
        case .standard1440p: "1440p · 60 Hz"
        case .detail4K: "4K · 30 Hz"
        }
    }
}
