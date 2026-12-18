import SwiftUI

/// User-selected color scheme. Dark is the default (see docs/ENTSCHEIDUNGEN.md).
enum Appearance: String, CaseIterable, Identifiable {
    case dark
    case light
    case system

    static let storageKey = "appearance"
    static let `default` = Appearance.dark

    var id: String { rawValue }

    var title: LocalizedStringKey {
        switch self {
        case .dark: "Dunkel"
        case .light: "Hell"
        case .system: "Wie System"
        }
    }

    /// nil follows the system setting.
    var colorScheme: ColorScheme? {
        switch self {
        case .dark: .dark
        case .light: .light
        case .system: nil
        }
    }
}

/// Applies the stored appearance to a view hierarchy.
struct AppearanceModifier: ViewModifier {
    @AppStorage(Appearance.storageKey) private var appearance = Appearance.default

    func body(content: Content) -> some View {
        content.preferredColorScheme(appearance.colorScheme)
    }
}

extension View {
    func appAppearance() -> some View { modifier(AppearanceModifier()) }
}

/// Picker for the info screen.
struct AppearancePicker: View {
    @AppStorage(Appearance.storageKey) private var appearance = Appearance.default

    var body: some View {
        Picker("Erscheinungsbild", selection: $appearance) {
            ForEach(Appearance.allCases) { Text($0.title).tag($0) }
        }
    }
}
