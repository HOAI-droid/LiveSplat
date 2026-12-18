import LiveSplatCore
import SwiftUI

@main
struct LiveSplatApp: App {
    init() {
        #if DEBUG
        RegistryLaunchCheck.run()
        #endif
    }

    var body: some Scene {
        WindowGroup {
            RootView()
                .tint(Theme.accent)
                .appAppearance()
        }
    }
}

/// Second line of defence behind Scripts/check-model-registry.sh: debug
/// builds stop at launch if the bundle contains a model the flavor may not ship.
enum RegistryLaunchCheck {
    static func run() {
        do {
            let registry = try ModelRegistry.loadBundled()
            let files = Bundle.main.resourceURL.map(RegistryValidator.findModelFiles(in:))
            let errors = RegistryValidator.validate(registry, flavor: .current, bundledFiles: files)
                .filter { $0.severity == .error }
            assert(errors.isEmpty, "Model registry check failed: \(errors)")
        } catch {
            assertionFailure("Model registry unreadable: \(error)")
        }
    }
}
