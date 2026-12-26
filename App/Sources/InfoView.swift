import LiveSplatCore
import SwiftUI

/// Stored settings that more than one view needs.
enum ViewerSettings {
    static let trainsOn = "viewer.trainsOn"
    static let tiltStrength = "viewer.tiltStrength"
    static let tiltEase = "viewer.tiltEase"
}

/// How gently the picture follows a tilt (E91).
enum TiltEase: String, CaseIterable, Identifiable {
    case direct, soft, verySoft

    var id: String { rawValue }
    var seconds: Float {
        switch self {
        case .direct: 0.05
        case .soft: 0.12
        case .verySoft: 0.3
        }
    }
    var title: LocalizedStringKey {
        switch self {
        case .direct: "Direkt"
        case .soft: "Weich"
        case .verySoft: "Sehr weich"
        }
    }
}

/// Everything that can be set, in one place (E98).
struct SettingsView: View {
    @Environment(\.dismiss) private var dismiss
    @AppStorage("viewer.photoDetails") private var photoDetails = true
    @AppStorage("viewer.upscale") private var upscale = false
    @AppStorage(FallingSplats.storageKey) private var falls = true
    @AppStorage("viewer.tilt") private var tilting = true
    @AppStorage(ViewerSettings.tiltStrength) private var tiltStrength = 1.0
    @AppStorage(ViewerSettings.tiltEase) private var tiltEase = TiltEase.soft
    @AppStorage(ViewerSettings.trainsOn) private var trainsOn = true
    @AppStorage(ComputeQuality.storageKey) private var quality = ComputeQuality.quick
    @AppStorage(HidePeople.storageKey) private var hidePeople = true

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    Toggle("Beim Kippen räumlich bewegen", isOn: $tilting)
                    if tilting {
                        LabeledContent("Stärke") {
                            Slider(value: $tiltStrength, in: 0.25...1.5)
                                .accessibilityLabel(Text("Stärke"))
                        }
                        Picker("Bewegung", selection: $tiltEase) {
                            ForEach(TiltEase.allCases) { Text($0.title).tag($0) }
                        }
                    }
                } header: {
                    Text("Kippen")
                } footer: {
                    Text("„Direkt“ folgt der Hand sofort, „Sehr weich“ gleitet nach.")
                }
                Section {
                    Toggle("Fotodetails", isOn: $photoDetails)
                    Toggle("Hochskalieren (MetalFX)", isOn: $upscale)
                    Toggle("Splats fallen beim Öffnen", isOn: $falls)
                } header: {
                    Text("Modell ansehen")
                } footer: {
                    Text("Fotodetails machen das Bild schärfer und kosten Rechenzeit. Beim Bewegen nimmt die App sie zurück, damit es flüssig bleibt.")
                }
                Section {
                    Picker("Nach dem Scan", selection: $quality) {
                        ForEach(ComputeQuality.allCases) { Text($0.title).tag($0) }
                    }
                    Toggle("Beim Ansehen weiterrechnen", isOn: $trainsOn)
                    Toggle("Personen ausblenden", isOn: $hidePeople)
                } header: {
                    Text("Berechnen")
                } footer: {
                    Text("Das Weiterrechnen macht das Modell gut für den Export. Ohne bleibt das iPhone kühler.")
                }
                Section("App") {
                    AppearancePicker()
                    NavigationLink("Info und Lizenzen") { InfoView() }
                }
                Section {
                    Button("Auf Standard zurücksetzen", action: reset)
                }
            }
            .navigationTitle("Einstellungen")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("Fertig") { dismiss() }
                }
            }
            .appAppearance()
        }
    }

    private func reset() {
        (tilting, tiltStrength, tiltEase) = (true, 1, .soft)
        (photoDetails, upscale, falls) = (true, false, true)
        (quality, trainsOn, hidePeople) = (.quick, true, true)
    }
}

/// App information and the license page required by docs/APP-STORE.md.
struct InfoView: View {
    @State private var catalog: Result<LicenseCatalog, any Error>?
    private let budget = SplatBudget.current()

    var body: some View {
        List {
            Section("App") {
                LabeledContent("Version", value: Self.version)
                LabeledContent("Build", value: BuildFlavor.current == .appStore ? "App Store" : "Forschung")
                LabeledContent("Splat-Budget", value: budget.maxSplats.formatted())
            }
            Section {
                NavigationLink("Lizenzen") { LicensesView(catalog: catalog) }
            } footer: {
                Text("LiveSplat verarbeitet alle Aufnahmen auf dem Gerät und erfasst keine Daten.")
            }
        }
        .navigationTitle("Info")
        .task {
            catalog = Result { try LicenseCatalog.load() }
        }
    }

    static var version: String {
        let info = Bundle.main.infoDictionary
        let short = info?["CFBundleShortVersionString"] as? String ?? "?"
        let build = info?["CFBundleVersion"] as? String ?? "?"
        return "\(short) (\(build))"
    }
}

struct LicensesView: View {
    let catalog: Result<LicenseCatalog, any Error>?

    var body: some View {
        List {
            switch catalog {
            case .none:
                ProgressView()
            case .failure(let error):
                Text("Lizenzangaben konnten nicht geladen werden: \(error.localizedDescription)")
            case .success(let catalog):
                Section("Software") {
                    if catalog.notices.isEmpty {
                        Text("Diese Version enthält keine Software von Drittanbietern.")
                            .foregroundStyle(.secondary)
                    }
                    ForEach(catalog.notices) { notice in
                        NavigationLink {
                            ScrollView {
                                Text(notice.text)
                                    .font(.footnote.monospaced())
                                    .textSelection(.enabled)
                                    .padding()
                            }
                            .navigationTitle(notice.name)
                        } label: {
                            LabeledContent(notice.name, value: notice.license)
                        }
                    }
                }
                Section("Modelle") {
                    if catalog.models.isEmpty {
                        Text("Diese Version enthält keine neuronalen Netze.")
                            .foregroundStyle(.secondary)
                    }
                    ForEach(catalog.models) { model in
                        VStack(alignment: .leading) {
                            LabeledContent(model.name, value: model.license)
                            if let url = URL(string: model.licenseURL) {
                                Link(model.licenseURL, destination: url).font(.footnote)
                            }
                        }
                    }
                }
            }
        }
        .navigationTitle("Lizenzen")
    }
}
