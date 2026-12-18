import LiveSplatCore
import SwiftUI

/// App information and the license page required by docs/APP-STORE.md.
struct InfoView: View {
    @Environment(\.dismiss) private var dismiss
    @State private var catalog: Result<LicenseCatalog, any Error>?
    private let budget = SplatBudget.current()

    var body: some View {
        NavigationStack {
            List {
                Section("Darstellung") {
                    AppearancePicker()
                }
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
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("Fertig") { dismiss() }
                }
            }
            .task {
                catalog = Result { try LicenseCatalog.load() }
            }
            .appAppearance()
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
