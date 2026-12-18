import LiveSplatCore
import SwiftUI
import UniformTypeIdentifiers

/// Start screen: choose mode and video format, start a scan, list saved scans.
struct ScanHomeView: View {
    @State private var mode: ScanMode = .room
    @State private var quality: CaptureQuality = ScanMode.room.defaultQuality
    @State private var scans: [ScanSummary] = []
    @State private var activeScan: ScanRequest?
    @State private var errorMessage: String?
    @State private var importing = false
    @State private var viewing: SplatSource?

    var body: some View {
        List {
            Section {
                Picker("Modus", selection: $mode) {
                    ForEach(ScanMode.allCases) { Text($0.title).tag($0) }
                }
                .pickerStyle(.segmented)
                .onChange(of: mode) { _, newMode in quality = newMode.defaultQuality }
                Picker("Videoformat", selection: $quality) {
                    ForEach(CaptureQuality.allCases) { Text($0.title).tag($0) }
                }
                Button {
                    startScan()
                } label: {
                    Label("Scan starten", systemImage: "record.circle")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent)
            } footer: {
                Text(mode.hint)
            }

            Section {
                if scans.isEmpty {
                    Text("Noch keine Scans.").foregroundStyle(.secondary)
                }
                ForEach(scans) { scan in
                    Button {
                        viewing = SplatSource(url: scan.url.appendingPathComponent(NerfstudioDatasetWriter.startPointsFile), title: scan.name)
                    } label: {
                        VStack(alignment: .leading) {
                            Text(scan.name).font(.body.monospaced())
                            Text(scan.keyframes.map { "\($0) Keyframes" } ?? "unvollständig")
                                .font(.footnote)
                                .foregroundStyle(.secondary)
                        }
                    }
                    .tint(.primary)
                    .disabled(scan.keyframes == nil)
                }
                .onDelete(perform: delete)
            } header: {
                Text("Scans")
            } footer: {
                Text("Die Datensätze liegen in der Dateien-App unter „Auf meinem iPhone › LiveSplat › Scans“ und lassen sich von dort auf Mac oder PC kopieren.")
            }
        }
        .toolbar {
            ToolbarItem(placement: .topBarLeading) {
                Button("Datei öffnen", systemImage: "square.and.arrow.down") { importing = true }
            }
        }
        .fileImporter(isPresented: $importing, allowedContentTypes: SplatFile.extensions.compactMap { UTType(filenameExtension: $0) }) { result in
            switch result {
            case .success(let url):
                viewing = SplatSource(url: url, title: url.lastPathComponent, securityScoped: true)
            case .failure(let error):
                errorMessage = error.localizedDescription
            }
        }
        .navigationDestination(item: $viewing) { source in
            SplatViewerView(source: source)
        }
        .onAppear(perform: reload)
        .fullScreenCover(item: $activeScan, onDismiss: reload) { request in
            ScanView(request: request)
        }
        .alert("Nicht möglich", isPresented: Binding(get: { errorMessage != nil }, set: { if !$0 { errorMessage = nil } })) {
            Button("OK") { errorMessage = nil }
        } message: {
            Text(errorMessage ?? "")
        }
    }

    private func startScan() {
        do {
            let storage = try ScanStorage.default()
            guard storage.hasEnoughSpace else {
                errorMessage = "Auf dem iPhone ist weniger als 1 GB frei."
                return
            }
            let directory = try storage.newScanDirectory(mode: mode)
            activeScan = ScanRequest(mode: mode, quality: quality, directory: directory)
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    private func reload() {
        scans = (try? ScanStorage.default().list()) ?? []
    }

    private func delete(at offsets: IndexSet) {
        guard let storage = try? ScanStorage.default() else { return }
        for index in offsets {
            try? storage.delete(scans[index])
        }
        reload()
    }
}

struct ScanRequest: Identifiable {
    var id: URL { directory }
    var mode: ScanMode
    var quality: CaptureQuality
    var directory: URL
}

extension ScanMode {
    var title: LocalizedStringKey {
        switch self {
        case .component: "Bauteil"
        case .room: "Raum"
        case .facade: "Fassade"
        }
    }

    var hint: LocalizedStringKey {
        switch self {
        case .component: "Bauteil in zwei bis drei Höhen umrunden, nah herangehen."
        case .room: "Eine geschlossene Runde an den Wänden entlang, dann durch die Mitte."
        case .facade: "Parallel zur Fassade abschreiten, dann eine zweite, versetzte Bahn. Tiefe zählt nur bis etwa 5 m."
        }
    }
}

extension CaptureQuality {
    var title: LocalizedStringKey {
        switch self {
        case .standard1440p: "1920 × 1440 (60 Hz)"
        case .detail4K: "4K (30 Hz)"
        }
    }
}
