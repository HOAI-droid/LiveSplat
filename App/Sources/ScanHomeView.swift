import LiveSplatCore
import SwiftUI
import UniformTypeIdentifiers

/// Start screen: choose mode and video format, start a scan, browse saved scans.
struct ScanHomeView: View {
    @State private var mode: ScanMode = .room
    @State private var quality: CaptureQuality = ScanMode.room.defaultQuality
    @State private var scans: [ScanSummary] = []
    @State private var activeScan: ScanRequest?
    @State private var errorMessage: String?
    @State private var importing = false
    @State private var viewing: SplatSource?
    @State private var pendingDelete: ScanSummary?
    @State private var refining: RefineRequest?
    /// The scan just recorded; offered for refinement when its sheet closes.
    @State private var lastRecorded: ScanRequest?
    /// Viewer to open once the refinement sheet is gone.
    @State private var pendingView: SplatSource?
    @State private var sharing: ScanSummary?
    @AppStorage("scan.liveTraining") private var liveTraining = false

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                Text("Räume und Bauteile in 3D erfassen")
                    .font(.subheadline)
                    .foregroundStyle(.secondary)

                modeTiles
                hintCard
                PrimaryActionButton(title: "Scan starten", action: startScan)
                    .padding(.top, 4)

                recentScans
            }
            .padding(.horizontal, Theme.screenPadding)
            .padding(.bottom, 32)
        }
        .background(Color(.systemGroupedBackground))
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
        .fullScreenCover(item: $activeScan, onDismiss: scanClosed) { request in
            ScanView(request: request)
        }
        .sheet(item: $sharing) { scan in
            DatasetShareView(scan: scan)
                .presentationDetents([.medium])
        }
        .sheet(item: $refining, onDismiss: refineClosed) { request in
            RefineView(scan: request.scan, title: request.title) { result in
                pendingView = SplatSource(url: result, title: request.title)
            }
            .presentationDetents([.medium, .large])
        }
        .confirmationDialog("Scan löschen?", isPresented: Binding(get: { pendingDelete != nil }, set: { if !$0 { pendingDelete = nil } }), titleVisibility: .visible) {
            Button("Löschen", role: .destructive) {
                if let pendingDelete { delete(pendingDelete) }
            }
        } message: {
            Text("Bilder, Tiefe und Punktwolke dieses Scans werden vom iPhone entfernt.")
        }
        .alert("Nicht möglich", isPresented: Binding(get: { errorMessage != nil }, set: { if !$0 { errorMessage = nil } })) {
            Button("OK") { errorMessage = nil }
        } message: {
            Text(errorMessage ?? "")
        }
    }

    // MARK: Sections

    private var modeTiles: some View {
        HStack(spacing: 10) {
            ForEach(ScanMode.allCases) { candidate in
                ModeTile(
                    title: candidate.title,
                    subtitle: (candidate == mode ? quality : candidate.defaultQuality).shortTitle,
                    symbol: candidate.symbol,
                    isSelected: candidate == mode
                ) {
                    withAnimation(.snappy) {
                        mode = candidate
                        quality = candidate.defaultQuality
                    }
                }
            }
        }
    }

    private var hintCard: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text(mode.hint)
                .font(.subheadline)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
                .contentTransition(.opacity)
            HStack(spacing: 6) {
                TagLabel(text: "LiDAR")
                TagLabel(text: "Metrisch")
                Spacer(minLength: 0)
                Menu {
                    Picker("Videoformat", selection: $quality) {
                        ForEach(CaptureQuality.allCases) { Text($0.title).tag($0) }
                    }
                } label: {
                    HStack(spacing: 4) {
                        Text(quality.shortTitle)
                        Image(systemName: "chevron.up.chevron.down").imageScale(.small)
                    }
                    .font(.caption.weight(.medium))
                }
                .accessibilityLabel("Videoformat")
            }
            Toggle(isOn: $liveTraining) {
                VStack(alignment: .leading, spacing: 1) {
                    Text("Training während des Scans")
                        .font(.subheadline)
                    Text("Experimentell. Kürzerer Feinschliff, das iPhone wird wärmer.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }
        }
        .padding(16)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color(.secondarySystemGroupedBackground), in: .rect(cornerRadius: Theme.cardRadius))
    }

    @ViewBuilder
    private var recentScans: some View {
        Text("Zuletzt")
            .font(.title3.weight(.bold))
            .padding(.top, 12)

        if scans.isEmpty {
            ContentUnavailableView {
                Label("Noch keine Scans", systemImage: "cube.transparent")
            } description: {
                Text("Fertige Scans erscheinen hier mit Vorschaubild.")
            }
            .frame(maxWidth: .infinity)
        } else {
            LazyVGrid(columns: [GridItem(.flexible(), spacing: 14), GridItem(.flexible(), spacing: 14)], spacing: 18) {
                ForEach(scans) { scan in
                    Button {
                        open(scan)
                    } label: {
                        ScanCard(title: scan.displayTitle, subtitle: scan.subtitle, preview: scan.previewImage,
                                 badge: scan.isRefined ? "sparkles" : nil)
                    }
                    .buttonStyle(.plain)
                    .disabled(scan.keyframes == nil)
                    .opacity(scan.keyframes == nil ? 0.5 : 1)
                    .contextMenu {
                        if scan.hasInstantSplats {
                            Button(scan.isRefined ? "Erneut verfeinern" : "Feinschliff", systemImage: "sparkles") {
                                refining = RefineRequest(scan: scan.url, title: scan.displayTitle)
                            }
                        }
                        Button("Datensatz teilen (.zip)", systemImage: "doc.zipper") { sharing = scan }
                        if scan.isRefined {
                            Button("Ohne Feinschliff ansehen", systemImage: "eye") {
                                viewing = SplatSource(url: scan.instantSplats, title: scan.displayTitle)
                            }
                        }
                        Button("Löschen", systemImage: "trash", role: .destructive) { pendingDelete = scan }
                    }
                }
            }
        }

        Text("Die Datensätze liegen in der Dateien-App unter „Auf meinem iPhone › LiveSplat › Scans“ und lassen sich von dort auf Mac oder PC kopieren.")
            .font(.footnote)
            .foregroundStyle(.secondary)
            .padding(.top, 8)
    }

    // MARK: Actions

    /// Opens the refined splats of a scan, else its instant splats, else its
    /// start points for scans recorded before M3.
    private func open(_ scan: ScanSummary) {
        let file = ScanRefiner.result(in: scan.url)
            ?? (scan.hasInstantSplats ? scan.instantSplats : scan.url.appendingPathComponent(NerfstudioDatasetWriter.startPointsFile))
        viewing = SplatSource(url: file, title: scan.displayTitle)
    }

    private func refineClosed() {
        reload()
        if let pendingView {
            viewing = pendingView
            self.pendingView = nil
        }
    }

    /// After a finished scan, offer the refinement right away.
    private func scanClosed() {
        reload()
        guard let request = lastRecorded else { return }
        lastRecorded = nil
        guard let scan = scans.first(where: { $0.url.standardizedFileURL == request.directory.standardizedFileURL }),
              scan.hasInstantSplats, !scan.isRefined else { return }
        refining = RefineRequest(scan: scan.url, title: scan.displayTitle)
    }

    private func startScan() {
        do {
            let storage = try ScanStorage.default()
            guard storage.hasEnoughSpace else {
                errorMessage = "Auf dem iPhone ist weniger als 1 GB frei."
                return
            }
            let directory = try storage.newScanDirectory(mode: mode)
            activeScan = ScanRequest(mode: mode, quality: quality, directory: directory, liveTraining: liveTraining)
            lastRecorded = activeScan
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    private func reload() {
        scans = (try? ScanStorage.default().list()) ?? []
    }

    private func delete(_ scan: ScanSummary) {
        try? ScanStorage.default().delete(scan)
        pendingDelete = nil
        withAnimation { reload() }
    }
}

struct ScanRequest: Identifiable {
    var id: URL { directory }
    var mode: ScanMode
    var quality: CaptureQuality
    var directory: URL
    /// Train the splats already during the scan (M6, experimental).
    var liveTraining = false
}

struct RefineRequest: Identifiable {
    var id: URL { scan }
    var scan: URL
    var title: String
}

extension ScanSummary {
    var instantSplats: URL { url.appendingPathComponent(NerfstudioDatasetWriter.instantSplatsFile) }
    var hasInstantSplats: Bool { FileManager.default.fileExists(atPath: instantSplats.path) }
    var isRefined: Bool { ScanRefiner.result(in: url) != nil }

    /// "Raum" plus date, e.g. "Raum · 18. Dez., 14:30".
    var displayTitle: String {
        let date = createdAt?.formatted(.dateTime.day().month(.abbreviated).hour().minute())
        return [mode?.titleText, date].compactMap { $0 }.joined(separator: " · ").nonEmpty ?? name
    }

    var subtitle: LocalizedStringKey {
        if let keyframes { "\(keyframes) Keyframes" } else { "unvollständig" }
    }
}

private extension String {
    var nonEmpty: String? { isEmpty ? nil : self }
}

extension ScanMode {
    var title: LocalizedStringKey { LocalizedStringKey(titleText) }

    var titleText: String {
        switch self {
        case .component: String(localized: "Bauteil")
        case .room: String(localized: "Raum")
        case .facade: String(localized: "Fassade")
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
