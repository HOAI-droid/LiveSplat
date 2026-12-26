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
    @State private var computing: ReconstructRequest?
    /// The scan just recorded; computed as soon as the camera closes.
    @State private var lastRecorded: ScanRequest?
    /// Viewer to open once the computation has closed.
    @State private var pendingView: SplatSource?
    /// Sharpening asked for in the viewer; starts once the viewer has closed and freed its memory.
    @State private var pendingSharpen: ReconstructRequest?
    /// Scan to continue once the viewer has closed (E84).
    @State private var pendingContinue: ScanSummary?
    @State private var sharing: ScanSummary?
    @AppStorage(HidePeople.storageKey) private var hidePeople = true
    @AppStorage(ComputeQuality.storageKey) private var computeQuality = ComputeQuality.quick
    /// Reports of a scan to show (E80).
    @State private var showingReports: ScanSummary?
    /// The app was ended during its last computation.
    @State private var interrupted: ScanSummary?
    @State private var checkedReports = false
    @State private var pendingCleanup: ScanSummary?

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
            SplatViewerView(source: source, onSharpen: sharpenAction(for: source), onContinue: continueAction(for: source))
        }
        .onAppear(perform: appeared)
        .fullScreenCover(item: $activeScan, onDismiss: scanClosed) { request in
            ScanView(request: request)
        }
        .sheet(item: $sharing) { scan in
            DatasetShareView(scan: scan)
                .presentationDetents([.medium])
        }
        .sheet(item: $showingReports) { scan in
            ReportView(reports: RunReport.list(scan.url))
        }
        .fullScreenCover(item: $computing, onDismiss: computeClosed) { request in
            ReconstructView(request: request) { result, start in
                pendingView = result.map { SplatSource(url: $0, title: request.title, start: start) }
            }
        }
        .confirmationDialog("Scan löschen?", isPresented: Binding(get: { pendingDelete != nil }, set: { if !$0 { pendingDelete = nil } }), titleVisibility: .visible) {
            Button("Löschen", role: .destructive) {
                if let pendingDelete { delete(pendingDelete) }
            }
        } message: {
            Text("Bilder, Tiefe und Punktwolke dieses Scans werden vom iPhone entfernt.")
        }
        .confirmationDialog("Ältere Versionen löschen?", isPresented: Binding(get: { pendingCleanup != nil }, set: { if !$0 { pendingCleanup = nil } }),
                            titleVisibility: .visible) {
            Button("Löschen", role: .destructive) {
                if let scan = pendingCleanup {
                    for version in ModelVersions.list(scan.url) where !version.isCurrent { try? ModelVersions.delete(version.number, scan: scan.url) }
                }
                pendingCleanup = nil
            }
        } message: {
            Text("Das aktuelle Modell bleibt. Die älteren belegen \(pendingCleanup?.olderVersionsSize ?? "").")
        }
        .alert("Berechnung unterbrochen", isPresented: Binding(get: { interrupted != nil }, set: { if !$0 { interrupted = nil } })) {
            Button("Messbericht ansehen") {
                showingReports = interrupted
                interrupted = nil
            }
            Button("OK", role: .cancel) { interrupted = nil }
        } message: {
            Text("Die App wurde beendet, während sie „\(interrupted?.displayTitle ?? "")“ berechnet hat. Der Messbericht zeigt den Stand bis dahin.")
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
            Divider()
            HStack {
                VStack(alignment: .leading, spacing: 1) {
                    Text("Berechnung nach dem Scan")
                        .font(.subheadline)
                    Text(computeQuality.explanation)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
                Spacer(minLength: 8)
                Picker("Berechnung nach dem Scan", selection: $computeQuality) {
                    ForEach(ComputeQuality.allCases) { Text($0.title).tag($0) }
                }
                .labelsHidden()
                .font(.caption)
            }
            Divider()
            Toggle(isOn: $hidePeople) {
                VStack(alignment: .leading, spacing: 1) {
                    Text("Personen ausblenden")
                        .font(.subheadline)
                    Text("Wer durchs Bild läuft, kommt nicht ins Modell.")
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
                                 badge: scan.isComputed ? "sparkles" : nil)
                    }
                    .buttonStyle(.plain)
                    .disabled(scan.keyframes == nil)
                    .opacity(scan.keyframes == nil ? 0.5 : 1)
                    .contextMenu {
                        Button("Weiter scannen", systemImage: "camera.viewfinder") { continueScan(scan) }
                        if scan.canSharpen {
                            Menu {
                                ForEach(ComputeQuality.allCases) { quality in
                                    Button(quality.sharpenTitle) {
                                        computing = ReconstructRequest(scan: scan.url, title: scan.displayTitle, quality: quality, continuing: true)
                                    }
                                }
                            } label: {
                                Label("Nachschärfen", systemImage: "wand.and.stars")
                            }
                        }
                        Menu {
                            ForEach(ComputeQuality.allCases) { quality in
                                Button(quality.title) {
                                    computing = ReconstructRequest(scan: scan.url, title: scan.displayTitle, quality: quality)
                                }
                            }
                        } label: {
                            Label(scan.isComputed ? "Neu berechnen (von vorn)" : "Berechnen", systemImage: "sparkles")
                        }
                        if scan.hasReports {
                            Button("Messbericht", systemImage: "chart.xyaxis.line") { showingReports = scan }
                        }
                        if scan.hasOlderVersions {
                            Button("Ältere Versionen löschen", systemImage: "clock.badge.xmark") { pendingCleanup = scan }
                        }
                        Button("Datensatz teilen (.zip)", systemImage: "doc.zipper") { sharing = scan }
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

    /// Opens the splats of a scan, or computes them first.
    private func open(_ scan: ScanSummary) {
        if let file = ScanReconstructor.result(in: scan.url) {
            viewing = SplatSource(url: file, title: scan.displayTitle)
        } else {
            computing = ReconstructRequest(scan: scan.url, title: scan.displayTitle, quality: computeQuality)
        }
    }

    private func appeared() {
        reload()
        // Once per start, before anything computes: reports without an end.
        if !checkedReports {
            checkedReports = true
            for scan in scans where RunReport.closeInterrupted(scan.url) != nil { interrupted = interrupted ?? scan }
        }
        if let scan = pendingContinue {
            pendingContinue = nil
            continueScan(scan)
            return
        }
        guard let request = pendingSharpen else { return }
        pendingSharpen = nil
        computing = request
    }

    /// Only finished scans can be trained further, not opened files.
    private func sharpenAction(for source: SplatSource) -> ((ComputeQuality) -> Void)? {
        let scan = source.url.deletingLastPathComponent()
        guard !source.securityScoped, ScanReconstructor.canContinue(scan), !ScanReconstructor.hasNewPhotos(scan) else { return nil }
        return { quality in
            pendingSharpen = ReconstructRequest(scan: scan, title: source.title, quality: quality, continuing: true)
            viewing = nil
        }
    }

    /// Only own scans can be continued, not opened files.
    private func continueAction(for source: SplatSource) -> (() -> Void)? {
        let folder = source.url.deletingLastPathComponent().standardizedFileURL
        guard !source.securityScoped, let scan = scans.first(where: { $0.url.standardizedFileURL == folder }), scan.keyframes != nil else { return nil }
        return {
            pendingContinue = scan
            viewing = nil
        }
    }

    /// Adds photos to a finished scan, in the format it was recorded with (E84).
    private func continueScan(_ scan: ScanSummary) {
        guard (try? ScanStorage.default().hasEnoughSpace) == true else {
            errorMessage = String(localized: "Auf dem iPhone ist weniger als 1 GB frei.")
            return
        }
        guard let frames = try? ScanDatasetReader.frames(root: scan.url), !frames.isEmpty else {
            errorMessage = String(localized: "Der Scan ist nicht lesbar.")
            return
        }
        let mode = ScanDatasetReader.mode(root: scan.url) ?? scan.mode ?? .room, photo = frames[frames.count / 2]
        activeScan = ScanRequest(mode: mode, quality: ScanDatasetReader.metadata(root: scan.url)?.quality ?? mode.defaultQuality, directory: scan.url,
                                 continuing: true, photosBefore: scan.keyframes ?? 0, reference: scan.url.appendingPathComponent(photo.imagePath),
                                 referenceTurns: photo.cameraToWorld.uprightQuarterTurns)
        lastRecorded = activeScan
    }

    private func computeClosed() {
        reload()
        if let pendingView {
            viewing = pendingView
            self.pendingView = nil
        }
    }

    /// After a finished scan the computation starts by itself.
    private func scanClosed() {
        reload()
        computing = computation()
        if computing == nil { ScanPreparation.keep(nil) }
    }

    private func computation() -> ReconstructRequest? {
        guard let request = lastRecorded else { return nil }
        lastRecorded = nil
        guard let scan = scans.first(where: { $0.url.standardizedFileURL == request.directory.standardizedFileURL }),
              scan.keyframes ?? 0 >= 3 else { return nil }
        // Nothing was added: the model is still the right one.
        guard !request.continuing || scan.keyframes ?? 0 > request.photosBefore else { return nil }
        return ReconstructRequest(scan: scan.url, title: scan.displayTitle, quality: computeQuality)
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
            lastRecorded = activeScan
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    private func reload() {
        scans = (try? ScanStorage.default().list()) ?? []
    }

    private func delete(_ scan: ScanSummary) {
        pendingDelete = nil
        Task {
            // It may still be writing the model of the viewer that just closed.
            if BackgroundTrainer.shared.scan == scan.url { await BackgroundTrainer.shared.stop() }
            try? ScanStorage.default().delete(scan)
            withAnimation { reload() }
        }
    }
}

struct ScanRequest: Identifiable {
    var id: URL { directory }
    var mode: ScanMode
    var quality: CaptureQuality
    var directory: URL
    /// Add to the scan in `directory` instead of starting a new one (E84).
    var continuing = false
    var photosBefore = 0
    /// Photo of the scan that shows where to begin.
    var reference: URL?
    /// Clockwise quarter turns that show it upright.
    var referenceTurns = 0
}

extension ScanSummary {
    var isComputed: Bool { ScanReconstructor.result(in: url) != nil }
    /// Not after photos were added: training further would leave them out.
    var canSharpen: Bool { ScanReconstructor.canContinue(url) && !ScanReconstructor.hasNewPhotos(url) }
    var hasReports: Bool { FileManager.default.fileExists(atPath: url.appendingPathComponent(RunReport.folder).path) }
    var hasOlderVersions: Bool {
        !((try? FileManager.default.contentsOfDirectory(atPath: url.appendingPathComponent(ModelVersions.folder).path)) ?? []).isEmpty
    }
    var olderVersionsSize: String {
        ByteCountFormatter.string(fromByteCount: ModelVersions.list(url).filter { !$0.isCurrent }.map(\.bytes).reduce(0, +), countStyle: .file)
    }

    /// "Raum" plus date, e.g. "Raum · 18. Dez., 14:30".
    var displayTitle: String {
        let date = createdAt?.formatted(.dateTime.day().month(.abbreviated).hour().minute())
        return [mode?.titleText, date].compactMap { $0 }.joined(separator: " · ").nonEmpty ?? name
    }

    var subtitle: LocalizedStringKey {
        guard let keyframes else { return "unvollständig" }
        return isComputed ? "\(keyframes) Keyframes" : "\(keyframes) Keyframes, noch nicht berechnet"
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
        case .room: "Langsam seitwärts an den Wänden entlang gehen, Kamera zur Raummitte und zurück, am Ende wieder am Anfang ankommen. Nicht nur auf der Stelle drehen."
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
