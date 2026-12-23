import LiveSplatCore
import SwiftUI

/// How long the splats are trained after a scan.
enum ComputeQuality: String, CaseIterable, Identifiable {
    /// Rounds until another one hardly helps (E81), else a fixed time.
    case automatic, quick, standard, high
    static let storageKey = "compute.quality"

    var id: String { rawValue }
    /// Training time; for automatic the longest it can take.
    var seconds: Double {
        switch self {
        case .automatic: Self.rounds.first.seconds + Double(Self.rounds.maxRounds - 1) * Self.rounds.round.seconds
        case .quick: 120
        case .standard: 300
        case .high: 900
        }
    }
    static let rounds = ScanReconstructor.Automatic()

    func apply(to parameters: inout ScanReconstructor.Parameters) {
        parameters.seconds = seconds
        parameters.automatic = self == .automatic ? Self.rounds : nil
    }

    /// Name in the report.
    var reportName: String {
        self == .automatic ? "Automatisch" : "\(Int(seconds / 60)) min"
    }
    var title: LocalizedStringKey {
        switch self {
        case .automatic: "Automatisch"
        case .quick: "Schnell (2 min)"
        case .standard: "Standard (5 min)"
        case .high: "Hoch (15 min)"
        }
    }
    /// Extra time for a finished model.
    var sharpenTitle: LocalizedStringKey {
        switch self {
        case .automatic: "Bis es nichts mehr bringt"
        case .quick: "+2 min"
        case .standard: "+5 min"
        case .high: "+15 min"
        }
    }
}

/// Whether people are left out of the model (E67).
enum HidePeople {
    static let storageKey = "compute.hidePeople"
    static var isOn: Bool { UserDefaults.standard.object(forKey: storageKey) as? Bool ?? true }
}

/// Lets the training thread pause (app in the background, where iOS refuses
/// GPU work) and stop.
final class RunControl: @unchecked Sendable {
    private let condition = NSCondition()
    private var paused = false
    private var stopped = false

    func setPaused(_ value: Bool) {
        condition.withLock { paused = value; condition.broadcast() }
    }

    func stop() {
        condition.withLock { stopped = true; condition.broadcast() }
    }

    /// Blocks while paused; false once stopped.
    @discardableResult
    func proceed() -> Bool {
        condition.withLock {
            while paused, !stopped { condition.wait() }
            return !stopped
        }
    }
}

/// Runs the computation of one scan off the main thread and publishes progress.
@MainActor @Observable
final class ReconstructModel {
    enum Phase: Equatable {
        case running
        case finished(ScanReconstructor.Summary)
        case failed(String)
    }

    let scan: URL
    private(set) var phase = Phase.running
    private(set) var progress = ScanReconstructor.Progress(phase: HidePeople.isOn ? .masking : .aligning, fraction: 0)
    private(set) var preview: UIImage?
    private(set) var stopping = false
    @ObservationIgnored private let control = RunControl()
    @ObservationIgnored private var started = false
    @ObservationIgnored private var recorder: RunRecorder?
    /// Report of this run, once it has ended.
    private(set) var report: RunReport?

    init(scan: URL) { self.scan = scan }

    /// `continuing`: train the finished model further instead of starting over.
    func start(_ quality: ComputeQuality, continuing: Bool) {
        guard !started else { return }
        started = true
        let mode = ScanDatasetReader.mode(root: scan) ?? .room
        let control = control, scan = scan
        let version = Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String ?? "?"
        let photos = try? ScanDatasetReader.frames(root: scan).count
        let recorder = RunRecorder(scan: scan, setup: .init(app: version, mode: mode, photos: photos, quality: quality.reportName, continuing: continuing))
        self.recorder = recorder
        Task.detached(priority: .userInitiated) { [weak self] in
            do {
                var parameters = ScanReconstructor.Parameters()
                quality.apply(to: &parameters)
                parameters.previewEvery = 6
                parameters.hidePeople = HidePeople.isOn
                parameters.beforeStep = { control.proceed() }
                parameters.depth = .best(parameters: DepthUpsampler.Parameters(maxDepth: mode.maxDepthMeters))
                let report: (ScanReconstructor.Progress) -> Bool = { progress in
                    recorder.update(progress)
                    let picture = progress.preview.flatMap { UIImage($0, quarterTurns: progress.previewTurns) }
                    Task { @MainActor [weak self] in self?.report(progress, picture) }
                    return control.proceed()
                }
                let reconstructor = ScanReconstructor(scan: scan, parameters: parameters)
                let summary = continuing ? try reconstructor.continueTraining(progress: report) : try reconstructor.run(progress: report)
                let written = recorder.finish(.finished(summary))
                await self?.finish(.finished(summary), written)
            } catch ScanReconstructor.ReconstructError.cancelled {
                let written = recorder.finish(.cancelled)
                await self?.finish(.failed(String(describing: ScanReconstructor.ReconstructError.cancelled)), written)
            } catch {
                let written = recorder.finish(.failed(String(describing: error)))
                await self?.finish(.failed(String(describing: error)), written)
            }
        }
    }

    func setPaused(_ value: Bool) {
        control.setPaused(value)
        recorder?.setPaused(value)
    }

    /// Ends the training; the result so far is written.
    func stop() {
        stopping = true
        control.stop()
    }

    private func report(_ progress: ScanReconstructor.Progress, _ picture: UIImage?) {
        guard phase == .running else { return }
        self.progress = progress
        self.progress.preview = nil
        if let picture { preview = picture }
    }

    private func finish(_ phase: Phase, _ report: RunReport) {
        self.report = report
        if case .finished(let summary) = phase, summary.keptOld != true, let data = preview?.jpegData(compressionQuality: 0.85) {
            try? data.write(to: scan.appendingPathComponent(ScanSummary.previewFile), options: .atomic)
        }
        self.phase = phase
    }
}

/// Shown right after a scan: aligns the cameras, sets and trains the splats,
/// then opens the viewer.
struct ReconstructView: View {
    let title: String
    let quality: ComputeQuality
    let continuing: Bool
    /// Called with the finished file, or nil when nothing was computed.
    var onDone: (URL?) -> Void

    @State private var model: ReconstructModel
    @State private var showsReport = false
    @Environment(\.dismiss) private var dismiss
    @Environment(\.scenePhase) private var scenePhase

    init(request: ReconstructRequest, onDone: @escaping (URL?) -> Void) {
        title = request.title
        quality = request.quality
        continuing = request.continuing
        self.onDone = onDone
        _model = State(initialValue: ReconstructModel(scan: request.scan))
    }

    var body: some View {
        VStack(spacing: 20) {
            VStack(spacing: 2) {
                Text(title).font(.headline)
                Text(continuing ? "Modell nachschärfen" : "Splats berechnen").font(.subheadline).foregroundStyle(.secondary)
            }
            .padding(.top, 12)
            picture
            switch model.phase {
            case .running: running
            case .finished(let summary): finished(summary)
            case .failed(let message): failed(message)
            }
        }
        .padding(.horizontal, Theme.screenPadding)
        .padding(.bottom, 12)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(Color.black.ignoresSafeArea())
        .environment(\.colorScheme, .dark)
        .onAppear {
            UIApplication.shared.isIdleTimerDisabled = true
            model.start(quality, continuing: continuing)
        }
        .onDisappear {
            model.stop()
            UIApplication.shared.isIdleTimerDisabled = false
        }
        // Already when leaving, not only in the background: the running GPU step still has to end.
        .onChange(of: scenePhase) { _, phase in model.setPaused(phase != .active) }
        .onChange(of: model.phase) { _, phase in
            UIApplication.shared.isIdleTimerDisabled = phase == .running
            // Without a problem to report, go straight to the result.
            if case .finished(let summary) = phase, summary.note == nil, summary.peopleNote == nil, summary.keptOld != true { done() }
        }
        .sheet(isPresented: $showsReport) {
            if let report = model.report { ReportView(reports: [report]) }
        }
        .sensoryFeedback(.success, trigger: model.phase) { _, phase in
            if case .finished = phase { true } else { false }
        }
    }

    // MARK: Parts

    private var picture: some View {
        ZStack {
            RoundedRectangle(cornerRadius: Theme.cardRadius).fill(Color.white.opacity(0.06))
            if let preview = model.preview {
                Image(uiImage: preview)
                    .resizable()
                    .scaledToFit()
                    .clipShape(.rect(cornerRadius: Theme.cardRadius))
            } else if model.phase == .running {
                VStack(spacing: 12) {
                    ProgressView()
                    Text("Vorschau erscheint, sobald das Training läuft")
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                }
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    private var running: some View {
        VStack(alignment: .leading, spacing: 16) {
            if continuing {
                stage(.placing, "Fertiges Modell und Fotos laden")
                stage(.training, "Splats weiter an den Fotos trainieren")
            } else {
                if HidePeople.isOn { stage(.masking, "Personen in den Bildern suchen") }
                stage(.aligning, "Kamerapositionen aus den Bildern bestimmen")
                stage(.placing, "Splats auf die gemessenen Flächen setzen")
                stage(.training, "Splats an den Fotos trainieren")
            }
            ProgressView(value: min(max(model.progress.fraction, 0), 1))
                .tint(Theme.accent)
            HStack {
                if model.progress.phase == .training {
                    Text("\(model.progress.splats.formatted()) Splats")
                    Spacer()
                    Text(quality == .automatic ? "höchstens noch \(Self.clock(quality.seconds - model.progress.seconds))"
                                               : "noch \(Self.clock(quality.seconds - model.progress.seconds))")
                } else {
                    Text("Bitte die App geöffnet lassen")
                }
            }
            .font(.footnote.monospacedDigit())
            .foregroundStyle(.secondary)
            if let roundText {
                Text(roundText).font(.footnote).foregroundStyle(.secondary)
            }
            if model.progress.phase == .training {
                Button(model.stopping ? "Wird gespeichert …" : "Jetzt fertigstellen") { model.stop() }
                    .frame(maxWidth: .infinity)
                    .buttonStyle(.bordered)
                    .disabled(model.stopping)
            } else {
                Button(continuing ? "Abbrechen" : "Später berechnen") {
                    model.stop()
                    onDone(nil)
                    dismiss()
                }
                .frame(maxWidth: .infinity)
                .buttonStyle(.bordered)
            }
        }
    }

    /// Automatic training: where it stands and what the last round brought.
    private var roundText: LocalizedStringKey? {
        guard model.progress.phase == .training, let round = model.progress.round else { return nil }
        let done = model.progress.rounds.map(\.photos)
        guard done.count > 1 else { return "Runde \(round). Hört von selbst auf, sobald eine Runde kaum noch etwas bringt." }
        let gain = (done[done.count - 1] - done[done.count - 2]).formatted(.number.precision(.fractionLength(1)))
        return "Runde \(round). Die letzte brachte \(gain) dB; unter \(ComputeQuality.rounds.minimumGain.formatted()) dB ist Schluss."
    }

    private func stage(_ phase: ScanReconstructor.Phase, _ text: LocalizedStringKey) -> some View {
        let order: [ScanReconstructor.Phase] = [.masking, .aligning, .placing, .training]
        let current = order.firstIndex(of: model.progress.phase) ?? 0, own = order.firstIndex(of: phase) ?? 0
        return HStack(spacing: 12) {
            Group {
                if own < current {
                    Image(systemName: "checkmark.circle.fill").foregroundStyle(Theme.coverage)
                } else if own == current {
                    ProgressView().controlSize(.small)
                } else {
                    Image(systemName: "circle").foregroundStyle(.tertiary)
                }
            }
            .frame(width: 24)
            Text(text)
                .font(.subheadline)
                .foregroundStyle(own <= current ? .primary : .secondary)
        }
        .accessibilityElement(children: .combine)
    }

    private func finished(_ summary: ScanReconstructor.Summary) -> some View {
        VStack(spacing: 12) {
            if summary.keptOld == true {
                Text("Nicht schärfer geworden").font(.headline)
                Text(summary.cancelled ? "Die Zeit war zu kurz für eine Verbesserung. Das bisherige Modell bleibt erhalten."
                                       : "Mehr Rechenzeit bringt hier nichts mehr. Das bisherige Modell bleibt erhalten.")
                    .font(.subheadline).foregroundStyle(.secondary).multilineTextAlignment(.center)
            }
            if let note = summary.note {
                Text(summary.keptOld == true ? "Vorzeitig beendet." : "Vorzeitig beendet, der Stand bis dahin ist gespeichert.")
                    .font(.headline).multilineTextAlignment(.center)
                Text(note).font(.footnote).foregroundStyle(.secondary).multilineTextAlignment(.center)
            }
            if let note = summary.peopleNote {
                Text("Personen konnten nicht ausgeblendet werden.").font(.headline).multilineTextAlignment(.center)
                Text(note).font(.footnote).foregroundStyle(.secondary).multilineTextAlignment(.center)
            }
            PrimaryActionButton(title: "Ergebnis ansehen", action: done)
        }
    }

    private func failed(_ message: String) -> some View {
        VStack(spacing: 14) {
            Label("Berechnung nicht möglich", systemImage: "exclamationmark.triangle.fill").font(.headline)
            Text(message).font(.subheadline).foregroundStyle(.secondary).multilineTextAlignment(.center)
            if model.report != nil {
                Button("Messbericht ansehen", systemImage: "chart.xyaxis.line") { showsReport = true }
                    .buttonStyle(.bordered)
            }
            Button("Schließen") {
                onDone(nil)
                dismiss()
            }
            .buttonStyle(.bordered)
        }
    }

    private func done() {
        onDone(ScanReconstructor.result(in: model.scan))
        dismiss()
    }

    private static func clock(_ seconds: Double) -> String {
        let s = max(0, Int(seconds.rounded()))
        return String(format: "%d:%02d", s / 60, s % 60)
    }
}

struct ReconstructRequest: Identifiable {
    var id: URL { scan }
    var scan: URL
    var title: String
    var quality: ComputeQuality
    /// Train the finished model further instead of starting over.
    var continuing = false
}

extension UIImage {
    /// 8-bit picture of a rendered image, turned upright by `quarterTurns` clockwise.
    convenience init?(_ image: ColorImage, quarterTurns: Int) {
        var bytes = [UInt8](repeating: 255, count: image.width * image.height * 4)
        for i in 0..<(image.width * image.height) {
            for c in 0..<3 { bytes[i * 4 + c] = UInt8(min(max(image.rgb[i * 3 + c], 0), 1) * 255) }
        }
        guard let provider = CGDataProvider(data: Data(bytes) as CFData), let space = CGColorSpace(name: CGColorSpace.sRGB),
              let picture = CGImage(width: image.width, height: image.height, bitsPerComponent: 8, bitsPerPixel: 32,
                                    bytesPerRow: image.width * 4, space: space,
                                    bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                                    provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent) else { return nil }
        let orientations: [UIImage.Orientation] = [.up, .right, .down, .left]
        self.init(cgImage: picture, scale: 1, orientation: orientations[((quarterTurns % 4) + 4) % 4])
    }
}

// MARK: Report (E80)

/// Report of a computation: result, memory and heat over time, and the whole
/// text for sharing.
struct ReportView: View {
    let reports: [RunReport]
    @State private var index = 0
    @State private var file: URL?
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            Group {
                if reports.indices.contains(index) { content(reports[index]) } else {
                    ContentUnavailableView("Kein Messbericht", systemImage: "chart.xyaxis.line")
                }
            }
            .navigationTitle("Messbericht")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button("Schließen") { dismiss() } }
                ToolbarItem(placement: .topBarTrailing) {
                    if let file {
                        ShareLink(item: file) { Label("Teilen", systemImage: "square.and.arrow.up") }
                    }
                }
            }
        }
        .task(id: index) { write() }
    }

    private func content(_ report: RunReport) -> some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                if reports.count > 1 {
                    Picker("Berechnung", selection: $index) {
                        ForEach(reports.indices, id: \.self) { i in
                            Text(reports[i].started.formatted(.dateTime.day().month(.abbreviated).hour().minute())).tag(i)
                        }
                    }
                }
                Text(verbatim: report.outcomeText).font(.headline)
                HStack(spacing: 10) {
                    MetricCard(value: RunReport.clock(report.duration), label: "Dauer", symbol: "clock")
                    MetricCard(value: "\(report.peakMemory / 1_048_576) MB", label: "Speicherspitze", symbol: "memorychip")
                }
                if report.samples.count > 2 {
                    ReportChart(report: report)
                }
                Text(verbatim: report.text)
                    .font(.caption2.monospaced())
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
                Text("Der Bericht enthält Gerätetyp, iOS-Version, Datum und Messwerte, keine Bilder, Orte oder Namen.")
                    .font(.footnote)
                    .foregroundStyle(.secondary)
            }
            .padding(Theme.screenPadding)
        }
    }

    private func write() {
        guard reports.indices.contains(index) else { return }
        let report = reports[index]
        let day = report.started.formatted(.iso8601.year().month().day())
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("LiveSplat-Messbericht-\(day).txt")
        do {
            try Data(report.text.utf8).write(to: url, options: .atomic)
            file = url
        } catch {
            file = nil
        }
    }
}

/// Memory over time with the limit iOS sets, and a strip with the heat below.
private struct ReportChart: View {
    let report: RunReport

    private static func color(_ heat: RunReport.Heat?) -> Color {
        switch heat {
        case .nominal: Theme.coverage
        case .fair: Theme.warning
        case .serious: Theme.measure
        case .critical: Theme.recording
        case nil: Color.white.opacity(0.3)
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Speicher").font(.caption).foregroundStyle(.secondary)
            Canvas { context, size in
                let end = max(report.duration, 1), top = Double(report.memoryLimit ?? report.peakMemory) * 1.05
                let strip: CGFloat = 8, height = size.height - strip - 6
                func point(_ time: Double, _ bytes: UInt64) -> CGPoint {
                    CGPoint(x: CGFloat(time / end) * size.width, y: height * (1 - CGFloat(Double(bytes) / top)))
                }
                if let limit = report.memoryLimit {
                    var line = Path()
                    line.move(to: point(0, limit))
                    line.addLine(to: point(end, limit))
                    context.stroke(line, with: .color(Theme.recording), style: StrokeStyle(lineWidth: 1, dash: [4, 4]))
                }
                var memory = Path()
                for (i, s) in report.samples.enumerated() {
                    if i == 0 { memory.move(to: point(s.time, s.peak)) } else { memory.addLine(to: point(s.time, s.peak)) }
                }
                context.stroke(memory, with: .color(Theme.accent), style: StrokeStyle(lineWidth: 2, lineJoin: .round))
                for (a, b) in zip(report.samples, report.samples.dropFirst()) {
                    let x = CGFloat(a.time / end) * size.width, w = CGFloat((b.time - a.time) / end) * size.width
                    context.fill(Path(CGRect(x: x, y: size.height - strip, width: w + 0.5, height: strip)), with: .color(Self.color(a.heat)))
                }
            }
            .frame(height: 140)
            Text(report.memoryLimit == nil ? "Streifen unten: Wärme" : "Gestrichelt: ab hier beendet iOS die App. Streifen unten: Wärme von Grün (normal) bis Rot (sehr heiß).")
                .font(.caption)
                .foregroundStyle(.secondary)
        }
        .padding(14)
        .background(Color(.secondarySystemGroupedBackground), in: .rect(cornerRadius: Theme.cardRadius))
        .accessibilityElement(children: .combine)
    }
}
