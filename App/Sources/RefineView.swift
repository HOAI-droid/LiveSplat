import LiveSplatCore
import SwiftUI

/// Runs the refinement of one scan off the main thread and publishes progress.
@MainActor @Observable
final class RefineModel {
    enum Phase {
        case running(ScanRefiner.Progress?)
        case finished(ScanRefiner.Summary)
        case failed(String)
    }

    let scan: URL
    private(set) var phase: Phase = .running(nil)
    private let stop = StopFlag()
    private var task: Task<Void, Never>?

    init(scan: URL) {
        self.scan = scan
    }

    func start(seconds: Double) {
        guard task == nil else { return }
        var parameters = ScanRefiner.Parameters()
        parameters.seconds = seconds
        // Splats are set again at 960 px (rooms) or 1920 px (components)
        // before training; depth on the GPU after its self-check (E60).
        let mode = ScanDatasetReader.mode(root: scan) ?? .room
        parameters.depth = .best(parameters: LiveInstantSplats.depthParameters(maxDepth: mode.maxDepthMeters))
        let refiner = ScanRefiner(scan: scan, parameters: parameters)
        let stop = stop
        task = Task.detached(priority: .userInitiated) { [self] in
            do {
                let summary = try refiner.run { progress in
                    Task { @MainActor in self.report(progress) }
                    return !stop.isSet
                }
                await finish(.finished(summary))
            } catch {
                await finish(.failed(String(describing: error)))
            }
        }
    }

    /// Stops after the current batch; the result so far is still written.
    func cancel() {
        stop.set()
    }

    private func report(_ progress: ScanRefiner.Progress) {
        if case .running = phase { phase = .running(progress) }
    }

    private func finish(_ phase: Phase) {
        self.phase = phase
    }
}

/// A flag the training thread polls between batches.
final class StopFlag: @unchecked Sendable {
    private let lock = NSLock()
    private var value = false
    var isSet: Bool { lock.withLock { value } }
    func set() { lock.withLock { value = true } }
}

/// Sheet shown after a scan, or from the scan list: refines the instant splats
/// by training against the keyframes, then offers to view the result.
struct RefineView: View {
    let title: String
    var onView: (URL) -> Void

    @State private var model: RefineModel
    @State private var seconds: Double = 60
    @State private var started = false
    @Environment(\.dismiss) private var dismiss

    init(scan: URL, title: String, onView: @escaping (URL) -> Void) {
        self.title = title
        self.onView = onView
        _model = State(initialValue: RefineModel(scan: scan))
    }

    var body: some View {
        NavigationStack {
            VStack(spacing: 24) {
                if started {
                    status
                } else {
                    intro
                }
            }
            .padding(Theme.screenPadding)
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
            .background(Color(.systemGroupedBackground))
            .navigationTitle("Feinschliff")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    if !isRunning { Button("Schließen") { dismiss() } }
                }
            }
        }
        .interactiveDismissDisabled(isRunning)
        .onChange(of: isRunning) { _, running in
            UIApplication.shared.isIdleTimerDisabled = running
        }
        .onDisappear {
            model.cancel()
            UIApplication.shared.isIdleTimerDisabled = false
        }
    }

    private var isRunning: Bool {
        if started, case .running = model.phase { return true }
        return false
    }

    // MARK: Sections

    private var intro: some View {
        VStack(alignment: .leading, spacing: 16) {
            Text(title).font(.headline)
            Text("Die Splats werden an den Keyframes nachtrainiert: Farben, Formen und Kanten werden schärfer. Das iPhone wird dabei warm; die App bitte im Vordergrund lassen.")
                .font(.subheadline)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            Picker("Dauer", selection: $seconds) {
                Text("30 s").tag(30.0)
                Text("1 min").tag(60.0)
                Text("3 min").tag(180.0)
            }
            .pickerStyle(.segmented)
            PrimaryActionButton(title: "Feinschliff starten") {
                started = true
                model.start(seconds: seconds)
            }
        }
        .padding(16)
        .background(Color(.secondarySystemGroupedBackground), in: .rect(cornerRadius: Theme.cardRadius))
    }

    @ViewBuilder
    private var status: some View {
        switch model.phase {
        case .running(let progress):
            VStack(spacing: 16) {
                ProgressView(value: progress?.fraction ?? 0)
                    .progressViewStyle(.linear)
                HStack(spacing: 10) {
                    StatTile(value: "\(progress?.step ?? 0)", label: "Schritte")
                    StatTile(value: Self.clock(progress?.seconds ?? 0), label: "Zeit")
                    StatTile(value: progress.map { $0.backend == .metal ? "GPU" : "CPU" } ?? "…", label: "Rechner")
                }
                Group {
                    if let progress, progress.phase == .aligning {
                        Text("Kamerapositionen abgleichen …")
                    } else if let progress, progress.phase == .rebuilding {
                        Text("Splats in höherer Auflösung setzen … \(Int(progress.fraction * 100)) %")
                    } else if let progress {
                        Text("Fehler \(progress.loss, format: .number.precision(.fractionLength(4)))")
                    } else {
                        Text("Keyframes werden geladen …")
                    }
                }
                .font(.footnote.monospacedDigit())
                .foregroundStyle(.secondary)
                Button("Abbrechen und Stand behalten", role: .cancel) { model.cancel() }
                    .buttonStyle(.bordered)
            }
        case .finished(let summary):
            VStack(spacing: 16) {
                Image(systemName: summary.cancelled ? "checkmark.circle" : "checkmark.circle.fill")
                    .font(.system(size: 48))
                    .foregroundStyle(.tint)
                Text(summary.cancelled ? "Abgebrochen, Stand gespeichert" : "Fertig")
                    .font(.headline)
                Text("\(summary.steps) Schritte in \(Self.clock(summary.seconds)) auf \(summary.backend == .metal ? "GPU" : "CPU"), \(summary.splatsAfter) Splats\(summary.workingWidth.map { ", \($0) px" } ?? "")")
                    .font(.subheadline)
                    .foregroundStyle(.secondary)
                    .multilineTextAlignment(.center)
                if let loops = summary.poseLoops, let shift = summary.poseShift, loops > 0 {
                    Text("Kamerapositionen korrigiert: \(loops) Überschneidungen, bis \(Int((shift * 100).rounded())) cm")
                        .font(.footnote).foregroundStyle(.secondary).multilineTextAlignment(.center)
                }
                if let note = summary.gpuNote {
                    Text(note).font(.footnote).foregroundStyle(.secondary).multilineTextAlignment(.center)
                }
                PrimaryActionButton(title: "Ergebnis ansehen") {
                    if let url = ScanRefiner.result(in: model.scan) { onView(url) }
                    dismiss()
                }
            }
        case .failed(let message):
            ContentUnavailableView {
                Label("Feinschliff nicht möglich", systemImage: "exclamationmark.triangle")
            } description: {
                Text(message)
            }
        }
    }

    private static func clock(_ seconds: Double) -> String {
        let s = Int(seconds.rounded())
        return String(format: "%d:%02d", s / 60, s % 60)
    }
}

private struct StatTile: View {
    let value: String
    let label: LocalizedStringKey

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(value).font(.headline).monospacedDigit().contentTransition(.numericText())
            Text(label).font(.caption).foregroundStyle(.secondary)
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color(.secondarySystemGroupedBackground), in: .rect(cornerRadius: Theme.cardRadius))
        .accessibilityElement(children: .combine)
    }
}
