import LiveSplatCore
import SwiftUI

/// How long the splats are trained after a scan.
enum ComputeQuality: String, CaseIterable, Identifiable {
    case quick, standard, high
    static let storageKey = "compute.quality"

    var id: String { rawValue }
    var seconds: Double {
        switch self {
        case .quick: 120
        case .standard: 300
        case .high: 900
        }
    }
    var title: LocalizedStringKey {
        switch self {
        case .quick: "Schnell (2 min)"
        case .standard: "Standard (5 min)"
        case .high: "Hoch (15 min)"
        }
    }
    /// Extra time for a finished model.
    var sharpenTitle: LocalizedStringKey {
        switch self {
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

    init(scan: URL) { self.scan = scan }

    /// `continuing`: train the finished model further instead of starting over.
    func start(seconds: Double, continuing: Bool) {
        guard !started else { return }
        started = true
        let mode = ScanDatasetReader.mode(root: scan) ?? .room
        let control = control, scan = scan
        Task.detached(priority: .userInitiated) { [weak self] in
            do {
                var parameters = ScanReconstructor.Parameters()
                parameters.seconds = seconds
                parameters.previewEvery = 6
                parameters.hidePeople = HidePeople.isOn
                parameters.beforeStep = { control.proceed() }
                parameters.depth = .best(parameters: DepthUpsampler.Parameters(maxDepth: mode.maxDepthMeters))
                let report: (ScanReconstructor.Progress) -> Bool = { progress in
                    let picture = progress.preview.flatMap { UIImage($0, quarterTurns: progress.previewTurns) }
                    Task { @MainActor [weak self] in self?.report(progress, picture) }
                    return control.proceed()
                }
                let reconstructor = ScanReconstructor(scan: scan, parameters: parameters)
                let summary = continuing ? try reconstructor.continueTraining(progress: report) : try reconstructor.run(progress: report)
                await self?.finish(.finished(summary))
            } catch {
                await self?.finish(.failed(String(describing: error)))
            }
        }
    }

    func setPaused(_ value: Bool) { control.setPaused(value) }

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

    private func finish(_ phase: Phase) {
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
            model.start(seconds: quality.seconds, continuing: continuing)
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
                    Text("noch \(Self.clock(quality.seconds - model.progress.seconds))")
                } else {
                    Text("Bitte die App geöffnet lassen")
                }
            }
            .font(.footnote.monospacedDigit())
            .foregroundStyle(.secondary)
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
