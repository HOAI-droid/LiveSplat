import LiveSplatCore
import SwiftUI

/// How long the splats are trained after a scan.
enum ComputeQuality: String, CaseIterable, Identifiable {
    /// `quick` opens the model early, the rest of the training follows while
    /// one looks at it (E93, E94). `automatic`: rounds until another one
    /// hardly helps (E81), else a fixed time.
    case quick, automatic, standard, high
    /// Not the key from before E93: `quick` is the default for everyone.
    static let storageKey = "compute.duration"

    var id: String { rawValue }
    /// Training time; for automatic the longest it can take.
    var seconds: Double {
        switch self {
        case .automatic: Self.rounds.first.seconds + Double(Self.rounds.maxRounds - 1) * Self.rounds.round.seconds
        case .quick: 90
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
        self == .automatic ? "Automatisch" : RunReport.clock(seconds)
    }
    var title: LocalizedStringKey {
        switch self {
        case .automatic: "Automatisch"
        case .quick: "Schnell (1½ min)"
        case .standard: "Standard (5 min)"
        case .high: "Hoch (15 min)"
        }
    }
    /// Extra time for a finished model.
    var sharpenTitle: LocalizedStringKey {
        switch self {
        case .automatic: "Bis es nichts mehr bringt"
        case .quick: "+1½ min"
        case .standard: "+5 min"
        case .high: "+15 min"
        }
    }
    /// Below the choice on the start screen.
    var explanation: LocalizedStringKey {
        self == .quick ? "Das Modell öffnet sich früh. Während du dich umsiehst, rechnet das iPhone weiter, bis es auch für den Export gut ist."
            : "Länger heißt schärfer. Das iPhone wird dabei warm."
    }
}

/// Whether people are left out of the model (E67).
enum HidePeople {
    static let storageKey = "compute.hidePeople"
    static var isOn: Bool { UserDefaults.standard.object(forKey: storageKey) as? Bool ?? true }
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
    /// The splats in 3D, as soon as there is something worth seeing (E89).
    private(set) var live: LiveModel?
    private(set) var stopping = false
    @ObservationIgnored private var control = RunControl()
    @ObservationIgnored private var started = false
    @ObservationIgnored private var closed = false
    @ObservationIgnored private var recorder: RunRecorder?
    /// Report of this run, once it has ended.
    private(set) var report: RunReport?

    init(scan: URL) { self.scan = scan }

    /// `continuing`: train the finished model further instead of starting over.
    func start(_ quality: ComputeQuality, continuing: Bool) {
        guard !started else { return }
        started = true
        let mode = ScanDatasetReader.mode(root: scan) ?? .room
        let scan = scan
        let version = Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String ?? "?"
        let photos = try? ScanDatasetReader.frames(root: scan).count
        let recorder = RunRecorder(scan: scan, setup: .init(app: version, mode: mode, photos: photos, quality: quality.reportName, continuing: continuing))
        self.recorder = recorder
        // Time in which someone moves through the model is not computing time.
        let control = RunControl { recorder.setHeld($0) }
        self.control = control
        Task.detached(priority: .userInitiated) { [weak self] in
            // Two trainings at once would not fit into the memory.
            await BackgroundTrainer.shared.stop()
            do {
                var parameters = ScanReconstructor.Parameters()
                quality.apply(to: &parameters)
                parameters.previewEvery = 6
                // A finished model can be looked at right away.
                parameters.modelAfter = continuing ? 0 : LiveModel.after
                parameters.hidePeople = HidePeople.isOn
                parameters.preparation = ScanPreparation.take(for: scan)
                parameters.beforeStep = { control.proceed() }
                parameters.depth = .best(parameters: DepthUpsampler.Parameters(maxDepth: mode.maxDepthMeters))
                var starts: LiveModel.Starts?
                let report: (ScanReconstructor.Progress) -> Bool = { progress in
                    recorder.update(progress)
                    if let model = progress.model, starts == nil {
                        let cameras = ((try? ScanDatasetReader.frames(root: scan)) ?? []).map(\.cameraToWorld)
                        starts = OrbitCamera.starts(in: model.outline(), mode: mode, cameras: cameras)
                    }
                    let places = starts
                    let picture = progress.preview.flatMap { UIImage($0, quarterTurns: progress.previewTurns) }
                    Task { @MainActor [weak self] in self?.report(progress, picture, places, mode) }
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

    /// The view is gone: the viewer that opens next needs the memory.
    func close() {
        stop()
        closed = true
        live?.renderer.unload()
        (live, preview) = (nil, nil)
    }

    /// Ends the training; the result so far is written.
    func stop() {
        stopping = true
        control.stop()
    }

    /// Someone moves: the training waits, so that the picture stays smooth.
    func looking(seconds: Double = 0.4) { control.hold(seconds) }

    private func report(_ progress: ScanReconstructor.Progress, _ picture: UIImage?, _ starts: LiveModel.Starts?, _ mode: ScanMode) {
        guard phase == .running else { return }
        self.progress = progress
        // Large, and not needed twice.
        self.progress.preview = nil
        self.progress.model = nil
        if let picture { preview = picture }
        guard let model = progress.model, let starts else { return }
        guard !closed else { return }
        // Without a view in 3D the pictures go on.
        if live == nil { live = try? LiveModel(starts: starts, walks: mode == .room) }
        live?.show(model)
    }

    private func finish(_ phase: Phase, _ report: RunReport) {
        self.report = report
        if case .finished(let summary) = phase, summary.keptOld != true, let data = preview?.jpegData(compressionQuality: 0.85) {
            try? data.write(to: scan.appendingPathComponent(ScanSummary.previewFile), options: .atomic)
        }
        self.phase = phase
    }
}

/// Trains the model in the viewer further while someone looks at it (E94):
/// whenever nobody moves, until it is good enough for an export.
@MainActor @Observable
final class BackgroundTrainer {
    static let shared = BackgroundTrainer()

    /// Why it waits, besides someone who moves.
    enum Pause { case app, room, export }

    /// The scan it works on, or worked on last.
    private(set) var scan: URL?
    private(set) var isRunning = false
    /// 0...1, and the seconds of training to come.
    private(set) var fraction = 0.0
    private(set) var remaining = 0.0
    /// Someone moves, or the phone is hot or saves its battery.
    private(set) var isWaiting = false
    private(set) var isThrottled = false
    /// The model of `scan` is ready for an export.
    private(set) var isComplete = false
    /// Grows with every better model it has written.
    private(set) var replaced = 0
    private var pauses: Set<Pause> = []
    /// No other model may take the place of the one that is just written to a file.
    var exporting: Bool { pauses.contains(.export) }

    @ObservationIgnored private var control = RunControl()
    @ObservationIgnored private var recorder: RunRecorder?
    @ObservationIgnored private var work: Task<Void, Never>?

    /// Goes on with the model of `scan` if it still lacks training.
    func start(_ scan: URL) async {
        await stop()
        guard !Task.isCancelled else { return }
        self.scan = scan
        isComplete = false
        guard let (seconds, planned) = BackgroundTraining.begin(scan) else {
            // Something may still be missing that this phone has no memory for.
            isComplete = ScanReconstructor.canContinue(scan) && BackgroundTraining.missing(scan) == nil
            return
        }
        let mode = ScanDatasetReader.mode(root: scan), photos = try? ScanDatasetReader.frames(root: scan).count
        let recorder = RunRecorder(scan: scan, setup: .init(app: Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String ?? "?", mode: mode,
                                                            photos: photos, quality: BackgroundTraining.reportName, continuing: true))
        let control = RunControl { [weak self] held in
            recorder.setHeld(held)
            Task { @MainActor in self?.isWaiting = held }
        }
        (self.recorder, self.control) = (recorder, control)
        (fraction, remaining, isRunning, isWaiting) = (0, seconds, true, false)
        applyPause()
        work = Task.detached(priority: .utility) { [weak self] in
            var parameters = planned
            parameters.beforeStep = {
                // One step every two seconds lets the phone cool down.
                let throttled = BackgroundTraining.shouldRest
                if throttled { control.hold(2) }
                Task { @MainActor in self?.throttle(throttled) }
                control.proceed()
            }
            do {
                let summary = try ScanReconstructor(scan: scan, parameters: parameters).continueTraining { progress in
                    recorder.update(progress)
                    if progress.phase == .training { Task { @MainActor in self?.report(progress.fraction, of: seconds) } }
                    return control.proceed()
                }
                let done = !summary.cancelled && summary.note == nil
                if done { try? BackgroundTraining.complete(scan) }
                recorder.finish(.finished(summary))
                await self?.finish(better: summary.keptOld != true, complete: done)
            } catch ScanReconstructor.ReconstructError.cancelled {
                recorder.finish(.cancelled)
                await self?.finish(better: false, complete: false)
            } catch {
                recorder.finish(.failed(String(describing: error)))
                await self?.finish(better: false, complete: false)
            }
        }
    }

    /// Someone moves for at least so many seconds: the picture has to stay smooth.
    func looking(_ seconds: Double) {
        if isRunning { control.hold(seconds) }
    }

    func setPaused(_ value: Bool, by reason: Pause) {
        if value { pauses.insert(reason) } else { pauses.remove(reason) }
        applyPause()
    }

    private func applyPause() {
        control.setPaused(!pauses.isEmpty)
        recorder?.setPaused(!pauses.isEmpty)
        if isRunning, let scan { BackgroundTraining.setRunning(!pauses.contains(.app), scan) }
        // Others turn it back on when they are done.
        if isRunning, pauses.isEmpty { UIApplication.shared.isIdleTimerDisabled = true }
    }

    /// The viewer of `scan` closes: what was gained so far is still written.
    func leave(_ scan: URL) {
        guard self.scan == scan else { return }
        control.stop()
        pauses = []
        UIApplication.shared.isIdleTimerDisabled = false
    }

    /// Ends it and waits until its files are written.
    func stop() async {
        control.stop()
        await work?.value
    }

    private func report(_ fraction: Double, of seconds: Double) {
        self.fraction = fraction
        remaining = seconds * (1 - fraction)
    }

    private func throttle(_ value: Bool) {
        if isThrottled != value { isThrottled = value }
    }

    private func finish(better: Bool, complete: Bool) {
        (isRunning, isWaiting, isThrottled, isComplete) = (false, false, false, complete)
        work = nil
        recorder = nil
        if let scan { BackgroundTraining.ended(scan) }
        if better { replaced += 1 }
        UIApplication.shared.isIdleTimerDisabled = false
    }
}

/// Small line in the viewer while the model still improves.
struct TrainingBadge: View {
    let training: BackgroundTrainer
    /// For a moment after the end.
    @State private var showsDone = false

    var body: some View {
        HStack {
            if training.isRunning {
                HStack(spacing: 8) {
                    ZStack {
                        Circle().stroke(.white.opacity(0.25), lineWidth: 2.5)
                        Circle().trim(from: 0, to: min(max(training.fraction, 0.02), 1))
                            .stroke(Theme.accent, style: StrokeStyle(lineWidth: 2.5, lineCap: .round))
                            .rotationEffect(.degrees(-90))
                    }
                    .frame(width: 14, height: 14)
                    Text(status)
                }
                .badge()
            } else if showsDone {
                Label("Fertig, auch für den Export", systemImage: "checkmark.circle.fill")
                    .badge()
            }
            Spacer(minLength: 0)
        }
        .animation(.smooth, value: training.isRunning)
        .task(id: training.isRunning) {
            guard !training.isRunning, training.isComplete, training.fraction > 0 else { return showsDone = false }
            showsDone = true
            try? await Task.sleep(for: .seconds(4))
            withAnimation { showsDone = false }
        }
        .accessibilityElement(children: .combine)
    }

    private var status: LocalizedStringKey {
        if training.isThrottled { return "Wird langsam weiter gerechnet, damit das iPhone abkühlt oder Strom spart" }
        let time = RunReport.clock(training.remaining)
        return training.isWaiting ? "Wartet, solange du dich bewegst · noch \(time)" : "Wird im Hintergrund schärfer · noch \(time)"
    }
}

private extension View {
    func badge() -> some View {
        font(.caption.monospacedDigit())
            .padding(.horizontal, 12)
            .padding(.vertical, 7)
            .glassEffect(.regular, in: .capsule)
            .transition(.opacity)
    }
}

/// The splats of a running training on the screen (E89).
@MainActor @Observable
final class LiveModel {
    typealias Starts = (inside: OrbitCamera?, outside: OrbitCamera)
    /// Seconds of training before the first view.
    nonisolated static let after = 60.0

    let renderer: MetalSplatRenderer
    let starts: Starts
    /// Rooms are for walking, everything else is not.
    let walks: Bool
    var orbit: OrbitCamera
    var inside: Bool
    /// From the start, so that the model does not flash up before it falls (E90).
    var falling = FallingSplats.isOn
    /// Bumped with new splats, so that the resting view draws once more.
    private(set) var version = 0

    init(starts: Starts, walks: Bool) throws {
        renderer = try MetalSplatRenderer()
        self.starts = starts
        self.walks = walks
        inside = starts.inside != nil
        orbit = starts.inside ?? starts.outside
    }

    func show(_ model: PreparedSplats) {
        guard (try? renderer.load(model)) != nil else { return } // no memory: the last ones stay
        version += 1
    }

    func reset() { orbit = (inside ? starts.inside : nil) ?? starts.outside }
}

/// Look around in the model while it is still being computed.
private struct LiveModelView<Heading: View, Panel: View>: View {
    @Bindable var live: LiveModel
    /// Someone moves for at least so many seconds.
    var onMove: (Double) -> Void
    @ViewBuilder var heading: Heading
    @ViewBuilder var panel: Panel

    @State private var walk = SIMD2<Float>.zero
    @State private var destination: SIMD3<Float>?

    var body: some View {
        ZStack {
            MetalSplatView(renderer: live.renderer, orbit: $live.orbit, version: live.version, inside: live.inside,
                           walk: walk, destination: $destination, falling: $live.falling, onDoubleTap: live.reset)
                .ignoresSafeArea()
                .accessibilityLabel(Text("Modell in 3D, wird noch berechnet"))
            VStack(spacing: 12) {
                heading
                Spacer(minLength: 0)
                HStack(alignment: .bottom) {
                    if live.walks, live.inside { WalkStick(value: $walk) }
                    Spacer(minLength: 0)
                    VStack(spacing: 10) {
                        if live.starts.inside != nil {
                            GlassIconButton(symbol: live.inside ? "rotate.3d" : live.walks ? "figure.walk" : "figure.stand",
                                            label: live.inside ? "Von außen ansehen" : "Im Raum umsehen") {
                                live.inside.toggle()
                                live.reset()
                            }
                        }
                        GlassIconButton(symbol: "scope", label: "Ansicht zurücksetzen", action: live.reset)
                    }
                }
                panel
            }
            .padding(.horizontal, 16)
            .padding(.bottom, 8)
        }
        .onChange(of: live.orbit) { onMove(0.4) }
        .onAppear {
            if live.falling { onMove(Double(SplatEntrance.duration) + 0.3) }
        }
    }
}

/// Shown right after a scan: aligns the cameras, sets and trains the splats,
/// lets one look at them in 3D meanwhile, then opens the viewer.
struct ReconstructView: View {
    let title: String
    let quality: ComputeQuality
    let continuing: Bool
    /// Called with the finished file, or nil when nothing was computed, and
    /// with the view someone had on it.
    var onDone: (URL?, ViewerStart?) -> Void

    @State private var model: ReconstructModel
    @State private var showsReport = false
    @Environment(\.dismiss) private var dismiss
    @Environment(\.scenePhase) private var scenePhase

    init(request: ReconstructRequest, onDone: @escaping (URL?, ViewerStart?) -> Void) {
        title = request.title
        quality = request.quality
        continuing = request.continuing
        self.onDone = onDone
        _model = State(initialValue: ReconstructModel(scan: request.scan))
    }

    var body: some View {
        ZStack {
            // Stays until the viewer takes over with the same view.
            if let live = model.live, model.phase == .running || goesOn(model.phase) {
                LiveModelView(live: live, onMove: { model.looking(seconds: $0) }) {
                    heading
                        .padding(.horizontal, 18)
                        .padding(.vertical, 8)
                        .glassEffect(.regular, in: .capsule)
                } panel: {
                    livePanel
                }
                .transition(.opacity)
            } else {
                VStack(spacing: 20) {
                    heading.padding(.top, 12)
                    picture
                    switch model.phase {
                    case .running: running
                    case .finished(let summary): finished(summary)
                    case .failed(let message): failed(message)
                    }
                }
                .padding(.horizontal, Theme.screenPadding)
                .padding(.bottom, 12)
            }
        }
        .animation(.smooth, value: model.live == nil)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(Color.black.ignoresSafeArea())
        .environment(\.colorScheme, .dark)
        .onAppear {
            UIApplication.shared.isIdleTimerDisabled = true
            model.start(quality, continuing: continuing)
        }
        .onDisappear {
            model.close()
            UIApplication.shared.isIdleTimerDisabled = false
        }
        // Already when leaving, not only in the background: the running GPU step still has to end.
        .onChange(of: scenePhase) { _, phase in model.setPaused(phase != .active) }
        .onChange(of: model.phase) { _, phase in
            UIApplication.shared.isIdleTimerDisabled = phase == .running
            if goesOn(phase) { done() }
        }
        .sheet(isPresented: $showsReport) {
            if let report = model.report { ReportView(reports: [report]) }
        }
        .sensoryFeedback(.success, trigger: model.phase) { _, phase in
            if case .finished = phase { true } else { false }
        }
    }

    /// Without a problem to report it goes straight to the result.
    private func goesOn(_ phase: ReconstructModel.Phase) -> Bool {
        guard case .finished(let summary) = phase else { return false }
        return summary.note == nil && summary.peopleNote == nil && summary.keptOld != true
    }

    // MARK: Parts

    private var heading: some View {
        VStack(spacing: 2) {
            Text(title).font(.headline)
            Text(continuing ? "Modell nachschärfen" : "Splats berechnen").font(.subheadline).foregroundStyle(.secondary)
        }
    }

    /// Below the model while it is still being computed (E89).
    private var livePanel: some View {
        VStack(alignment: .leading, spacing: 10) {
            ProgressView(value: min(max(model.progress.fraction, 0), 1))
                .tint(Theme.accent)
            HStack {
                Text("\(model.progress.splats.formatted()) Splats")
                Spacer()
                Text(remaining)
            }
            .font(.footnote.monospacedDigit())
            .foregroundStyle(.secondary)
            Text(liveNote).font(.footnote).foregroundStyle(.secondary)
            finishButton
        }
        .padding(14)
        .glassEffect(.regular, in: .rect(cornerRadius: Theme.cardRadius))
    }

    private var liveNote: LocalizedStringKey {
        if continuing { return "Das ist das bisherige Modell. Es wird ersetzt, sobald das neue besser ist. Solange du dich bewegst, wartet die Berechnung." }
        if let round = model.progress.round, round > 1 {
            return "Runde \(round). Du siehst das beste Modell bis jetzt. Solange du dich bewegst, wartet die Berechnung."
        }
        return "Wird laufend schärfer. Solange du dich bewegst, wartet die Berechnung."
    }

    private var remaining: LocalizedStringKey {
        let time = Self.clock(quality.seconds - model.progress.seconds)
        return quality == .automatic ? "höchstens noch \(time)" : "noch \(time)"
    }

    private var finishButton: some View {
        Button(model.stopping ? "Wird gespeichert …" : "Jetzt fertigstellen") { model.stop() }
            .frame(maxWidth: .infinity)
            .buttonStyle(.bordered)
            .disabled(model.stopping)
    }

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
                    Text(remaining)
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
                finishButton
            } else {
                Button(continuing ? "Abbrechen" : "Später berechnen") {
                    model.stop()
                    onDone(nil, nil)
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
                onDone(nil, nil)
                dismiss()
            }
            .buttonStyle(.bordered)
        }
    }

    private func done() {
        onDone(ScanReconstructor.result(in: model.scan), model.live.map { ViewerStart(orbit: $0.orbit, inside: $0.inside) })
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
