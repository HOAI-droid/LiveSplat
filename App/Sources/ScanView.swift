import ARKit
import LiveSplatCore
import RealityKit
import SwiftUI

/// Bridges ARCaptureSession's background status callbacks to SwiftUI.
@MainActor @Observable
final class CaptureController {
    private(set) var status = CaptureStatus() {
        didSet {
            if status.blurryWindows > oldValue.blurryWindows { lastBlurryWindow = .now }
            if status.phase == .recording, recordingStarted == nil { recordingStarted = .now }
        }
    }
    /// When the selector last discarded a window because every frame was blurred.
    private(set) var lastBlurryWindow: Date?
    /// Start of the recording phase, for the elapsed-time display.
    private(set) var recordingStarted: Date?

    var recentlyBlurry: Bool {
        lastBlurryWindow.map { Date.now.timeIntervalSince($0) < 2 } ?? false
    }
    @ObservationIgnored private(set) var capture: ARCaptureSession!

    init() {
        capture = ARCaptureSession { [weak self] status in
            Task { @MainActor [weak self] in self?.status = status }
        }
    }
}

struct ScanView: View {
    let request: ScanRequest
    @Environment(\.dismiss) private var dismiss
    @State private var controller = CaptureController()
    @State private var startError: String?

    var body: some View {
        ZStack {
            ARCameraView(session: controller.capture.session)
                .ignoresSafeArea()
            VStack(spacing: 12) {
                topBar
                Spacer()
                if let hint {
                    HintCapsule(text: hint, symbol: hintSymbol)
                }
                bottomPanel
            }
            .padding(.horizontal, 16)
            .padding(.bottom, 8)
            .animation(.snappy, value: hint == nil)
        }
        // The camera image looks the same in light and dark mode; keep glass and text dark.
        .environment(\.colorScheme, .dark)
        .onAppear(perform: start)
        .onDisappear { UIApplication.shared.isIdleTimerDisabled = false }
        .onChange(of: controller.status.phase) { _, phase in
            if case .finished = phase { dismiss() }
        }
        .sensoryFeedback(.impact(weight: .light), trigger: controller.status.keyframes)
    }

    // MARK: Parts

    private var topBar: some View {
        HStack {
            GlassIconButton(symbol: "xmark", label: "Scan beenden") { stopOrClose() }
            Spacer()
            GlassCapsule {
                RecordingDot(active: controller.status.phase == .recording)
                if let started = controller.recordingStarted {
                    Text(timerInterval: started...Date.distantFuture, countsDown: false)
                        .frame(minWidth: 44)
                } else {
                    Text(phaseText)
                }
                Rectangle().fill(.white.opacity(0.3)).frame(width: 1, height: 16)
                Text("\(controller.status.keyframes) Keyframes")
                    .contentTransition(.numericText())
            }
            .animation(.snappy, value: controller.status.keyframes)
            Spacer()
            // Balances the close button so the capsule stays centred.
            Color.clear.frame(width: 44, height: 44)
        }
    }

    @ViewBuilder
    private var bottomPanel: some View {
        switch controller.status.phase {
        case .failed(let message):
            VStack(spacing: 14) {
                Label(message, systemImage: "exclamationmark.triangle.fill")
                    .font(.subheadline)
                Button("Schließen") { dismiss() }
                    .buttonStyle(.glassProminent)
                    .tint(Theme.accent)
            }
            .padding(18)
            .frame(maxWidth: .infinity)
            .glassEffect(.regular, in: .rect(cornerRadius: Theme.cardRadius))
        case .finishing, .finished:
            HStack(spacing: 12) {
                ProgressView()
                Text("Speichern …").font(.headline)
            }
            .frame(maxWidth: .infinity, minHeight: 64)
            .glassEffect(.regular, in: .rect(cornerRadius: Theme.cardRadius))
            .padding(.bottom, 26)
        default:
            VStack(spacing: 22) {
                HStack(spacing: 10) {
                    MetricCard(value: "\(controller.status.keyframes)", label: "Keyframes", symbol: "photo.stack")
                    MetricCard(value: controller.status.startPoints.formatted(.number.notation(.compactName)), label: "Startpunkte", symbol: "circle.grid.3x3")
                }
                ShutterStopButton { controller.capture.stop() }
                    .disabled(controller.status.phase != .recording)
            }
        }
    }

    private func stopOrClose() {
        switch controller.status.phase {
        case .recording, .warmingUp: controller.capture.stop()
        default: dismiss()
        }
    }

    private var hintSymbol: String {
        if startError != nil { return "exclamationmark.triangle" }
        switch controller.status.tracking {
        case .insufficientFeatures: return "square.grid.3x3.square"
        case .relocalizing, .notAvailable: return "location.slash"
        default: return "tortoise"
        }
    }

    private var phaseText: LocalizedStringKey {
        switch controller.status.phase {
        case .idle, .warmingUp: "Belichtung wird eingestellt"
        case .recording: "Aufnahme"
        case .finishing: "Speichern"
        case .finished: "Fertig"
        case .failed: "Fehler"
        }
    }

    private var hint: LocalizedStringKey? {
        if let startError { return LocalizedStringKey(startError) }
        switch controller.status.tracking {
        case .excessiveMotion: return "Langsamer bewegen"
        case .insufficientFeatures: return "Zu wenig Struktur im Bild"
        case .relocalizing: return "Position wird wiedergefunden …"
        case .notAvailable: return "Tracking nicht verfügbar"
        case .initializing, .normal: break
        }
        if controller.recentlyBlurry {
            return "Bilder unscharf, langsamer bewegen"
        }
        if controller.status.droppedKeyframes > 0 {
            return "Speichern kommt nicht nach, bitte langsamer"
        }
        return nil
    }

    private func start() {
        UIApplication.shared.isIdleTimerDisabled = true
        let version = Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String ?? "?"
        do {
            try controller.capture.start(mode: request.mode, quality: request.quality, directory: request.directory, appVersion: version)
        } catch {
            startError = error.localizedDescription
        }
    }
}

/// Red dot that pulses while recording.
private struct RecordingDot: View {
    let active: Bool

    var body: some View {
        Circle()
            .fill(active ? Theme.recording : Color.white.opacity(0.5))
            .frame(width: 10, height: 10)
            .phaseAnimator([1.0, 0.35]) { dot, opacity in
                dot.opacity(active ? opacity : 1)
            } animation: { _ in .easeInOut(duration: 0.8) }
    }
}

/// Camera image of the running ARSession, drawn by RealityKit.
struct ARCameraView: UIViewRepresentable {
    let session: ARSession

    func makeUIView(context: Context) -> ARView {
        let view = ARView(frame: .zero, cameraMode: .ar, automaticallyConfigureSession: false)
        view.session = session
        view.renderOptions = [.disableMotionBlur, .disableDepthOfField, .disablePersonOcclusion, .disableGroundingShadows, .disableHDR, .disableCameraGrain, .disableAREnvironmentLighting]
        return view
    }

    func updateUIView(_ view: ARView, context: Context) {}
}
