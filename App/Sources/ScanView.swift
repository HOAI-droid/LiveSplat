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
        }
    }
    /// When the selector last discarded a window because every frame was blurred.
    private(set) var lastBlurryWindow: Date?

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
            VStack {
                statusBar
                Spacer()
                if let hint {
                    Text(hint)
                        .padding(10)
                        .background(.ultraThinMaterial, in: .capsule)
                }
                controls
            }
            .padding()
        }
        .onAppear(perform: start)
        .onDisappear { UIApplication.shared.isIdleTimerDisabled = false }
        .onChange(of: controller.status.phase) { _, phase in
            if case .finished = phase { dismiss() }
        }
    }

    private var statusBar: some View {
        HStack {
            Label(phaseText, systemImage: "circle.fill")
                .foregroundStyle(controller.status.phase == .recording ? Color.red : Color.secondary)
            Spacer()
            Text("\(controller.status.keyframes) Keyframes")
                .monospacedDigit()
        }
        .font(.headline)
        .padding(10)
        .background(.ultraThinMaterial, in: .rect(cornerRadius: 12))
    }

    private var controls: some View {
        Group {
            switch controller.status.phase {
            case .failed(let message):
                VStack {
                    Text(message)
                    Button("Schließen") { dismiss() }.buttonStyle(.borderedProminent)
                }
            case .finishing:
                ProgressView("Speichern …")
            default:
                Button {
                    controller.capture.stop()
                } label: {
                    Label("Scan beenden", systemImage: "stop.circle.fill")
                        .font(.title2)
                }
                .buttonStyle(.borderedProminent)
                .tint(.red)
            }
        }
        .padding(.top)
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
