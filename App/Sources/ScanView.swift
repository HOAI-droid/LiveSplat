import ARKit
import LiveSplatCore
import MetalKit
import RealityKit
import SwiftUI

/// Bridges ARCaptureSession's background status callbacks to SwiftUI.
@MainActor @Observable
final class CaptureController {
    private(set) var status = CaptureStatus() {
        didSet {
            if status.phase == .recording, recordingStarted == nil { recordingStarted = .now }
        }
    }
    /// Start of the recording phase, for the elapsed-time display.
    private(set) var recordingStarted: Date?

    @ObservationIgnored private(set) var capture: ARCaptureSession!
    /// Draws the instant splats over the camera image; nil without Metal.
    @ObservationIgnored let splatRenderer = try? MetalSplatRenderer()
    /// Newest splat update; older ones still being prepared are dropped.
    @ObservationIgnored private var splatGeneration = 0

    init() {
        capture = ARCaptureSession(onStatus: { [weak self] status in
            Task { @MainActor [weak self] in self?.status = status }
        }, onSplats: { [weak self] cloud in
            Task { @MainActor [weak self] in
                guard let self else { return }
                splatGeneration += 1
                let generation = splatGeneration
                // Chunking and packing take milliseconds per 100k splats: not on the main thread.
                let prepared = await Task.detached(priority: .utility) { PreparedSplats(cloud) }.value
                guard generation == splatGeneration else { return }
                try? splatRenderer?.load(prepared)
            }
        })
    }
}

struct ScanView: View {
    let request: ScanRequest
    @Environment(\.dismiss) private var dismiss
    @State private var controller = CaptureController()
    @State private var startError: String?
    @State private var showSplats = true

    var body: some View {
        ZStack {
            ARCameraView(session: controller.capture.session)
                .ignoresSafeArea()
            if showSplats, let renderer = controller.splatRenderer {
                ARSplatOverlay(session: controller.capture.session, renderer: renderer)
                    .ignoresSafeArea()
                    .allowsHitTesting(false)
                    .transition(.opacity)
            }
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
            GlassIconButton(symbol: showSplats ? "cube.transparent.fill" : "cube.transparent",
                            label: showSplats ? "Splats ausblenden" : "Splats einblenden",
                            isOn: showSplats) {
                withAnimation(.easeInOut(duration: 0.2)) { showSplats.toggle() }
            }
            .disabled(controller.splatRenderer == nil)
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
                    MetricCard(value: controller.status.splats.formatted(.number.notation(.compactName)), label: "Splats", symbol: "circle.hexagongrid")
                    if request.liveTraining {
                        MetricCard(value: "\(controller.status.trainingSteps)", label: "Training", symbol: "sparkles")
                    }
                }
                if let note = controller.status.depthBackendNote {
                    // Shown so a device test reveals when the GPU path is not used.
                    Text("Tiefe auf der CPU: \(note)")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .lineLimit(2)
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

    private var phaseText: LocalizedStringKey {
        switch controller.status.phase {
        case .idle, .warmingUp: "Belichtung wird eingestellt"
        case .recording: "Aufnahme"
        case .finishing: "Speichern"
        case .finished: "Fertig"
        case .failed: "Fehler"
        }
    }

    /// Hint from the scan advisor; before recording starts, tracking problems.
    private var currentHint: ScanHint? {
        if let hint = controller.status.hint { return hint }
        switch controller.status.tracking {
        case .excessiveMotion: return .slowDown
        case .insufficientFeatures: return .moreTexture
        case .relocalizing, .notAvailable: return .trackingLost
        case .initializing, .normal: return nil
        }
    }

    private var hint: LocalizedStringKey? {
        if let startError { return LocalizedStringKey(startError) }
        if let hint = currentHint { return hint.text }
        if controller.status.droppedKeyframes > 0 { return "Speichern kommt nicht nach, bitte langsamer" }
        return nil
    }

    private var hintSymbol: String {
        if startError != nil { return "exclamationmark.triangle" }
        return currentHint?.symbol ?? "tortoise"
    }

    private func start() {
        UIApplication.shared.isIdleTimerDisabled = true
        let version = Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String ?? "?"
        do {
            try controller.capture.start(mode: request.mode, quality: request.quality, directory: request.directory, appVersion: version,
                                         liveTraining: request.liveTraining)
        } catch {
            startError = error.localizedDescription
        }
    }
}

extension ScanHint {
    var text: LocalizedStringKey {
        switch self {
        case .trackingLost: "Position verloren, zurück zu einer bekannten Stelle"
        case .slowDown: "Langsamer bewegen"
        case .moreLight: "Wenig Licht: Licht einschalten oder langsamer bewegen"
        case .moreTexture: "Zu wenig Struktur im Bild"
        case .tooClose: "Etwas mehr Abstand halten"
        case .tooFar: "Näher herangehen"
        case .keepMoving: "Weitergehen, neue Bereiche aufnehmen"
        }
    }

    var symbol: String {
        switch self {
        case .trackingLost: "location.slash"
        case .slowDown: "tortoise"
        case .moreLight: "lightbulb"
        case .moreTexture: "square.grid.3x3.square"
        case .tooClose: "arrow.down.left.and.arrow.up.right"
        case .tooFar: "arrow.up.left.and.arrow.down.right"
        case .keepMoving: "figure.walk"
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

/// Instant splats over the camera image. Each frame takes the camera of the
/// current ARFrame for the screen orientation, so splats stay locked to the
/// scene. Transparent background; the camera view lies underneath.
struct ARSplatOverlay: UIViewRepresentable {
    let session: ARSession
    let renderer: MetalSplatRenderer

    func makeCoordinator() -> Coordinator { Coordinator(session: session, renderer: renderer) }

    func makeUIView(context: Context) -> MTKView {
        let view = MTKView(frame: .zero, device: renderer.device)
        view.colorPixelFormat = MetalSplatRenderer.colorPixelFormat
        view.clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
        view.isOpaque = false
        view.layer.isOpaque = false
        view.backgroundColor = .clear
        view.preferredFramesPerSecond = 60
        view.delegate = context.coordinator
        return view
    }

    func updateUIView(_ view: MTKView, context: Context) {}

    @MainActor
    final class Coordinator: NSObject, @preconcurrency MTKViewDelegate {
        let session: ARSession
        let renderer: MetalSplatRenderer
        let queue: (any MTLCommandQueue)?

        init(session: ARSession, renderer: MetalSplatRenderer) {
            self.session = session
            self.renderer = renderer
            queue = renderer.device.makeCommandQueue()
        }

        func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

        func draw(in view: MTKView) {
            guard let queue, let frame = session.currentFrame, let pass = view.currentRenderPassDescriptor,
                  let drawable = view.currentDrawable, let commandBuffer = queue.makeCommandBuffer() else { return }
            let orientation = view.window?.windowScene?.effectiveGeometry.interfaceOrientation ?? .portrait
            let camera = Self.renderCamera(frame.camera, orientation: orientation, viewport: view.bounds.size, drawable: view.drawableSize)
            renderer.encode(into: commandBuffer, pass: pass, camera: camera)
            commandBuffer.present(drawable)
            commandBuffer.commit()
        }

        /// Pinhole camera matching ARKit's projection for the viewport
        /// (aspect fill, as the camera view shows it), in drawable pixels.
        /// From the OpenGL projection P: fx = P00 W / 2, fy = P11 H / 2,
        /// cx = (1 - P20) W / 2, cy = (1 + P21) H / 2.
        static func renderCamera(_ camera: ARCamera, orientation: UIInterfaceOrientation, viewport: CGSize, drawable: CGSize) -> RenderCamera {
            let p = camera.projectionMatrix(for: orientation, viewportSize: viewport, zNear: 0.05, zFar: 50)
            let w = Float(drawable.width), h = Float(drawable.height)
            let intrinsics = CameraIntrinsics(
                fx: p.columns.0.x * w / 2, fy: p.columns.1.y * h / 2,
                cx: (1 - p.columns.2.x) * w / 2, cy: (1 + p.columns.2.y) * h / 2,
                width: Int(w), height: Int(h))
            let pose = Pose(camera.viewMatrix(for: orientation).inverse)
            return RenderCamera(pose: pose, intrinsics: intrinsics, near: 0.05)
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
