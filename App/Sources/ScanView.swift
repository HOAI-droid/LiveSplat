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
    /// Draws the coverage dots over the camera image; nil without Metal.
    @ObservationIgnored let dotRenderer = try? MetalSplatRenderer()
    /// Newest update; older ones still being prepared are dropped.
    @ObservationIgnored private var generation = 0

    init() {
        capture = ARCaptureSession(onStatus: { [weak self] status in
            Task { @MainActor [weak self] in self?.status = status }
        }, onCoverage: { [weak self] cloud in
            Task { @MainActor [weak self] in
                guard let self else { return }
                generation += 1
                let current = generation
                let prepared = await Task.detached(priority: .utility) { PreparedSplats(cloud) }.value
                guard current == generation else { return }
                try? dotRenderer?.load(prepared)
            }
        })
    }
}

struct ScanView: View {
    let request: ScanRequest
    @Environment(\.dismiss) private var dismiss
    @State private var controller = CaptureController()
    @State private var startError: String?
    @State private var showCoverage = true
    @State private var referencePhoto: UIImage?

    var body: some View {
        ZStack {
            ARCameraView(session: controller.capture.session)
                .ignoresSafeArea()
            if showCoverage, let renderer = controller.dotRenderer {
                CoverageOverlay(session: controller.capture.session, renderer: renderer, origin: controller.status.origin)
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
                if controller.status.phase == .finding { findingPanel } else { bottomPanel }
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
            GlassIconButton(symbol: showCoverage ? "circle.grid.3x3.fill" : "circle.grid.3x3",
                            label: showCoverage ? "Abdeckung ausblenden" : "Abdeckung einblenden",
                            isOn: showCoverage) {
                withAnimation(.easeInOut(duration: 0.2)) { showCoverage.toggle() }
            }
            .disabled(controller.dotRenderer == nil)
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
                    MetricCard(value: "\(Int(controller.status.coverage * 100)) %", label: "gut erfasst", progress: Double(controller.status.coverage))
                }
                HStack(spacing: 14) {
                    legend(.open, "andere Richtung")
                    legend(.coarse, "näher, ruhiger")
                    legend(.good, "gut")
                }
                .font(.footnote)
                .foregroundStyle(.white.opacity(0.9))
                .shadow(radius: 4)
                .accessibilityElement(children: .combine)
                ShutterStopButton { controller.capture.stop() }
                    .disabled(controller.status.phase != .recording)
            }
        }
    }

    /// Continuing a scan: until its place is recognized (E84).
    private var findingPanel: some View {
        VStack(alignment: .leading, spacing: 12) {
            if let photo = referencePhoto {
                Image(uiImage: photo)
                    .resizable()
                    .scaledToFit()
                    .frame(maxWidth: .infinity, maxHeight: 180)
                    .clipShape(.rect(cornerRadius: 12))
            }
            HStack(spacing: 12) {
                ProgressView()
                Text(controller.status.recognized > 0 ? "Stelle erkannt, wird geprüft" : controller.status.searching ? "Suche den alten Scan" : "Alte Fotos werden geladen")
                    .font(.headline)
            }
            Text("Zeig langsam eine Stelle, die schon im Scan ist, wie auf dem Bild. Danach geht die Aufnahme von selbst weiter.")
                .font(.footnote)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
        .padding(18)
        .frame(maxWidth: .infinity, alignment: .leading)
        .glassEffect(.regular, in: .rect(cornerRadius: Theme.cardRadius))
    }

    /// What to do about dots of a color.
    private func legend(_ state: CoverageMap.State, _ text: LocalizedStringKey) -> some View {
        let c = CoverageMap.color(state)
        return HStack(spacing: 5) {
            Circle()
                .fill(Color(red: Double(c.x), green: Double(c.y), blue: Double(c.z)))
                .frame(width: 9, height: 9)
            Text(text).lineLimit(1).minimumScaleFactor(0.8)
        }
    }

    private func stopOrClose() {
        switch controller.status.phase {
        case .recording, .warmingUp: controller.capture.stop()
        case .finding:
            controller.capture.cancelFinding()
            dismiss()
        default: dismiss()
        }
    }

    private var phaseText: LocalizedStringKey {
        switch controller.status.phase {
        case .finding: "Ort suchen"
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
        if let reference = request.reference, let photo = UIImage(contentsOfFile: reference.path)?.preparingThumbnail(of: CGSize(width: 960, height: 720))?.cgImage {
            // Photos are stored as the sensor saw them.
            let turns: [UIImage.Orientation] = [.up, .right, .down, .left]
            referencePhoto = UIImage(cgImage: photo, scale: 1, orientation: turns[request.referenceTurns % 4])
        }
        let version = Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String ?? "?"
        // People and image features while the scan runs, so that the model is there sooner (E96).
        let preparation = ScanPreparation(scan: request.directory, detector: HidePeople.isOn ? .system : nil)
        ScanPreparation.keep(preparation)
        do {
            try controller.capture.start(mode: request.mode, quality: request.quality, directory: request.directory, appVersion: version,
                                         continuing: request.continuing, preparation: preparation)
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

/// Coverage dots over the camera image: orange, yellow and green as in
/// `CoverageMap`. Each frame takes the camera of the
/// current ARFrame for the screen orientation, so dots stay locked to the
/// scene. Transparent background; the camera view lies underneath.
struct CoverageOverlay: UIViewRepresentable {
    let session: ARSession
    let renderer: MetalSplatRenderer
    /// The session's world in the world of the dots (E84).
    var origin = Pose.identity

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

    func updateUIView(_ view: MTKView, context: Context) { context.coordinator.origin = origin }

    @MainActor
    final class Coordinator: NSObject, MTKViewDelegate {
        let session: ARSession
        let renderer: MetalSplatRenderer
        var origin = Pose.identity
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
            var camera = Self.renderCamera(frame.camera, orientation: orientation, viewport: view.bounds.size, drawable: view.drawableSize)
            camera.pose = origin * camera.pose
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

// MARK: Model in the real room (E83)

/// A model to look at in the room around the person, already in life size.
struct RoomModel: Identifiable {
    let id = UUID()
    var cloud: GaussianCloud
    var placement: ModelPlacement
    /// The person stands inside instead of in front of it.
    var isRoom: Bool
}

@MainActor @Observable
final class RoomModelController {
    var placement: ModelPlacement
    private(set) var ready = false
    private(set) var message: LocalizedStringKey?
    @ObservationIgnored let session = ARSession()
    @ObservationIgnored let renderer = try? MetalSplatRenderer()

    init(placement: ModelPlacement) { self.placement = placement }

    func start(_ cloud: GaussianCloud) async {
        guard ARWorldTrackingConfiguration.isSupported, let renderer else {
            message = "Dieses Gerät kann Modelle nicht im Raum zeigen."
            return
        }
        let configuration = ARWorldTrackingConfiguration()
        configuration.planeDetection = [.horizontal]
        session.run(configuration)
        let prepared = await Task.detached(priority: .userInitiated) { PreparedSplats(cloud) }.value
        do {
            try renderer.load(prepared)
            ready = true
        } catch {
            message = LocalizedStringKey(error.localizedDescription)
        }
    }

    func stop() { session.pause() }

    /// Puts the model on the surface under the finger.
    func put(along ray: (origin: SIMD3<Float>, direction: SIMD3<Float>)) {
        guard ready else { return }
        // A detected surface first; the estimate also works where none was found yet.
        for target in [ARRaycastQuery.Target.existingPlaneGeometry, .estimatedPlane] {
            let query = ARRaycastQuery(origin: ray.origin, direction: ray.direction, allowing: target, alignment: .horizontal)
            guard let hit = session.raycast(query).first else { continue }
            placement.put(at: Pose(hit.worldTransform).translation, viewer: ray.origin)
            message = nil
            return
        }
        message = "Hier ist noch keine Fläche erkannt. Beweg das iPhone langsam darüber."
    }
}

/// The finished model in the camera image: tap a surface to put it there.
struct RoomModelView: View {
    let model: RoomModel
    @Environment(\.dismiss) private var dismiss
    @State private var controller: RoomModelController

    init(model: RoomModel) {
        self.model = model
        _controller = State(initialValue: RoomModelController(placement: model.placement))
    }

    var body: some View {
        ZStack {
            ARCameraView(session: controller.session).ignoresSafeArea()
            if let renderer = controller.renderer {
                RoomModelOverlay(controller: controller, renderer: renderer).ignoresSafeArea()
            }
            VStack(spacing: 12) {
                HStack {
                    GlassIconButton(symbol: "xmark", label: "Schließen") { dismiss() }
                    Spacer()
                }
                Spacer()
                if let hint { HintCapsule(text: hint, symbol: "hand.tap") }
            }
            .padding(.horizontal, 16)
            .padding(.bottom, 8)
        }
        .environment(\.colorScheme, .dark)
        .task { await controller.start(model.cloud) }
        .onAppear { UIApplication.shared.isIdleTimerDisabled = true }
        .onDisappear {
            UIApplication.shared.isIdleTimerDisabled = false
            controller.stop()
        }
    }

    private var hint: LocalizedStringKey? {
        if let message = controller.message { return message }
        if !controller.ready { return "Modell wird geladen" }
        if controller.placement.anchor == nil {
            return model.isRoom ? "Tippe auf den Boden, dort beginnt der Raum" : "Tippe auf eine Fläche, dort steht das Modell in echter Größe"
        }
        return "Ein Finger verschiebt, zwei Finger drehen"
    }
}

/// Draws the placed model over the camera image and handles the fingers.
struct RoomModelOverlay: UIViewRepresentable {
    let controller: RoomModelController
    let renderer: MetalSplatRenderer

    func makeCoordinator() -> Coordinator { Coordinator(controller: controller, renderer: renderer) }

    func makeUIView(context: Context) -> MTKView {
        let view = MTKView(frame: .zero, device: renderer.device)
        view.colorPixelFormat = MetalSplatRenderer.colorPixelFormat
        view.clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
        view.isOpaque = false
        view.layer.isOpaque = false
        view.backgroundColor = .clear
        view.preferredFramesPerSecond = 60
        view.delegate = context.coordinator
        let coordinator = context.coordinator
        view.addGestureRecognizer(UITapGestureRecognizer(target: coordinator, action: #selector(Coordinator.tap(_:))))
        let pan = UIPanGestureRecognizer(target: coordinator, action: #selector(Coordinator.pan(_:)))
        pan.maximumNumberOfTouches = 1
        view.addGestureRecognizer(pan)
        view.addGestureRecognizer(UIRotationGestureRecognizer(target: coordinator, action: #selector(Coordinator.rotate(_:))))
        return view
    }

    func updateUIView(_ view: MTKView, context: Context) {}

    @MainActor
    final class Coordinator: NSObject, MTKViewDelegate {
        let controller: RoomModelController
        let renderer: MetalSplatRenderer
        let queue: (any MTLCommandQueue)?

        init(controller: RoomModelController, renderer: MetalSplatRenderer) {
            self.controller = controller
            self.renderer = renderer
            queue = renderer.device.makeCommandQueue()
        }

        func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

        func draw(in view: MTKView) {
            guard let queue, let pass = view.currentRenderPassDescriptor, let drawable = view.currentDrawable,
                  let commandBuffer = queue.makeCommandBuffer() else { return }
            if controller.ready, let camera = camera(of: view, pixels: view.drawableSize).flatMap(controller.placement.camera) {
                renderer.encode(into: commandBuffer, pass: pass, camera: camera)
            } else {
                // Nothing placed yet: only clear.
                commandBuffer.makeRenderCommandEncoder(descriptor: pass)?.endEncoding()
            }
            commandBuffer.present(drawable)
            commandBuffer.commit()
        }

        private func camera(of view: UIView, pixels: CGSize) -> RenderCamera? {
            guard let frame = controller.session.currentFrame else { return nil }
            let orientation = view.window?.windowScene?.effectiveGeometry.interfaceOrientation ?? .portrait
            return CoverageOverlay.Coordinator.renderCamera(frame.camera, orientation: orientation, viewport: view.bounds.size, drawable: pixels)
        }

        private func ray(at point: CGPoint, in view: UIView) -> (origin: SIMD3<Float>, direction: SIMD3<Float>)? {
            camera(of: view, pixels: view.bounds.size).map { SplatPicker.ray(camera: $0, pixel: SIMD2(Float(point.x), Float(point.y))) }
        }

        @objc func tap(_ gesture: UITapGestureRecognizer) {
            guard let view = gesture.view, let ray = ray(at: gesture.location(in: view), in: view) else { return }
            controller.put(along: ray)
        }

        @objc func pan(_ gesture: UIPanGestureRecognizer) {
            guard let view = gesture.view else { return }
            let now = gesture.location(in: view), moved = gesture.translation(in: view)
            gesture.setTranslation(.zero, in: view)
            guard let new = ray(at: now, in: view), let old = ray(at: CGPoint(x: now.x - moved.x, y: now.y - moved.y), in: view) else { return }
            controller.placement.drag(from: old, to: new)
        }

        @objc func rotate(_ gesture: UIRotationGestureRecognizer) {
            // Clockwise on the screen is clockwise seen from above.
            controller.placement.turn(by: -Float(gesture.rotation))
            gesture.rotation = 0
        }
    }
}
