// Viewer for splat files. Scans of rooms and facades open from inside, at one
// of the recorded camera positions; objects and imported files from outside.
import LiveSplatCore
import MetalKit
import SwiftUI

/// Where the viewer gets its cloud from.
struct SplatSource: Identifiable, Hashable {
    var id: URL { url }
    var url: URL
    var title: String
    /// Files picked in the Files app need security-scoped access.
    var securityScoped = false
}

struct SplatViewerView: View {
    let source: SplatSource
    /// Trains the shown scan further; nil for files without their scan.
    var onSharpen: ((ComputeQuality) -> Void)?

    @State private var cloud: GaussianCloud?
    @State private var errorMessage: String?
    @State private var orbit = OrbitCamera(target: .zero, distance: 2)
    /// Start views from inside (scans with camera poses only) and outside.
    @State private var insideStart: OrbitCamera?
    @State private var outsideStart = OrbitCamera(target: .zero, distance: 2)
    /// One finger looks around from where the camera stands instead of circling the scene.
    @State private var inside = false
    @State private var renderer: MetalSplatRenderer?
    /// Bumped after every upload, so the paused view draws once more (R5).
    @State private var renderVersion = 0
    @AppStorage("viewer.upscale") private var upscale = false
    @State private var exporting = false
    @State private var measuring = false
    @State private var measurements = MeasurementSet()
    @State private var pendingPoint: SIMD3<Float>?
    @State private var picking = false
    @State private var calibrating: MeasurementSet.Segment?
    @State private var measureMessage: String?
    @State private var notes = ViewerNotes()
    @State private var cutting = false
    /// Slider ranges for the clip box: the central 98 % of the scene.
    @State private var sceneBox = ClipBox(min: .zero, max: .zero)
    /// What the renderer shows: the cloud, or its part inside the clip box.
    @State private var shown: GaussianCloud?
    /// The next tap chooses the wall that exports align to.
    @State private var pickingWall = false

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()
            if let renderer, cloud != nil {
                GeometryReader { geometry in
                    MetalSplatView(renderer: renderer, orbit: $orbit, version: renderVersion, upscale: upscale, inside: inside,
                                   onTap: { if measuring { pick(at: $0, size: geometry.size) } },
                                   onDoubleTap: resetView)
                        .overlay {
                            if measuring || !measurements.segments.isEmpty {
                                MeasureOverlay(set: measurements, pending: pendingPoint, orbit: orbit, size: geometry.size)
                            }
                        }
                }
                .ignoresSafeArea()
                VStack(spacing: 10) {
                    Spacer()
                    if measuring { measurePanel }
                    if cutting { cutPanel }
                    HStack {
                        FrameTimeBadge(timer: renderer.timer, splats: renderer.splatCount)
                        Spacer()
                        GlassIconButton(symbol: "ruler", label: "Messen", isOn: measuring) {
                            withAnimation(.snappy) {
                                measuring.toggle()
                                if measuring { cutting = false }
                                pendingPoint = nil
                            }
                        }
                        GlassIconButton(symbol: "scissors", label: "Schnitt", isOn: cutting || notes.clip != nil) {
                            withAnimation(.snappy) {
                                cutting.toggle()
                                if cutting { measuring = false }
                            }
                        }
                        if insideStart != nil {
                            GlassIconButton(symbol: inside ? "rotate.3d" : "figure.stand",
                                            label: inside ? "Von außen ansehen" : "Im Raum umsehen") {
                                inside.toggle()
                                resetView()
                            }
                        }
                        GlassIconButton(symbol: "scope", label: "Ansicht zurücksetzen") { resetView() }
                    }
                }
                .padding(.horizontal, 16)
                .padding(.bottom, 8)
            } else if let errorMessage {
                ContentUnavailableView("Datei nicht lesbar", systemImage: "exclamationmark.triangle", description: Text(errorMessage))
                    .foregroundStyle(.white)
            } else {
                ProgressView().tint(.white).frame(maxWidth: .infinity, maxHeight: .infinity)
            }
        }
        .navigationTitle(source.title)
        .navigationBarTitleDisplayMode(.inline)
        .toolbarColorScheme(.dark, for: .navigationBar)
        .environment(\.colorScheme, .dark)
        .toolbar {
            ToolbarItem(placement: .topBarTrailing) {
                if cloud != nil, let onSharpen {
                    Menu {
                        Section("Nachschärfen") {
                            ForEach(ComputeQuality.allCases) { quality in
                                Button(quality.sharpenTitle) { onSharpen(quality) }
                            }
                        }
                    } label: {
                        Label("Nachschärfen", systemImage: "wand.and.stars")
                    }
                }
            }
            ToolbarItem(placement: .topBarTrailing) {
                if cloud != nil { viewsMenu }
            }
            ToolbarItem(placement: .topBarTrailing) {
                if cloud != nil {
                    Button("Exportieren", systemImage: "square.and.arrow.up") { exporting = true }
                }
            }
        }
        .sheet(item: $calibrating) { segment in
            CalibrationView(set: $measurements, segment: segment)
                .presentationDetents([.medium])
        }
        .onChange(of: measurements) { saveMeasurements() }
        .sheet(isPresented: $exporting) {
            if let cloud {
                // The scale correction of the Kontrollmaß applies to every export,
                // the clip box while it is on.
                ExportView(cloud: (notes.clip == nil ? cloud : shown ?? cloud).scaled(by: measurements.scale), title: source.title,
                           note: notes.clip == nil ? nil : "Nur der Ausschnitt der Schnittbox wird exportiert.",
                           wallNormal: notes.wallNormal,
                           planes: ScanPlanes.load(near: source.url).map { $0.scaled(by: measurements.scale) })
                    .environment(\.colorScheme, .dark)
            }
        }
        .task(id: source) { await load() }
        .task(id: notes.clip) { await applyClip() }
        .onChange(of: notes) { saveNotes() }
    }

    private func load() async {
        let source = self.source
        do {
            let (loaded, prepared, start) = try await Task.detached(priority: .userInitiated) {
                let scoped = source.securityScoped && source.url.startAccessingSecurityScopedResource()
                defer { if scoped { source.url.stopAccessingSecurityScopedResource() } }
                let cloud = try SplatFile.load(contentsOf: source.url)
                let root = source.url.deletingLastPathComponent()
                var start: OrbitCamera?
                if !source.securityScoped, ScanDatasetReader.mode(root: root).map({ $0 != .component }) == true,
                   let frames = try? ScanDatasetReader.frames(root: root) {
                    start = OrbitCamera.start(in: cloud, cameras: frames.map(\.cameraToWorld))
                }
                return (cloud, PreparedSplats(cloud), start)
            }.value
            let renderer = try MetalSplatRenderer()
            try renderer.load(prepared)
            self.renderer = renderer
            insideStart = start
            outsideStart = OrbitCamera.framing(loaded)
            inside = start != nil
            resetView()
            self.cloud = loaded
            self.shown = loaded
            self.sceneBox = ClipBox.around(loaded)
            if !source.securityScoped {
                measurements = MeasurementSet.load(for: source.url)
                notes = ViewerNotes.load(for: source.url)
            }
        } catch {
            errorMessage = error.localizedDescription
        }
    }
}

extension SplatViewerView {
    private func resetView() {
        orbit = (inside ? insideStart : nil) ?? outsideStart
    }
}

// MARK: Measuring

extension SplatViewerView {
    private var measurePanel: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                if picking {
                    ProgressView().controlSize(.small)
                }
                Text(measureMessage ?? (pickingWall ? "Wand antippen" : pendingPoint == nil ? "Ersten Punkt antippen" : "Zweiten Punkt antippen"))
                    .font(.subheadline)
                Spacer(minLength: 0)
                if measurements.scale != 1 {
                    Text("Maßstab \(CalibrationView.factor(measurements.scale))")
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(.secondary)
                }
            }
            HStack(spacing: 8) {
                Button(notes.wallNormal == nil ? "Wand als Achse" : "Andere Wand", systemImage: "square.split.2x1") {
                    pickingWall.toggle()
                    pendingPoint = nil
                }
                .buttonStyle(.bordered)
                .tint(pickingWall ? Theme.measure : nil)
                if notes.wallNormal != nil {
                    Button("Automatisch") { notes.wallNormal = nil }
                        .buttonStyle(.bordered)
                }
            }
            .font(.footnote)
            if let last = measurements.segments.last {
                HStack(spacing: 8) {
                    Text(MeasureOverlay.format(measurements.length(last)))
                        .font(.title2.weight(.semibold).monospacedDigit())
                    Spacer(minLength: 0)
                    Button("Kontrollmaß") { calibrating = last }
                        .buttonStyle(.bordered)
                    Button("Rückgängig", systemImage: "arrow.uturn.backward") {
                        measurements.segments.removeLast()
                    }
                    .labelStyle(.iconOnly)
                    .buttonStyle(.bordered)
                    Button("Alle löschen", systemImage: "trash", role: .destructive) {
                        measurements.segments.removeAll()
                        pendingPoint = nil
                    }
                    .labelStyle(.iconOnly)
                    .buttonStyle(.bordered)
                }
            }
        }
        .padding(14)
        .glassEffect(.regular, in: .rect(cornerRadius: Theme.cardRadius))
        .transition(.move(edge: .bottom).combined(with: .opacity))
    }

    /// Finds the surface under a tap (off the main thread) and adds a point.
    private func pick(at location: CGPoint, size: CGSize) {
        guard let cloud = shown ?? cloud, !picking else { return }
        let camera = orbit.renderCamera(width: max(1, Int(size.width)), height: max(1, Int(size.height)))
        let pixel = SIMD2(Float(location.x), Float(location.y))
        picking = true
        Task {
            let hit = await Task.detached(priority: .userInitiated) {
                SplatPicker.pick(cloud, camera: camera, pixel: pixel)
            }.value
            picking = false
            guard let hit else {
                measureMessage = "Keine Fläche getroffen"
                try? await Task.sleep(for: .seconds(1.5))
                measureMessage = nil
                return
            }
            measureMessage = nil
            if pickingWall {
                pickingWall = false
                if let normal = SceneAlignment.wallNormal(cloud, splat: hit.splat) {
                    notes.wallNormal = normal
                    measureMessage = "Wand als Achse für Exporte gesetzt"
                } else {
                    measureMessage = "Keine Wand getroffen"
                }
                try? await Task.sleep(for: .seconds(1.5))
                measureMessage = nil
                return
            }
            if let first = pendingPoint {
                withAnimation(.snappy) {
                    measurements.segments.append(MeasurementSet.Segment(a: first, b: hit.point, weakest: hit.coverage))
                    pendingPoint = nil
                }
            } else {
                pendingPoint = hit.point
            }
        }
    }

    /// Scans are inside the app's container; files opened from elsewhere keep
    /// their measurements only while the viewer is open.
    private func saveMeasurements() {
        guard !source.securityScoped else { return }
        let exists = FileManager.default.fileExists(atPath: MeasurementSet.sidecar(for: source.url).path)
        guard exists || measurements != MeasurementSet() else { return }
        try? measurements.save(for: source.url)
    }
}

// MARK: Clip box and saved views

extension SplatViewerView {
    private var cutPanel: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Toggle("Schnittbox", isOn: Binding(
                    get: { notes.clip != nil },
                    set: { notes.clip = $0 ? sceneBox : nil }
                ))
                .fixedSize()
                Spacer(minLength: 0)
                Button("Grundriss") { floorPlan() }
                    .buttonStyle(.bordered)
            }
            if notes.clip != nil {
                axisSliders("Höhe", axis: 1)
                DisclosureGroup("Breite und Tiefe") {
                    axisSliders("Breite", axis: 0)
                    axisSliders("Tiefe", axis: 2)
                }
                .font(.subheadline)
                if let shown {
                    Text("\(shown.count.formatted()) von \(cloud?.count.formatted() ?? "–") Splats sichtbar")
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(.secondary)
                }
            }
        }
        .padding(14)
        .glassEffect(.regular, in: .rect(cornerRadius: Theme.cardRadius))
        .transition(.move(edge: .bottom).combined(with: .opacity))
    }

    /// Lower and upper bound of one axis of the clip box.
    private func axisSliders(_ title: LocalizedStringKey, axis: Int) -> some View {
        let lo = sceneBox.min[axis], hi = max(sceneBox.max[axis], sceneBox.min[axis] + 0.01)
        func bound(_ upper: Bool) -> Binding<Float> {
            Binding(
                get: { upper ? (notes.clip?.max[axis] ?? hi) : (notes.clip?.min[axis] ?? lo) },
                set: { value in
                    guard var box = notes.clip else { return }
                    if upper { box.max[axis] = max(value, box.min[axis]) } else { box.min[axis] = min(value, box.max[axis]) }
                    notes.clip = box
                }
            )
        }
        return VStack(alignment: .leading, spacing: 2) {
            Text(title).font(.caption).foregroundStyle(.secondary)
            HStack(spacing: 12) {
                Slider(value: bound(false), in: (lo - 0.05)...(hi + 0.05))
                Slider(value: bound(true), in: (lo - 0.05)...(hi + 0.05))
            }
        }
    }

    /// Cut 1.2 m above the floor and look straight down.
    private func floorPlan() {
        guard let cloud else { return }
        Task {
            let box = await Task.detached(priority: .userInitiated) { ClipBox.floorPlan(cloud) }.value
            notes.clip = box
            inside = false
            orbit = outsideStart
            orbit.pitch = 1.5
            orbit.target = (box.min + box.max) / 2
        }
    }

    /// Filters the cloud by the clip box (off the main thread, after a short
    /// pause so dragging a slider does not refilter on every step).
    private func applyClip() async {
        guard let cloud, let renderer else { return }
        guard let box = notes.clip else {
            if shown?.count != cloud.count {
                let prepared = await Task.detached(priority: .userInitiated) { PreparedSplats(cloud) }.value
                guard !Task.isCancelled else { return }
                try? renderer.load(prepared)
                renderVersion += 1
                shown = cloud
            }
            return
        }
        try? await Task.sleep(for: .milliseconds(120))
        guard !Task.isCancelled else { return }
        let (clipped, prepared) = await Task.detached(priority: .userInitiated) { () -> (GaussianCloud, PreparedSplats) in
            let clipped = cloud.clipped(to: box)
            return (clipped, PreparedSplats(clipped))
        }.value
        guard !Task.isCancelled else { return }
        try? renderer.load(prepared)
        renderVersion += 1
        shown = clipped
    }

    private var viewsMenu: some View {
        Menu {
            Button("Ansicht speichern", systemImage: "plus") {
                notes.views.append(SavedView(name: notes.nextName(prefix: String(localized: "Ansicht")), orbit: orbit, clip: notes.clip))
            }
            if !notes.views.isEmpty {
                Section {
                    ForEach(notes.views) { view in
                        Menu(view.name) {
                            Button("Anzeigen", systemImage: "eye") { show(view) }
                            Button("Löschen", systemImage: "trash", role: .destructive) {
                                notes.views.removeAll { $0.id == view.id }
                            }
                        }
                    }
                }
            }
            Section("Darstellung") {
                // R4, off by default until measured on the device.
                Toggle("Hochskalieren (MetalFX)", systemImage: "arrow.up.left.and.arrow.down.right", isOn: $upscale)
            }
        } label: {
            Label("Ansichten", systemImage: "bookmark")
        }
    }

    private func show(_ view: SavedView) {
        notes.clip = view.clip
        withAnimation(.snappy) { orbit = view.orbit }
    }

    private func saveNotes() {
        guard !source.securityScoped else { return }
        let exists = FileManager.default.fileExists(atPath: ViewerNotes.sidecar(for: source.url).path)
        guard exists || notes != ViewerNotes() else { return }
        try? notes.save(for: source.url)
    }
}

/// Mean GPU time per frame, refreshed twice a second.
struct FrameTimeBadge: View {
    let timer: FrameTimer
    let splats: Int

    var body: some View {
        TimelineView(.periodic(from: .now, by: 0.5)) { _ in
            let ms = timer.meanMilliseconds
            GlassCapsule {
                Text(Self.short(splats))
                Rectangle().fill(.white.opacity(0.3)).frame(width: 1, height: 16)
                Text(String(format: "%.0f ms", ms))
                    .foregroundStyle(ms > 16.7 ? Theme.warning : .primary)
            }
            .lineLimit(1)
            .fixedSize()
            .accessibilityLabel(Text("\(splats) Splats, \(String(format: "%.1f", ms)) Millisekunden GPU-Zeit pro Bild"))
        }
    }

    /// Fits beside the buttons: German has no short form below a million.
    private static func short(_ n: Int) -> String {
        n < 100_000 ? n.formatted() : "\((Double(n) / 1_000_000).formatted(.number.precision(.fractionLength(2)))) Mio."
    }
}

/// MTKView wrapper. Draws only when the camera or the content changes
/// (R5): a still view costs no GPU time.
struct MetalSplatView: UIViewRepresentable {
    let renderer: MetalSplatRenderer
    @Binding var orbit: OrbitCamera
    var version = 0
    /// R4: render at two thirds of the resolution and upscale with MetalFX.
    var upscale = false
    var inside = false
    var onTap: (CGPoint) -> Void = { _ in }
    var onDoubleTap: () -> Void = {}

    func makeCoordinator() -> Coordinator { Coordinator(self) }

    func makeUIView(context: Context) -> MTKView {
        let view = MTKView(frame: .zero, device: renderer.device)
        view.colorPixelFormat = MetalSplatRenderer.colorPixelFormat
        view.clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)
        view.preferredFramesPerSecond = 120
        view.enableSetNeedsDisplay = true
        view.isPaused = true
        view.framebufferOnly = false // MetalFX output is copied into the drawable
        view.delegate = context.coordinator
        context.coordinator.orbit = orbit
        context.coordinator.version = version
        context.coordinator.upscale = upscale
        context.coordinator.addGestures(to: view)
        return view
    }

    func updateUIView(_ view: MTKView, context: Context) {
        let coordinator = context.coordinator
        coordinator.parent = self
        guard coordinator.orbit != orbit || coordinator.version != version || coordinator.upscale != upscale else { return }
        if coordinator.orbit != orbit { coordinator.moved(view) }
        coordinator.orbit = orbit
        coordinator.version = version
        coordinator.upscale = upscale
        view.setNeedsDisplay()
    }

    @MainActor
    final class Coordinator: NSObject, MTKViewDelegate, UIGestureRecognizerDelegate {
        var parent: MetalSplatView
        let renderer: MetalSplatRenderer
        let queue: (any MTLCommandQueue)?
        var orbit = OrbitCamera(target: .zero, distance: 2)
        var version = 0
        var upscale = false
        private var upscaler: MetalFXUpscaler?
        private var motion = MotionResolution()
        private var moving = false
        private var settle: Task<Void, Never>?

        init(_ parent: MetalSplatView) {
            self.parent = parent
            renderer = parent.renderer
            queue = parent.renderer.device.makeCommandQueue()
        }

        // MARK: Gestures

        /// One finger turns, two fingers shift, pinching walks (inside) or zooms.
        func addGestures(to view: UIView) {
            let turn = UIPanGestureRecognizer(target: self, action: #selector(turn(_:)))
            turn.maximumNumberOfTouches = 1
            let shift = UIPanGestureRecognizer(target: self, action: #selector(shift(_:)))
            shift.minimumNumberOfTouches = 2
            shift.maximumNumberOfTouches = 2
            shift.delegate = self
            let pinch = UIPinchGestureRecognizer(target: self, action: #selector(pinch(_:)))
            pinch.delegate = self
            let double = UITapGestureRecognizer(target: self, action: #selector(doubleTap(_:)))
            double.numberOfTapsRequired = 2
            let tap = UITapGestureRecognizer(target: self, action: #selector(tap(_:)))
            tap.require(toFail: double)
            for gesture in [turn, shift, pinch, double, tap] { view.addGestureRecognizer(gesture) }
        }

        /// Shifting and pinching belong together.
        func gestureRecognizer(_ a: UIGestureRecognizer, shouldRecognizeSimultaneouslyWith b: UIGestureRecognizer) -> Bool {
            a.view === b.view && a.numberOfTouches >= 2 && !(b is UITapGestureRecognizer)
        }

        @objc private func turn(_ gesture: UIPanGestureRecognizer) {
            guard let view = gesture.view else { return }
            let d = gesture.translation(in: view)
            gesture.setTranslation(.zero, in: view)
            let dx = Float(d.x), dy = Float(d.y)
            if parent.inside {
                // The picture follows the finger, a little faster.
                let angle = 1.4 * parent.orbit.fieldOfView / Float(max(1, view.bounds.height))
                parent.orbit.look(deltaYaw: dx * angle, deltaPitch: -dy * angle)
            } else {
                // A full drag across 300 pt turns by about 180°.
                parent.orbit.orbit(deltaYaw: -dx / 300 * .pi, deltaPitch: dy / 300 * .pi)
            }
        }

        @objc private func shift(_ gesture: UIPanGestureRecognizer) {
            guard let view = gesture.view else { return }
            let d = gesture.translation(in: view)
            gesture.setTranslation(.zero, in: view)
            let meters = parent.orbit.metersPerPoint(height: Float(view.bounds.height))
            parent.orbit.move(right: -Float(d.x) * meters, up: Float(d.y) * meters)
        }

        @objc private func pinch(_ gesture: UIPinchGestureRecognizer) {
            let factor = Float(gesture.scale)
            gesture.scale = 1
            guard factor > 0 else { return }
            if parent.inside {
                parent.orbit.move(forward: log(factor) * 2)
            } else {
                parent.orbit.zoom(factor: factor)
            }
        }

        @objc private func doubleTap(_ gesture: UITapGestureRecognizer) { parent.onDoubleTap() }
        @objc private func tap(_ gesture: UITapGestureRecognizer) { parent.onTap(gesture.location(in: gesture.view)) }

        // MARK: Drawing

        /// Coarser while the camera moves, sharp again shortly after it rests.
        func moved(_ view: MTKView) {
            moving = true
            settle?.cancel()
            settle = Task { [weak self, weak view] in
                try? await Task.sleep(for: .milliseconds(150))
                guard !Task.isCancelled, let self else { return }
                moving = false
                view?.setNeedsDisplay()
            }
        }

        func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {
            view.setNeedsDisplay() // rotation or resize: draw once at the new size
        }

        func draw(in view: MTKView) {
            guard let queue, let pass = view.currentRenderPassDescriptor, let drawable = view.currentDrawable,
                  let commandBuffer = queue.makeCommandBuffer() else { return }
            let size = view.drawableSize
            let width = Int(size.width), height = Int(size.height)
            motion.update(secondsPerPixel: renderer.timer.secondsPerPixel, fullPixels: width * height)
            var factor: Float = upscale ? MetalFXUpscaler.defaultFactor : 1
            if moving { factor = min(factor, motion.factor) }
            if factor < 1, upscaler?.outputSize.width != width || upscaler?.outputSize.height != height || upscaler?.factor != factor {
                upscaler = MetalFXUpscaler(device: renderer.device, output: (width, height), factor: factor)
            }
            if factor < 1, let upscaler {
                upscaler.encode(into: commandBuffer, renderer: renderer, orbit: orbit, clearColor: view.clearColor, target: drawable.texture)
            } else {
                // Without MetalFX (or when it is unavailable) render at full size.
                let camera = orbit.renderCamera(width: width, height: height)
                renderer.encode(into: commandBuffer, pass: pass, camera: camera)
            }
            commandBuffer.present(drawable)
            commandBuffer.commit()
        }
    }
}
