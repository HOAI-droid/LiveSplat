// Viewer for splat files (M2). STATUS: untested on a device so far.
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

    @State private var cloud: GaussianCloud?
    @State private var errorMessage: String?
    @State private var orbit = OrbitCamera(target: .zero, distance: 2)
    @State private var dragStart: OrbitCamera?
    @State private var zoomStart: OrbitCamera?
    @State private var initialOrbit = OrbitCamera(target: .zero, distance: 2)
    @State private var renderer: MetalSplatRenderer?
    @State private var exporting = false
    @State private var measuring = false
    @State private var measurements = MeasurementSet()
    @State private var pendingPoint: SIMD3<Float>?
    @State private var picking = false
    @State private var calibrating: MeasurementSet.Segment?
    @State private var measureMessage: String?

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()
            if let renderer, cloud != nil {
                GeometryReader { geometry in
                    MetalSplatView(renderer: renderer, orbit: orbit)
                        .gesture(orbitGesture.simultaneously(with: zoomGesture))
                        .onTapGesture(count: 2) { withAnimation { orbit = initialOrbit } }
                        .onTapGesture { location in
                            if measuring { pick(at: location, size: geometry.size) }
                        }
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
                    HStack {
                        FrameTimeBadge(timer: renderer.timer, splats: renderer.splatCount)
                        Spacer()
                        GlassIconButton(symbol: "ruler", label: "Messen", isOn: measuring) {
                            withAnimation(.snappy) {
                                measuring.toggle()
                                pendingPoint = nil
                            }
                        }
                        GlassIconButton(symbol: "scope", label: "Ansicht zurücksetzen") {
                            withAnimation { orbit = initialOrbit }
                        }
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
                // The scale correction of the Kontrollmaß applies to every export.
                ExportView(cloud: cloud.scaled(by: measurements.scale), title: source.title)
                    .environment(\.colorScheme, .dark)
            }
        }
        .task(id: source) { await load() }
    }

    private var orbitGesture: some Gesture {
        DragGesture(minimumDistance: 4)
            .onChanged { value in
                let start = dragStart ?? orbit
                if dragStart == nil { dragStart = orbit }
                var next = start
                // A full drag across 300 pt turns by about 180°.
                next.orbit(deltaYaw: -Float(value.translation.width) / 300 * .pi,
                           deltaPitch: Float(value.translation.height) / 300 * .pi)
                orbit = next
            }
            .onEnded { _ in dragStart = nil }
    }

    private var zoomGesture: some Gesture {
        MagnifyGesture()
            .onChanged { value in
                let start = zoomStart ?? orbit
                if zoomStart == nil { zoomStart = orbit }
                var next = orbit
                next.distance = start.distance
                next.zoom(factor: Float(value.magnification))
                orbit = next
            }
            .onEnded { _ in zoomStart = nil }
    }

    private func load() async {
        let source = self.source
        do {
            let loaded = try await Task.detached(priority: .userInitiated) {
                let scoped = source.securityScoped && source.url.startAccessingSecurityScopedResource()
                defer { if scoped { source.url.stopAccessingSecurityScopedResource() } }
                return try SplatFile.load(contentsOf: source.url)
            }.value
            let renderer = try MetalSplatRenderer()
            try renderer.load(loaded)
            let framing = OrbitCamera.framing(loaded)
            self.renderer = renderer
            self.initialOrbit = framing
            self.orbit = framing
            self.cloud = loaded
            if !source.securityScoped { measurements = MeasurementSet.load(for: source.url) }
        } catch {
            errorMessage = error.localizedDescription
        }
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
                Text(measureMessage ?? (pendingPoint == nil ? "Ersten Punkt antippen" : "Zweiten Punkt antippen"))
                    .font(.subheadline)
                Spacer(minLength: 0)
                if measurements.scale != 1 {
                    Text("Maßstab \(CalibrationView.factor(measurements.scale))")
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(.secondary)
                }
            }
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
        guard let cloud, !picking else { return }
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

/// Mean GPU time per frame, refreshed twice a second.
struct FrameTimeBadge: View {
    let timer: FrameTimer
    let splats: Int

    var body: some View {
        TimelineView(.periodic(from: .now, by: 0.5)) { _ in
            let ms = timer.meanMilliseconds
            GlassCapsule {
                Text("\(splats.formatted(.number.notation(.compactName))) Splats")
                Rectangle().fill(.white.opacity(0.3)).frame(width: 1, height: 16)
                Text(String(format: "%.1f ms", ms))
                    .foregroundStyle(ms > 16.7 ? Theme.warning : .primary)
            }
            .accessibilityLabel(Text("\(splats) Splats, \(String(format: "%.1f", ms)) Millisekunden GPU-Zeit pro Bild"))
        }
    }
}

/// MTKView wrapper; draws continuously at the display rate.
struct MetalSplatView: UIViewRepresentable {
    let renderer: MetalSplatRenderer
    let orbit: OrbitCamera

    func makeCoordinator() -> Coordinator { Coordinator(renderer: renderer) }

    func makeUIView(context: Context) -> MTKView {
        let view = MTKView(frame: .zero, device: renderer.device)
        view.colorPixelFormat = MetalSplatRenderer.colorPixelFormat
        view.clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)
        view.preferredFramesPerSecond = 60
        view.delegate = context.coordinator
        context.coordinator.orbit = orbit
        return view
    }

    func updateUIView(_ view: MTKView, context: Context) {
        context.coordinator.orbit = orbit
    }

    @MainActor
    final class Coordinator: NSObject, @preconcurrency MTKViewDelegate {
        let renderer: MetalSplatRenderer
        let queue: (any MTLCommandQueue)?
        var orbit = OrbitCamera(target: .zero, distance: 2)

        init(renderer: MetalSplatRenderer) {
            self.renderer = renderer
            self.queue = renderer.device.makeCommandQueue()
        }

        func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

        func draw(in view: MTKView) {
            guard let queue, let pass = view.currentRenderPassDescriptor, let drawable = view.currentDrawable,
                  let commandBuffer = queue.makeCommandBuffer() else { return }
            let size = view.drawableSize
            let camera = orbit.renderCamera(width: Int(size.width), height: Int(size.height))
            renderer.encode(into: commandBuffer, pass: pass, camera: camera)
            commandBuffer.present(drawable)
            commandBuffer.commit()
        }
    }
}
