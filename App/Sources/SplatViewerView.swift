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

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()
            if let renderer, cloud != nil {
                MetalSplatView(renderer: renderer, orbit: orbit)
                    .ignoresSafeArea()
                    .gesture(orbitGesture.simultaneously(with: zoomGesture))
                    .onTapGesture(count: 2) { withAnimation { orbit = initialOrbit } }
                VStack {
                    Spacer()
                    HStack {
                        FrameTimeBadge(timer: renderer.timer, splats: renderer.splatCount)
                        Spacer()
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
        .sheet(isPresented: $exporting) {
            if let cloud {
                ExportView(cloud: cloud, title: source.title)
                    .environment(\.colorScheme, .dark)
            }
        }
        .task(id: source) { await load() }
    }

    private var orbitGesture: some Gesture {
        DragGesture(minimumDistance: 1)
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
        } catch {
            errorMessage = error.localizedDescription
        }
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
