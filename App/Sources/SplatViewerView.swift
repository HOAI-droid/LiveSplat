// Viewer for splat files. Scans of rooms and facades open from inside, at one
// of the recorded camera positions; objects and imported files from outside.
import CoreMotion
import LiveSplatCore
import MetalKit
import QuartzCore
import SwiftUI

/// Where the viewer gets its cloud from.
struct SplatSource: Identifiable, Hashable {
    var id: URL { url }
    var url: URL
    var title: String
    /// Files picked in the Files app need security-scoped access.
    var securityScoped = false
    /// Goes on from where someone looked while the model was computed (E89).
    var start: ViewerStart?
}

struct ViewerStart: Hashable {
    var orbit: OrbitCamera
    var inside: Bool
}

/// Whether the splats fall into their places when a model opens (E90).
enum FallingSplats {
    static let storageKey = "viewer.fall"
    /// Not for people who asked the system for less motion.
    @MainActor static var isOn: Bool {
        (UserDefaults.standard.object(forKey: storageKey) as? Bool ?? true) && !UIAccessibility.isReduceMotionEnabled
    }
}

/// What the viewer shows (E72).
enum ViewerMode: String, CaseIterable, Identifiable {
    case model, quality, photo, overdraw

    var id: String { rawValue }

    var title: LocalizedStringKey {
        switch self {
        case .model: "Modell"
        case .quality: "Scan-Qualität"
        case .photo: "Foto-Vergleich"
        case .overdraw: "Overdraw"
        }
    }

    var symbol: String {
        switch self {
        case .model: "cube.transparent"
        case .quality: "checkmark.seal"
        case .photo: "photo.on.rectangle"
        case .overdraw: "square.3.layers.3d"
        }
    }

    /// Needs the photos of the scan.
    var needsScan: Bool { self == .quality || self == .photo }
}

struct SplatViewerView: View {
    let source: SplatSource
    /// Trains the shown scan further; nil for files without their scan.
    var onSharpen: ((ComputeQuality) -> Void)?
    /// Adds photos to the shown scan (E84); nil for files without their scan.
    var onContinue: (() -> Void)?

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
    @State private var pendingError: MeasurementSet.PointError?
    /// The point under the finger (E95).
    @State private var placer = PointPlacer()
    /// Earlier states of the measurements, for the button that takes back.
    @State private var measureHistory: [MeasurementSet] = []
    @State private var picking = false
    @State private var calibrating: MeasurementSet.Segment?
    @State private var measureMessage: LocalizedStringKey?
    @State private var notes = ViewerNotes()
    @State private var cutting = false
    /// Slider ranges for the clip box: the central 98 % of the scene.
    @State private var sceneBox = ClipBox(min: .zero, max: .zero)
    /// What the renderer shows: the cloud, or its part inside the clip box.
    @State private var shown: GaussianCloud?
    /// The next tap chooses the wall that exports align to.
    @State private var pickingWall = false

    // Views (E72)
    @State private var mode = ViewerMode.model
    /// Photos of the scan; empty for files without their scan.
    @State private var frames: [ScanFrameInfo] = []
    @State private var scanMode: ScanMode?
    @State private var quality: ScanQuality?
    @State private var qualityProgress = 0.0
    @State private var qualityError: String?
    @State private var photoIndex = 0

    // Walking (E73)
    @State private var walk = SIMD2<Float>.zero
    @State private var destination: SIMD3<Float>?
    @AppStorage("viewer.walkHintSeen") private var walkHintSeen = false

    // Opening (E90)
    @State private var falling = false
    @AppStorage(FallingSplats.storageKey) private var fallsOnOpening = true

    // Tilting (E91)
    @AppStorage("viewer.tilt") private var tilting = true
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    // Photo detail (E92)
    @AppStorage("viewer.photoDetails") private var photoDetails = true
    @AppStorage(ViewerSettings.trainsOn) private var trainsOn = true
    @AppStorage(ViewerSettings.tiltStrength) private var tiltStrength = 1.0
    @AppStorage(ViewerSettings.tiltEase) private var tiltEase = TiltEase.soft
    @State private var showsSettings = false
    @State private var gate = Gate()

    // Training that goes on (E94)
    @State private var background = BackgroundTrainer.shared
    /// Number of its results this view has taken over.
    @State private var adopted = 0
    @Environment(\.scenePhase) private var scenePhase

    // Cutting (E74)
    /// Shape being adjusted: what it would remove is shown in red.
    @State private var pendingCut: SplatCut?
    @State private var drawing: DrawnShape?
    @State private var objectBox: ClipBox?
    @State private var searching = false
    @State private var cutMessage: String?
    /// What the renderer holds.
    @State private var uploaded = Contents()

    // Versions (E79)
    @State private var versions: [ModelVersion] = []
    @State private var comparison: Comparison?
    @State private var loadingVersion = false
    @State private var versionError: String?
    @State private var pendingRemoval: ModelVersion?
    /// Bumped to load the file again after another version took its place.
    @State private var reloads = 0

    // In the real room (E83)
    @State private var roomModel: RoomModel?
    @State private var preparingRoomModel = false

    /// An earlier version with its own renderer, so that switching takes no time.
    private struct Comparison {
        var version: ModelVersion
        var renderer: MetalSplatRenderer
        var visible = true
    }

    /// Everything that decides which splats are drawn in which colors.
    private struct Contents: Equatable {
        var clip: ClipBox?
        var cuts: [SplatCut] = []
        var pending: SplatCut?
        var painted = false
    }

    private var wanted: Contents {
        Contents(clip: notes.clip, cuts: notes.cuts, pending: pendingCut, painted: mode == .quality && quality != nil)
    }

    /// Rooms are for walking, objects for circling.
    private var walks: Bool { inside && scanMode == .room }
    /// Not where a still picture matters or lines are drawn over it.
    private var tilts: Bool {
        tilting && !reduceMotion && !measuring && measurements.segments.isEmpty && !cutting && comparison == nil
            && roomModel == nil && !exporting
    }
    private var isCut: Bool { notes.clip != nil || !notes.cuts.isEmpty }
    private var scan: URL { source.url.deletingLastPathComponent() }
    /// Not where the splats themselves are to be judged, or parts of them are red.
    private var showsDetails: Bool { photoDetails && mode == .model && comparison == nil && pendingCut == nil }
    /// A better model from the background may take the place of the shown one.
    private var canAdopt: Bool {
        renderer != nil && comparison == nil && !loadingVersion && pendingCut == nil && drawing == nil && placer.drag == nil && !picking
            && (mode == .model || mode == .overdraw) && roomModel == nil && !background.exporting
    }

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()
            if let renderer, cloud != nil {
                if let comparison {
                    scene(comparison.visible ? comparison.renderer : renderer)
                } else if mode == .photo, let cloud {
                    PhotoCompareView(cloud: cloud, scan: source.url.deletingLastPathComponent(), frames: frames, index: $photoIndex)
                } else {
                    scene(renderer)
                }
                VStack(spacing: 10) {
                    Spacer()
                    if measuring { measurePanel }
                    if cutting { cutPanel }
                    if mode != .photo, comparison == nil { legend }
                    if comparison != nil || loadingVersion || versionError != nil { versionPanel }
                    if comparison == nil, mode != .photo, background.scan == scan { TrainingBadge(training: background) }
                    HStack(alignment: .bottom) {
                        if walks, !measuring, !cutting, comparison == nil, mode != .photo {
                            WalkStick(value: $walk)
                            if !walkHintSeen { walkHint }
                        }
                        Spacer(minLength: 0)
                        // Above the lower bar: with this button in it, the bar was wider than the screen.
                        VStack(spacing: 10) {
                            if insideStart != nil, mode != .photo {
                                GlassIconButton(symbol: inside ? "rotate.3d" : scanMode == .room ? "figure.walk" : "figure.stand",
                                                label: inside ? "Von außen ansehen" : "Im Raum umsehen") {
                                    inside.toggle()
                                    resetView()
                                }
                            }
                            if versions.count > 1, comparison == nil, mode != .photo {
                                GlassIconButton(symbol: "clock.arrow.circlepath", label: "Mit älterer Version vergleichen") {
                                    if let older = versions.first(where: { !$0.isCurrent }) { compare(older) }
                                }
                                .disabled(loadingVersion)
                            }
                            if comparison == nil, mode != .photo {
                                GlassIconButton(symbol: "arkit", label: "Im Raum ansehen, echte Größe", action: viewInRoom)
                                    .disabled(preparingRoomModel)
                            }
                            if comparison == nil { modeMenu }
                        }
                    }
                    if mode != .photo { controls(renderer) }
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
                if cloud != nil, onSharpen != nil || onContinue != nil {
                    Menu {
                        if let onContinue {
                            Section("Unscharfe oder leere Stellen nachnehmen") {
                                Button("Weiter scannen", systemImage: "camera.viewfinder", action: onContinue)
                            }
                        }
                        if let onSharpen {
                            Section("Nachschärfen") {
                                ForEach(ComputeQuality.allCases) { quality in
                                    Button(quality.sharpenTitle) { onSharpen(quality) }
                                }
                            }
                        }
                    } label: {
                        Label("Verbessern", systemImage: "wand.and.stars")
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
        .sheet(isPresented: $showsSettings) {
            // The model stays visible and tilts while the sliders are moved.
            SettingsView()
                .presentationDetents([.medium, .large])
                .presentationBackgroundInteraction(.enabled(upThrough: .medium))
        }
        .sheet(isPresented: $exporting) {
            if let cloud {
                // The scale correction of the Kontrollmaß applies to every export,
                // the clip box and the cuts as well.
                ExportView(cloud: (isCut ? shown ?? cloud : cloud).scaled(by: measurements.scale), title: source.title,
                           note: isCut ? "Nur der sichtbare Ausschnitt wird exportiert." : nil,
                           wallNormal: notes.wallNormal,
                           planes: ScanPlanes.load(near: source.url).map { $0.scaled(by: measurements.scale) }, mesh: meshSource(cloud),
                           training: background.scan == scan ? background : nil, showsPhotoDetails: photoDetails && renderer?.details != nil)
                    .environment(\.colorScheme, .dark)
            }
        }
        .fullScreenCover(item: $roomModel) { RoomModelView(model: $0) }
        .confirmationDialog("Version löschen?", isPresented: Binding(get: { pendingRemoval != nil }, set: { if !$0 { pendingRemoval = nil } }),
                            titleVisibility: .visible) {
            Button("Löschen", role: .destructive) { if let pendingRemoval { remove(pendingRemoval) } }
        } message: {
            Text("Diese ältere Version wird vom iPhone entfernt. Das aktuelle Modell bleibt.")
        }
        .task(id: Load(source: source, count: reloads)) {
            await load()
            // The picture first, then the GPU is free for the training.
            await loadDetails()
            await trainOn()
        }
        .task(id: wanted) { await applyContents() }
        .task(id: Adoption(count: background.replaced, allowed: canAdopt)) { await adopt() }
        .onChange(of: photoDetails) {
            if photoDetails, renderer?.details == nil { Task { await loadDetails() } }
        }
        .onChange(of: trainsOn) {
            Task { if trainsOn { await trainOn() } else if background.scan == scan { await background.stop() } }
        }
        .onChange(of: showsDetails) {
            renderer?.details?.isOn = showsDetails
            renderVersion += 1
        }
        // Whoever moves has the GPU to themselves.
        .onChange(of: orbit) { busy(0.4) }
        .onChange(of: placer.drag?.place) { busy(0.6) }
        .onChange(of: scenePhase, initial: true) { _, phase in background.setPaused(phase != .active, by: .app) }
        .onChange(of: roomModel?.id) { background.setPaused(roomModel != nil, by: .room) }
        .onDisappear {
            // A cover over the view is no reason to stop.
            guard roomModel == nil else { return }
            background.leave(scan)
            release()
        }
        .onChange(of: notes) { old, new in
            saveNotes()
            // The other version is cut like this one.
            if let comparison, old.clip != new.clip || old.cuts != new.cuts { compare(comparison.version, visible: comparison.visible) }
        }
    }

    private struct Load: Hashable { var source: SplatSource; var count: Int }
    private struct Adoption: Hashable { var count: Int; var allowed: Bool }

    private func scene(_ renderer: MetalSplatRenderer) -> some View {
        GeometryReader { geometry in
            MetalSplatView(renderer: renderer, orbit: $orbit, version: renderVersion, upscale: upscale, inside: inside,
                           walk: walk, destination: $destination, falling: $falling, tilts: tilts, tiltStrength: Float(tiltStrength), tiltEase: tiltEase.seconds,
                           onTilting: { busy(0.4) },
                           points: measuring && !pickingWall && comparison == nil ? pointGestures(renderer, size: geometry.size) : nil,
                           onTap: { tapped(at: $0, size: geometry.size, shown: $1) }, onDoubleTap: resetView)
                .overlay {
                    if measuring || !measurements.segments.isEmpty {
                        let live = liveMeasurements(size: geometry.size)
                        MeasureOverlay(set: live.set, pending: live.pending, orbit: orbit, size: geometry.size, movable: measuring)
                    }
                }
                .overlay {
                    if let drag = placer.drag {
                        Magnifier(drag: drag, camera: screenCamera(geometry.size), size: geometry.size)
                    }
                }
                .overlay {
                    if let shape = drawing {
                        DrawShapeView(shape: shape) { start, end in
                            let camera = orbit.renderCamera(width: max(1, Int(geometry.size.width)), height: max(1, Int(geometry.size.height)))
                            let outline = SplatCut.Outline(camera: camera, from: SIMD2(Float(start.x), Float(start.y)),
                                                           to: SIMD2(Float(end.x), Float(end.y)), round: shape == .circle)
                            withAnimation(.snappy) {
                                pendingCut = SplatCut(.outline(outline))
                                drawing = nil
                            }
                        }
                    }
                }
        }
        .ignoresSafeArea()
    }

    private func controls(_ renderer: MetalSplatRenderer) -> some View {
        HStack {
            let shown = comparison.map { $0.visible ? $0.renderer : renderer } ?? renderer
            FrameTimeBadge(timer: shown.timer, splats: shown.splatCount)
            Spacer()
            if comparison == nil { tools }
            GlassIconButton(symbol: "scope", label: "Ansicht zurücksetzen") { resetView() }
        }
    }

    private var tools: some View {
        Group {
            GlassIconButton(symbol: "ruler", label: "Messen", isOn: measuring) {
                withAnimation(.snappy) {
                    measuring.toggle()
                    if measuring { closeCutting() }
                    pendingPoint = nil
                    pickingWall = false
                }
            }
            GlassIconButton(symbol: "scissors", label: "Schnitt", isOn: cutting || isCut) {
                withAnimation(.snappy) {
                    if cutting { closeCutting() } else {
                        cutting = true
                        measuring = false
                        // An object scan starts with a proposal instead of from zero.
                        if scanMode == .component, !isCut { proposeObject() }
                    }
                }
            }
        }
    }

    /// A mesh takes its texture from the photos, so only own scans have one (E75).
    private func meshSource(_ cloud: GaussianCloud) -> MeshSource? {
        guard !frames.isEmpty else { return nil }
        var options = MeshExportOptions()
        options.clip = notes.clip
        options.cuts = notes.cuts
        options.scale = measurements.scale
        options.wallNormal = notes.wallNormal
        options.planes = ScanPlanes.load(near: source.url)
        return MeshSource(cloud: cloud, scan: source.url.deletingLastPathComponent(), options: options)
    }

    private func load() async {
        let source = self.source
        adopted = background.replaced
        do {
            let old = notes
            let (loaded, rest, prepared, starts, photos, kind, notes) = try await Task.detached(priority: .userInitiated) {
                let scoped = source.securityScoped && source.url.startAccessingSecurityScopedResource()
                defer { if scoped { source.url.stopAccessingSecurityScopedResource() } }
                let cloud = try SplatFile.load(contentsOf: source.url)
                let root = source.url.deletingLastPathComponent()
                let kind = source.securityScoped ? nil : ScanDatasetReader.mode(root: root)
                let photos = source.securityScoped ? [] : (try? ScanDatasetReader.frames(root: root)) ?? []
                let starts = OrbitCamera.starts(in: cloud, mode: kind, cameras: photos.map(\.cameraToWorld))
                // Cut right away: nothing falls that is gone a moment later.
                let notes = source.securityScoped ? old : ViewerNotes.load(for: source.url)
                let rest = notes.clip == nil && notes.cuts.isEmpty ? cloud : cloud.clipped(to: notes.clip, cuts: notes.cuts)
                return (cloud, rest, PreparedSplats(rest), starts, photos, kind, notes)
            }.value
            let renderer = try MetalSplatRenderer()
            try renderer.load(prepared)
            self.renderer = renderer
            uploaded = Contents(clip: notes.clip, cuts: notes.cuts)
            frames = photos
            scanMode = kind
            mode = .model
            quality = nil
            objectBox = nil
            comparison = nil
            versions = source.securityScoped ? [] : ModelVersions.list(source.url.deletingLastPathComponent())
            let again = cloud != nil // another version took the place: same camera
            insideStart = starts.inside
            outsideStart = starts.outside
            if !again {
                inside = starts.inside != nil
                resetView()
                if let start = source.start {
                    // Seen a moment ago: no jump and no second entrance.
                    inside = start.inside && starts.inside != nil
                    orbit = start.orbit
                } else {
                    falling = FallingSplats.isOn
                }
            }
            self.cloud = loaded
            self.shown = rest
            self.sceneBox = ClipBox.around(loaded)
            if !source.securityScoped {
                measurements = MeasurementSet.load(for: source.url)
                self.notes = notes
            }
        } catch {
            errorMessage = error.localizedDescription
        }
    }
}

extension SplatViewerView {
    private func resetView() {
        destination = nil
        orbit = (inside ? insideStart : nil) ?? outsideStart
    }

    private func tapped(at location: CGPoint, size: CGSize, shown: OrbitCamera) {
        if comparison != nil { return }
        if measuring { pick(at: location, size: size) } else if walks, !cutting { goTo(location, size: size, from: shown) }
    }
}

// MARK: In the real room (E83)

extension SplatViewerView {
    /// What is visible; an object that was not cut out yet comes without its surroundings.
    private func viewInRoom() {
        guard let cloud, !preparingRoomModel else { return }
        let visible = isCut ? shown ?? cloud : cloud, scale = measurements.scale
        let cameras = scanMode == .component && !isCut
            ? frames.map { $0.camera(width: $0.intrinsics.width, height: $0.intrinsics.height) } : []
        let known = objectBox, start = scanMode == .room ? insideStart?.pose : nil, viewer = outsideStart.pose.translation
        preparingRoomModel = true
        Task {
            roomModel = await Task.detached(priority: .userInitiated) { () -> RoomModel? in
                var part = visible
                if !cameras.isEmpty, let box = known ?? ObjectProposal.find(in: visible, cameras: cameras)?.box {
                    part = visible.clipped(to: box)
                }
                part = part.scaled(by: scale)
                if var start {
                    start.translation *= scale
                    return RoomModel(cloud: part, placement: .room(part, start: start), isRoom: true)
                }
                return ModelPlacement.object(part, viewer: viewer * scale).map { RoomModel(cloud: part, placement: $0, isRoom: false) }
            }.value
            preparingRoomModel = false
        }
    }
}

// MARK: Versions (E79)

extension SplatViewerView {
    /// Loads an earlier version beside the current one, cut the same way.
    private func compare(_ version: ModelVersion, visible: Bool = true) {
        let clip = notes.clip, cuts = notes.cuts
        withAnimation(.snappy) {
            closeCutting()
            measuring = false
            loadingVersion = true
            versionError = nil
        }
        if mode != .model { show(.model) }
        Task {
            defer { loadingVersion = false }
            do {
                let prepared = try await Task.detached(priority: .userInitiated) {
                    PreparedSplats(try SplatFile.load(contentsOf: version.file).clipped(to: clip, cuts: cuts))
                }.value
                let renderer = try MetalSplatRenderer()
                try renderer.load(prepared)
                withAnimation(.snappy) { comparison = Comparison(version: version, renderer: renderer, visible: visible) }
                renderVersion += 1
            } catch {
                versionError = error.localizedDescription
            }
        }
    }

    @ViewBuilder private var versionPanel: some View {
        VStack(alignment: .leading, spacing: 10) {
            if let comparison, !loadingVersion {
                let current = versions.first(where: \.isCurrent)
                Picker("Version", selection: Binding(get: { comparison.visible }, set: { value in
                    self.comparison?.visible = value
                    renderVersion += 1
                })) {
                    Text("Version \(comparison.version.number)").tag(true)
                    Text("Version \(current?.number ?? 0) (aktuell)").tag(false)
                }
                .pickerStyle(.segmented)
                Text(verbatim: (comparison.visible ? comparison.version : current)?.details ?? "")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                HStack(spacing: 8) {
                    if versions.count > 2 {
                        Menu("Andere") {
                            ForEach(versions.filter { !$0.isCurrent }) { v in
                                Button("Version \(v.number)") { compare(v) }
                            }
                        }
                        .buttonStyle(.bordered)
                    }
                    if comparison.visible {
                        Button("Diese verwenden") { use(comparison.version) }
                            .buttonStyle(.bordered)
                        Button("Löschen", systemImage: "trash", role: .destructive) { pendingRemoval = comparison.version }
                            .labelStyle(.iconOnly)
                            .buttonStyle(.bordered)
                    }
                    Spacer(minLength: 0)
                    Button("Fertig") { closeComparison() }
                        .buttonStyle(.bordered)
                }
                .font(.footnote)
            } else if let versionError {
                HStack {
                    Text(versionError).font(.subheadline)
                    Spacer(minLength: 0)
                    Button("OK") { self.versionError = nil }.buttonStyle(.bordered)
                }
            } else {
                HStack(spacing: 10) {
                    ProgressView().controlSize(.small)
                    Text("Ältere Version laden …").font(.subheadline)
                }
            }
        }
        .padding(14)
        .glassEffect(.regular, in: .rect(cornerRadius: Theme.cardRadius))
        .transition(.move(edge: .bottom).combined(with: .opacity))
    }

    private func closeComparison() {
        withAnimation(.snappy) { comparison = nil }
        renderVersion += 1
    }

    /// The shown version becomes the current one; the other is kept.
    private func use(_ version: ModelVersion) {
        Task {
            // Its result belongs to the model that leaves.
            await background.stop()
            do {
                try ModelVersions.activate(version.number, scan: scan)
                closeComparison()
                reloads += 1
            } catch {
                versionError = error.localizedDescription
            }
        }
    }

    private func remove(_ version: ModelVersion) {
        pendingRemoval = nil
        closeComparison()
        do {
            try ModelVersions.delete(version.number, scan: source.url.deletingLastPathComponent())
        } catch {
            versionError = error.localizedDescription
        }
        versions = ModelVersions.list(source.url.deletingLastPathComponent())
    }
}

extension ModelVersion {
    /// "22. Dez., 14:05 · 5:00 min gerechnet · 941.000 Splats · 210 MB"
    var details: String {
        var parts: [String] = []
        if let date { parts.append(date.formatted(.dateTime.day().month(.abbreviated).hour().minute())) }
        if let s = summary {
            parts.append(String(localized: "\(RunReport.clock(s.totalSeconds ?? s.seconds)) gerechnet"))
            parts.append(String(localized: "\(s.keyframes) Fotos"))
            parts.append(String(localized: "\(s.splatsAfter.formatted()) Splats"))
        }
        parts.append(ByteCountFormatter.string(fromByteCount: bytes, countStyle: .file))
        return parts.joined(separator: " · ")
    }
}

// MARK: Walking (E73)

extension SplatViewerView {
    /// A tap on the floor walks there, on furniture or a wall up to it.
    private func goTo(_ location: CGPoint, size: CGSize, from: OrbitCamera) {
        guard let cloud = shown ?? cloud else { return }
        let camera = from.renderCamera(width: max(1, Int(size.width)), height: max(1, Int(size.height)))
        let pixel = SIMD2(Float(location.x), Float(location.y))
        Task {
            let hit = await Task.detached(priority: .userInitiated) { SplatPicker.pick(cloud, camera: camera, pixel: pixel) }.value
            guard let hit, walks, walk == .zero else { return }
            walkHintSeen = true
            destination = from.standpoint(for: hit.point)
        }
    }

    private var walkHint: some View {
        Text("Hier ziehen: laufen. Daneben wischen: umsehen. Auf den Boden tippen: hingehen.")
            .font(.caption)
            .padding(10)
            .glassEffect(.regular, in: .rect(cornerRadius: 14))
            .onChange(of: walk) { if walk == .zero { walkHintSeen = true } }
    }
}

// MARK: Photo detail (E92) and training that goes on (E94)

extension SplatViewerView {
    /// Lets the loading of the photos step back while someone moves.
    final class Gate: @unchecked Sendable {
        private let lock = NSLock()
        private var until = 0.0

        func hold(_ seconds: Double) { lock.withLock { until = CACurrentMediaTime() + seconds } }

        /// Waits while someone moves, but never for good: the detail is what they came for.
        func pass() {
            let end = CACurrentMediaTime() + 1.5
            while lock.withLock({ until }) > CACurrentMediaTime(), CACurrentMediaTime() < end { Thread.sleep(forTimeInterval: 0.05) }
        }
    }

    /// Someone moves for at least so many seconds.
    private func busy(_ seconds: Double) {
        background.looking(seconds)
        gate.hold(seconds)
    }

    /// Closed: a computation that starts next needs the memory. Should the
    /// view come back, it loads everything again.
    private func release() {
        renderer?.unload()
        (renderer, cloud, shown, quality, comparison) = (nil, nil, nil, nil, nil)
    }

    private func loadDetails() async {
        guard photoDetails, let renderer, let cloud, renderer.details == nil else { return }
        await loadDetails(into: renderer, of: cloud, cut: uploaded.clip != nil || !uploaded.cuts.isEmpty) {}
    }

    /// Compares the photos with the model one by one; the picture gains detail
    /// with each of them. `near` is called once those around the view are there.
    private func loadDetails(into renderer: MetalSplatRenderer, of cloud: GaussianCloud, cut: Bool, near: @escaping @MainActor @Sendable () -> Void) async {
        let frames = frames, scan = scan, view = orbit.pose, gate = gate, device = renderer.device, count = min(frames.count, PhotoDetails.chosen)
        // The model as a whole: what was cut away also covers something in the photos.
        let shared = cut ? nil : try? SplatSnapshots(sharing: renderer)
        let redraw: @MainActor @Sendable () -> Void = { renderVersion += 1 }
        let made = await Task.detached(priority: .userInitiated) { MetalPhotoDetails.make(cloud, frames: frames, device: device) }.value
        guard let made, !Task.isCancelled else { return near() }
        made.isOn = showsDetails
        renderer.details = made
        let work = Task.detached(priority: .userInitiated) {
            var n = 0
            let pictures = try shared ?? SplatSnapshots(cloud, device: device)
            try made.load(pictures, scan: ScanReconstructor(scan: scan), frames: frames, view: view, proceed: {
                gate.pass()
                return !Task.isCancelled
            }, added: {
                n += 1
                if n == count { Task { @MainActor in near() } }
                if n <= count || n % 8 == 0 { Task { @MainActor in redraw() } }
            })
        }
        await withTaskCancellationHandler { _ = try? await work.value } onCancel: { work.cancel() }
        near()
        redraw()
    }

    /// The model was opened after a short training: the rest follows now.
    private func trainOn() async {
        guard trainsOn, renderer != nil, onSharpen != nil, !Task.isCancelled else { return }
        await background.start(scan)
    }

    /// The training in the background has made a better model: same camera,
    /// same cuts and measurements, sharper splats.
    private func adopt() async {
        let source = source, clip = notes.clip, cuts = notes.cuts, count = background.replaced
        guard background.scan == scan, count > adopted, canAdopt else { return }
        let loaded = try? await Task.detached(priority: .utility) { () -> (GaussianCloud, GaussianCloud, PreparedSplats) in
            let cloud = try SplatFile.load(contentsOf: source.url)
            let rest = clip == nil && cuts.isEmpty ? cloud : cloud.clipped(to: clip, cuts: cuts)
            return (cloud, rest, PreparedSplats(rest))
        }.value
        guard let (cloud, rest, prepared) = loaded, let next = try? MetalSplatRenderer(), (try? next.load(prepared)) != nil,
              !Task.isCancelled else { return }
        adopted = count
        var isShown = false
        let show: @MainActor @Sendable () -> Void = {
            guard !isShown else { return }
            isShown = true
            next.overdraw = renderer?.overdraw ?? false
            renderer = next
            uploaded = Contents(clip: clip, cuts: cuts)
            (self.cloud, shown) = (cloud, rest)
            (quality, objectBox) = (nil, nil)
            versions = ModelVersions.list(scan)
            renderVersion += 1
        }
        // With its detail right from the start, else the picture would be softer for a moment.
        if photoDetails { await loadDetails(into: next, of: cloud, cut: clip != nil || !cuts.isEmpty, near: show) }
        show()
    }
}

// MARK: Views (E72)

extension SplatViewerView {
    private var modeMenu: some View {
        Menu {
            Picker("Ansicht", selection: Binding(get: { mode }, set: show)) {
                ForEach(ViewerMode.allCases.filter { !$0.needsScan || !frames.isEmpty }) { Label($0.title, systemImage: $0.symbol).tag($0) }
            }
        } label: {
            Image(systemName: mode.symbol)
                .font(.body.weight(.semibold))
                .frame(width: 44, height: 44)
        }
        .buttonStyle(.glass)
        .buttonBorderShape(.circle)
        .tint(mode == .model ? nil : .white)
        .accessibilityLabel(Text("Darstellung"))
        .task(id: mode) { await computeQuality() }
    }

    private func show(_ new: ViewerMode) {
        guard new != mode else { return }
        if new == .photo {
            photoIndex = ScanFrameInfo.nearest(to: orbit.pose, in: frames) ?? 0
        } else if mode == .photo, frames.indices.contains(photoIndex) {
            // Go on from where the photo was taken.
            let pose = frames[photoIndex].cameraToWorld
            if insideStart != nil {
                orbit = OrbitCamera(pose: pose)
                inside = true
            } else {
                let way = pose.translation - outsideStart.target
                orbit = OrbitCamera(pose: pose, distance: max(0.1, (way * way).sum().squareRoot()))
            }
            orbit.fieldOfView = (insideStart ?? outsideStart).fieldOfView
        }
        withAnimation(.snappy) {
            mode = new
            closeCutting()
            measuring = false
        }
        renderer?.overdraw = new == .overdraw
        renderVersion += 1
    }

    @ViewBuilder private var legend: some View {
        if mode == .overdraw || mode == .quality {
            VStack(alignment: .leading, spacing: 8) {
                if mode == .overdraw {
                    HeatLegend(title: "Schichten je Pixel", scale: .overdraw, low: "1", high: "256 und mehr",
                               note: "Rot kostet am meisten Zeit beim Zeichnen.")
                } else if let quality {
                    HeatLegend(title: "Wie gut passt das Modell zu den Fotos?", scale: .quality, low: "gut", high: "schwach",
                               note: "Gut \(percent(quality.good)), mittel \(percent(quality.medium)), schwach \(percent(quality.weak)). Schwache Stellen: näher und ruhiger nachnehmen oder nachschärfen.")
                    HStack(spacing: 6) {
                        Circle().fill(Color(red: Double(ScanQuality.unseenColor.x), green: Double(ScanQuality.unseenColor.y),
                                            blue: Double(ScanQuality.unseenColor.z)))
                            .frame(width: 10, height: 10)
                        Text(scanMode == .component ? "Kaum fotografiert: \(percent(quality.unseen)), meist die Umgebung des Objekts"
                             : "Kaum fotografiert: \(percent(quality.unseen)), mit „Weiter scannen“ nachnehmen")
                            .font(.caption)
                    }
                } else if let qualityError {
                    Text(qualityError).font(.subheadline)
                } else {
                    Text("Vergleiche das Modell mit den Fotos …").font(.subheadline)
                    ProgressView(value: qualityProgress)
                }
            }
            .padding(14)
            .glassEffect(.regular, in: .rect(cornerRadius: Theme.cardRadius))
            .transition(.opacity)
        }
    }

    private func percent(_ share: Float) -> String { "\(Int((share * 100).rounded())) %" }

    /// Runs once per opened model, in the background; leaving the view stops it.
    private func computeQuality() async {
        guard mode == .quality, quality == nil, let cloud else { return }
        let root = source.url.deletingLastPathComponent(), frames = self.frames
        let report: @Sendable (Double) -> Void = { value in Task { @MainActor in qualityProgress = value } }
        qualityProgress = 0
        qualityError = nil
        let work = Task.detached(priority: .userInitiated) { () throws -> ScanQuality? in
            let pictures = try SplatSnapshots(cloud)
            return try ScanQuality(cloud: cloud, scan: ScanReconstructor(scan: root), frames: frames, render: pictures.image) { value in
                report(value)
                return !Task.isCancelled
            }
        }
        do {
            let result = try await withTaskCancellationHandler { try await work.value } onCancel: { work.cancel() }
            guard !Task.isCancelled else { return }
            quality = result
        } catch {
            guard !Task.isCancelled else { return }
            qualityError = String(localized: "Der Vergleich mit den Fotos ist fehlgeschlagen: \(error.localizedDescription)")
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
                Text(measureMessage ?? (pickingWall ? "Wand antippen" : pendingPoint == nil ? "Ersten Punkt setzen" : "Zweiten Punkt setzen"))
                    .font(.subheadline)
                Spacer(minLength: 0)
                if measurements.scale != 1 {
                    Text("Maßstab \(CalibrationView.factor(measurements.scale))")
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(.secondary)
                }
            }
            if !pickingWall {
                Text("Tippen setzt einen Punkt. Halten und ziehen setzt ihn mit der Lupe. Gesetzte Punkte lassen sich anfassen und verschieben. An Kanten und Ecken rasten sie spürbar ein.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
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
                    Text(MeasureOverlay.format(measurements, last))
                        .font(.title2.weight(.semibold).monospacedDigit())
                    Spacer(minLength: 0)
                    Button("Kontrollmaß") { calibrating = last }
                        .buttonStyle(.bordered)
                    undoButton
                    Button("Alle löschen", systemImage: "trash", role: .destructive) {
                        changeMeasurements { $0.segments.removeAll() }
                        pendingPoint = nil
                    }
                    .labelStyle(.iconOnly)
                    .buttonStyle(.bordered)
                }
                Text(toleranceNote)
                    .font(.caption)
                    .foregroundStyle(.secondary)
            } else if !measureHistory.isEmpty {
                HStack {
                    Spacer(minLength: 0)
                    undoButton
                }
            }
        }
        .padding(14)
        .glassEffect(.regular, in: .rect(cornerRadius: Theme.cardRadius))
        .transition(.move(edge: .bottom).combined(with: .opacity))
    }

    private var toleranceNote: LocalizedStringKey {
        measurements.reference == nil
            ? "In etwa 9 von 10 Fällen liegt das wahre Maß in diesem Bereich. Näher heranzoomen und ein Kontrollmaß von über 1 m machen es genauer."
            : "In etwa 9 von 10 Fällen liegt das wahre Maß in diesem Bereich. Näher heranzoomen macht es genauer."
    }

    /// Takes back the last change, also a moved point or "Alle löschen".
    private var undoButton: some View {
        Button("Rückgängig", systemImage: "arrow.uturn.backward") {
            withAnimation(.snappy) {
                if let last = measureHistory.popLast() { measurements = last } else if !measurements.segments.isEmpty { measurements.segments.removeLast() }
            }
        }
        .labelStyle(.iconOnly)
        .buttonStyle(.bordered)
    }

    private func changeMeasurements(_ change: (inout MeasurementSet) -> Void) {
        measureHistory.append(measurements)
        if measureHistory.count > 50 { measureHistory.removeFirst() }
        change(&measurements)
    }

    /// Camera of the view, counting in screen points.
    private func screenCamera(_ size: CGSize) -> RenderCamera {
        orbit.renderCamera(width: max(1, Int(size.width)), height: max(1, Int(size.height)))
    }

    /// How close to a point the finger has to touch to take hold of it.
    private static let grip: Float = 28

    /// The point under the finger; the open first one before all others.
    private func pointTarget(near place: CGPoint, camera: RenderCamera, reach: Float) -> (target: PointPlacer.Target, at: SIMD3<Float>)? {
        let finger = SIMD2<Float>(place)
        if let pendingPoint, let at = SplatPicker.screen(pendingPoint, camera: camera) {
            let way = at - finger
            if (way * way).sum().squareRoot() <= reach { return (.pending, pendingPoint) }
        }
        return measurements.end(near: finger, camera: camera, reach: reach).flatMap { end in measurements.point(end).map { (.end(end), $0) } }
    }

    private func pointGestures(_ renderer: MetalSplatRenderer, size: CGSize) -> PointGestures {
        let camera = screenCamera(size)
        return PointGestures(
            holds: { pointTarget(near: $0, camera: camera, reach: Self.grip) != nil },
            began: { place, new in
                guard !picking else { return }
                measureMessage = nil
                if !new, let found = pointTarget(near: place, camera: camera, reach: Self.grip) {
                    let at = SplatPicker.screen(found.at, camera: camera).map { CGPoint(x: CGFloat($0.x), y: CGFloat($0.y)) }
                    placer.begin(found.target, finger: place, point: at, camera: camera, renderer: renderer)
                } else {
                    placer.begin(.new, finger: place, point: nil, camera: camera, renderer: renderer)
                }
            },
            moved: { placer.move(to: $0) },
            ended: {
                guard let target = placer.drag?.target else { return }
                placer.end { hit in
                    guard let hit else { return say("Keine Fläche getroffen") }
                    set(target, at: hit, camera: camera)
                }
            },
            cancelled: { placer.cancel() })
    }

    /// The measurements with the point under the finger in its new place.
    private func liveMeasurements(size: CGSize) -> (set: MeasurementSet, pending: SIMD3<Float>?) {
        guard let drag = placer.drag, let hit = drag.look?.hit else { return (measurements, pendingPoint) }
        var live = measurements
        let camera = screenCamera(size)
        switch drag.target {
        case .end(let end):
            live.move(end, to: hit.point, error: error(hit, camera))
        case .pending:
            return (live, hit.point)
        case .new:
            guard let first = pendingPoint else { return (live, hit.point) }
            var s = MeasurementSet.Segment(a: first, b: hit.point, errorA: pendingError, errorB: error(hit, camera))
            s.id = Self.liveID
            live.segments.append(s)
        }
        return (live, pendingPoint)
    }

    private static let liveID = UUID()

    private func error(_ hit: GeometrySnap.Hit, _ camera: RenderCamera) -> MeasurementSet.PointError {
        let way = hit.point - camera.position
        return MeasurementSet.PointError(snapped: hit, from: camera.position, metersPerPoint: (way * way).sum().squareRoot() / camera.intrinsics.fy)
    }

    private func set(_ target: PointPlacer.Target, at hit: GeometrySnap.Hit, camera: RenderCamera) {
        switch target {
        case .end(let end): changeMeasurements { $0.move(end, to: hit.point, error: error(hit, camera)) }
        case .pending: (pendingPoint, pendingError) = (hit.point, error(hit, camera))
        case .new: add(hit.point, error(hit, camera))
        }
    }

    /// First or second point of a length.
    private func add(_ point: SIMD3<Float>, _ error: MeasurementSet.PointError?, weakest: Float = 1) {
        guard let first = pendingPoint else {
            (pendingPoint, pendingError) = (point, error)
            return
        }
        withAnimation(.snappy) {
            changeMeasurements { $0.segments.append(MeasurementSet.Segment(a: first, b: point, weakest: weakest, errorA: pendingError, errorB: error)) }
            pendingPoint = nil
        }
    }

    private func say(_ message: LocalizedStringKey) {
        measureMessage = message
        Task {
            try? await Task.sleep(for: .seconds(1.5))
            measureMessage = nil
        }
    }

    /// Finds the surface, edge or corner under a tap (off the main thread) and adds a point.
    private func pick(at location: CGPoint, size: CGSize) {
        guard let cloud = shown ?? cloud, let renderer, !picking, placer.drag == nil else { return }
        let camera = screenCamera(size)
        // On a point that is there already: go on measuring from exactly there.
        if !pickingWall, let found = pointTarget(near: location, camera: camera, reach: 14) {
            guard case .end(let end) = found.target, let s = measurements.segments.first(where: { $0.id == end.segment }) else { return }
            return add(found.at, end.first ? s.errorA : s.errorB)
        }
        picking = true
        Task {
            defer { picking = false }
            if !pickingWall, let hit = await placer.tap(at: location, camera: camera, renderer: renderer) {
                measureMessage = nil
                return add(hit.point, error(hit, camera))
            }
            let pixel = SIMD2<Float>(location)
            let hit = await Task.detached(priority: .userInitiated) { SplatPicker.pick(cloud, camera: camera, pixel: pixel) }.value
            guard let hit else { return say("Keine Fläche getroffen") }
            if pickingWall {
                pickingWall = false
                if let normal = SceneAlignment.wallNormal(cloud, splat: hit.splat) {
                    notes.wallNormal = normal
                    say("Wand als Achse für Exporte gesetzt")
                } else {
                    say("Keine Wand getroffen")
                }
                return
            }
            add(hit.point, MeasurementSet.PointError(hit: hit, from: camera.position, metersPerPoint: hit.distance / camera.intrinsics.fy), weakest: hit.coverage)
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
            if searching {
                HStack(spacing: 10) {
                    ProgressView().controlSize(.small)
                    Text("Suche das Objekt …").font(.subheadline)
                }
            } else if pendingCut != nil {
                pendingPanel
            } else if let drawing {
                HStack {
                    Text(drawing == .circle ? "Kreis von der Mitte nach außen ziehen" : "Rechteck von Ecke zu Ecke ziehen").font(.subheadline)
                    Spacer(minLength: 0)
                    Button("Abbrechen") { self.drawing = nil }.buttonStyle(.bordered)
                }
            } else {
                toolsPanel
            }
        }
        .padding(14)
        .glassEffect(.regular, in: .rect(cornerRadius: Theme.cardRadius))
        .transition(.move(edge: .bottom).combined(with: .opacity))
    }

    @ViewBuilder private var toolsPanel: some View {
        if let cutMessage { Text(cutMessage).font(.subheadline) }
        HStack(spacing: 6) {
            if scanMode == .component {
                tool("Vorschlag", "wand.and.rays") { proposeObject() }
            }
            tool("Kreis", "circle.dashed") { drawing = .circle }
            tool("Rechteck", "rectangle.dashed") { drawing = .rectangle }
            tool("Quader", "cube") { pendingCut = SplatCut(.box(startBox)) }
            tool("Zylinder", "cylinder") { pendingCut = SplatCut(.cylinder(startCylinder)) }
        }
        if !notes.cuts.isEmpty {
            HStack {
                Text("Schnitte: \(notes.cuts.count)").font(.subheadline.monospacedDigit())
                Spacer(minLength: 0)
                Button("Rückgängig", systemImage: "arrow.uturn.backward") { notes.cuts.removeLast() }
                    .buttonStyle(.bordered)
                Button("Alles zurückholen") { notes.cuts.removeAll() }
                    .buttonStyle(.bordered)
            }
            .font(.footnote)
        }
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
            let box = Binding(get: { notes.clip ?? sceneBox }, set: { if notes.clip != nil { notes.clip = $0 } })
            boxSliders(box, range: sceneBox)
        }
        if isCut, let shown {
            Text("\(shown.count.formatted()) von \(cloud?.count.formatted() ?? "–") Splats sichtbar")
                .font(.caption.monospacedDigit())
                .foregroundStyle(.secondary)
        }
    }

    private func tool(_ title: LocalizedStringKey, _ symbol: String, action: @escaping () -> Void) -> some View {
        Button {
            cutMessage = nil
            withAnimation(.snappy) { action() }
        } label: {
            VStack(spacing: 4) {
                Image(systemName: symbol).font(.title3).frame(height: 24)
                Text(title).font(.caption2).lineLimit(1).minimumScaleFactor(0.7)
            }
            .frame(maxWidth: .infinity, minHeight: 48)
        }
        .buttonStyle(.plain)
    }

    /// Adjust the shape while the part to go is red, then remove it.
    @ViewBuilder private var pendingPanel: some View {
        HStack {
            Text("Rot fällt weg").font(.subheadline.weight(.semibold))
            Spacer(minLength: 0)
            Button("Umkehren", systemImage: "arrow.left.arrow.right") { pendingCut?.keepsInside.toggle() }
                .buttonStyle(.bordered)
                .font(.footnote)
        }
        switch pendingCut?.shape {
        case .box(let box):
            boxSliders(Binding(get: { box }, set: { pendingCut?.shape = .box($0) }), range: shapeRange)
        case .cylinder(let c):
            let range = shapeRange, wide = max(range.max.x - range.min.x, range.max.z - range.min.z)
            slider("Radius", c.radius, 0.01...max(0.02, wide / 2)) { v in change(c) { $0.radius = v } }
            slider("Unten", c.base.y, range.min.y...max(range.max.y, range.min.y + 0.01)) { v in
                change(c) {
                    $0.height = max(0.01, c.base.y + c.height - v)
                    $0.base.y = v
                }
            }
            slider("Oben", c.base.y + c.height, range.min.y...max(range.max.y, range.min.y + 0.01)) { v in change(c) { $0.height = max(0.01, v - c.base.y) } }
            DisclosureGroup("Lage") {
                slider("Breite", c.base.x, range.min.x...max(range.max.x, range.min.x + 0.01)) { v in change(c) { $0.base.x = v } }
                slider("Tiefe", c.base.z, range.min.z...max(range.max.z, range.min.z + 0.01)) { v in change(c) { $0.base.z = v } }
            }
            .font(.subheadline)
        default:
            Text("Drehen und prüfen. Danach aus einer anderen Richtung noch einmal ziehen.")
                .font(.caption)
                .foregroundStyle(.secondary)
        }
        HStack {
            Button("Abbrechen") { withAnimation(.snappy) { pendingCut = nil } }
                .buttonStyle(.bordered)
            Spacer(minLength: 0)
            Button("Entfernen", systemImage: "scissors") {
                withAnimation(.snappy) {
                    if let pendingCut { notes.cuts.append(pendingCut) }
                    pendingCut = nil
                }
            }
            .buttonStyle(.borderedProminent)
            .tint(Theme.recording)
        }
    }

    private func change(_ cylinder: SplatCut.Cylinder, _ edit: (inout SplatCut.Cylinder) -> Void) {
        var c = cylinder
        edit(&c)
        pendingCut?.shape = .cylinder(c)
    }

    private func slider(_ title: LocalizedStringKey, _ value: Float, _ range: ClosedRange<Float>, set: @escaping (Float) -> Void) -> some View {
        HStack(spacing: 12) {
            Text(title).font(.caption).foregroundStyle(.secondary).frame(width: 52, alignment: .leading)
            Slider(value: Binding(get: { min(max(value, range.lowerBound), range.upperBound) }, set: set), in: range)
        }
    }

    @ViewBuilder private func boxSliders(_ box: Binding<ClipBox>, range: ClipBox) -> some View {
        axisSliders("Höhe", axis: 1, box, range)
        DisclosureGroup("Breite und Tiefe") {
            axisSliders("Breite", axis: 0, box, range)
            axisSliders("Tiefe", axis: 2, box, range)
        }
        .font(.subheadline)
    }

    /// Lower and upper bound of one axis of a box.
    private func axisSliders(_ title: LocalizedStringKey, axis: Int, _ box: Binding<ClipBox>, _ range: ClipBox) -> some View {
        let pad = 0.02 * max(0.01, range.max[axis] - range.min[axis])
        let limits = (range.min[axis] - pad)...(range.max[axis] + pad)
        func bound(_ upper: Bool) -> Binding<Float> {
            Binding(
                get: { min(max(upper ? box.wrappedValue.max[axis] : box.wrappedValue.min[axis], limits.lowerBound), limits.upperBound) },
                set: { value in
                    var b = box.wrappedValue
                    if upper { b.max[axis] = max(value, b.min[axis]) } else { b.min[axis] = min(value, b.max[axis]) }
                    box.wrappedValue = b
                }
            )
        }
        return VStack(alignment: .leading, spacing: 2) {
            Text(title).font(.caption).foregroundStyle(.secondary)
            HStack(spacing: 12) {
                Slider(value: bound(false), in: limits)
                Slider(value: bound(true), in: limits)
            }
        }
    }

    // MARK: Shapes (E74)

    /// Where box and cylinder start: around the object, else the middle of the scene.
    private var startBox: ClipBox {
        if let objectBox { return objectBox }
        let middle = (sceneBox.min + sceneBox.max) / 2, quarter = (sceneBox.max - sceneBox.min) / 4
        return ClipBox(min: SIMD3(middle.x - quarter.x, sceneBox.min.y, middle.z - quarter.z),
                       max: SIMD3(middle.x + quarter.x, sceneBox.max.y, middle.z + quarter.z))
    }

    private var startCylinder: SplatCut.Cylinder {
        let box = startBox, size = box.max - box.min
        return SplatCut.Cylinder(base: SIMD3((box.min.x + box.max.x) / 2, box.min.y, (box.min.z + box.max.z) / 2),
                                 radius: max(size.x, size.z) / 2, height: size.y)
    }

    /// Range of the sliders: twice the size of the start shape, so that they stay fine for small objects.
    private var shapeRange: ClipBox {
        let box = startBox, more = (box.max - box.min) / 2
        return ClipBox(min: box.min - more, max: box.max + more)
    }

    private func proposeObject() {
        guard let cloud, !searching else { return }
        cutMessage = nil
        if let objectBox {
            pendingCut = SplatCut(.box(objectBox))
            return
        }
        searching = true
        let cameras = frames.map { $0.camera(width: $0.intrinsics.width, height: $0.intrinsics.height) }
        Task {
            let found = await Task.detached(priority: .userInitiated) { ObjectProposal.find(in: cloud, cameras: cameras) }.value
            searching = false
            guard cutting else { return }
            withAnimation(.snappy) {
                if let found {
                    objectBox = found.box
                    pendingCut = SplatCut(.box(found.box))
                } else {
                    cutMessage = String(localized: "Kein einzelnes Objekt erkannt. Zieh einen Kreis darum.")
                }
            }
        }
    }

    private func closeCutting() {
        cutting = false
        pendingCut = nil
        drawing = nil
        cutMessage = nil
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

    /// Brings what the renderer holds in line with cuts and colors (off the
    /// main thread, after a short pause so that dragging a slider does not
    /// refilter on every step).
    private func applyContents() async {
        guard let cloud, let renderer, wanted != uploaded else { return }
        let next = wanted, quality = self.quality
        try? await Task.sleep(for: .milliseconds(120))
        guard !Task.isCancelled else { return }
        let (rest, prepared) = await Task.detached(priority: .userInitiated) { () -> (GaussianCloud, PreparedSplats) in
            let rest = cloud.clipped(to: next.clip, cuts: next.cuts)
            if let cut = next.pending { return (rest, PreparedSplats(rest.marked(cut))) }
            if next.painted, let quality { return (rest, PreparedSplats(quality.painted(cloud).clipped(to: next.clip, cuts: next.cuts))) }
            return (rest, PreparedSplats(rest))
        }.value
        guard !Task.isCancelled else { return }
        try? renderer.load(prepared)
        uploaded = next
        shown = rest
        renderVersion += 1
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
                            Button("Anzeigen", systemImage: "eye") { open(view) }
                            Button("Löschen", systemImage: "trash", role: .destructive) {
                                notes.views.removeAll { $0.id == view.id }
                            }
                        }
                    }
                }
            }
            Section("Darstellung") {
                if !frames.isEmpty {
                    Toggle("Fotodetails", systemImage: "camera.macro", isOn: $photoDetails)
                }
                // R4, off by default until measured on the device.
                Toggle("Hochskalieren (MetalFX)", systemImage: "arrow.up.left.and.arrow.down.right", isOn: $upscale)
                Toggle("Splats fallen beim Öffnen", systemImage: "cloud.rain", isOn: $fallsOnOpening)
                Toggle("Beim Kippen räumlich bewegen", systemImage: "gyroscope", isOn: $tilting)
                Button("Einstellungen …", systemImage: "gearshape") { showsSettings = true }
            }
        } label: {
            Label("Ansichten", systemImage: "bookmark")
        }
    }

    private func open(_ view: SavedView) {
        if mode == .photo { show(.model) }
        destination = nil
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
            let ms = timer.movingMilliseconds ?? timer.meanMilliseconds
            GlassCapsule {
                Text(Self.short(splats))
                Rectangle().fill(.white.opacity(0.3)).frame(width: 1, height: 16)
                Text(String(format: "%.0f ms", ms))
                    .foregroundStyle(ms > 16.7 ? Theme.warning : .primary)
            }
            .lineLimit(1)
            .fixedSize()
            .accessibilityLabel(Text("\(splats) Splats, \(String(format: "%.1f", ms)) Millisekunden GPU-Zeit pro Bild beim Bewegen"))
        }
    }

    /// Fits beside the buttons: German has no short form below a million.
    private static func short(_ n: Int) -> String {
        n < 100_000 ? n.formatted() : "\((Double(n) / 1_000_000).formatted(.number.precision(.fractionLength(2)))) Mio."
    }
}

/// What setting points needs to hear from the finger (E95).
struct PointGestures {
    /// Whether a point is there to take hold of.
    var holds: (CGPoint) -> Bool
    /// Took hold of a point, or stayed on a place to set a new one.
    var began: (CGPoint, _ new: Bool) -> Void
    var moved: (CGPoint) -> Void
    var ended: () -> Void
    var cancelled: () -> Void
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
    /// Joystick (-1...1 per axis, y forward) and the place a tap leads to (E73).
    var walk = SIMD2<Float>.zero
    @Binding var destination: SIMD3<Float>?
    /// Lets the splats fall into their places (E90); false again once they lie there.
    var falling: Binding<Bool> = .constant(false)
    /// Tilting the phone moves the camera a little (E91).
    var tilts = false
    var tiltStrength: Float = 1
    var tiltEase: Float = 0.12
    var onTilting: () -> Void = {}
    /// Set while measuring: points are taken hold of and new ones set with the magnifier.
    var points: PointGestures?
    /// Place and the camera drawn there.
    var onTap: (CGPoint, OrbitCamera) -> Void = { _, _ in }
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
        coordinator.setsPoints = points != nil
        if walk != .zero || destination != nil { coordinator.startWalking(view) }
        // Left in the middle of the fall (other view, other version): all in place.
        if falling.wrappedValue { coordinator.startFalling(view) } else { renderer.entranceTime = nil }
        coordinator.setTilt(strength: tiltStrength, ease: tiltEase, view)
        if tilts { coordinator.startTilting(view) }
        guard coordinator.orbit != orbit || coordinator.version != version || coordinator.upscale != upscale else { return }
        if coordinator.orbit != orbit { coordinator.moved(view) }
        coordinator.orbit = orbit
        coordinator.version = version
        coordinator.upscale = upscale
        view.setNeedsDisplay()
    }

    static func dismantleUIView(_ view: MTKView, coordinator: Coordinator) { coordinator.stopTilting() }

    @MainActor
    final class Coordinator: NSObject, MTKViewDelegate, UIGestureRecognizerDelegate {
        var parent: MetalSplatView
        /// Changes when another version is shown.
        var renderer: MetalSplatRenderer { parent.renderer }
        let queue: (any MTLCommandQueue)?
        var orbit = OrbitCamera(target: .zero, distance: 2)
        var version = 0
        var upscale = false
        private var upscaler: MetalFXUpscaler?
        private var motion = MotionResolution()
        private var moving = false
        private var movingSince = 0.0
        private var settle: Task<Void, Never>?
        /// Time of the last step while walking, nil when standing.
        private var lastStep: CFTimeInterval?
        private var falls = false
        /// Time of the first picture of the fall.
        private var fallBegan: CFTimeInterval?
        private var tilt = TiltEffect()
        private lazy var sensor = CMMotionManager()
        /// Asks the sensor while the picture follows it; also ends the effect gently.
        private var tiltLink: CADisplayLink?
        private var lastTilt: CFTimeInterval?
        private weak var tiltView: MTKView?
        /// What is on the screen.
        private var shown: OrbitCamera { tilt.applied(to: orbit, inside: parent.inside) }

        init(_ parent: MetalSplatView) {
            self.parent = parent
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
            // At once on a point, after a moment elsewhere.
            let grab = UILongPressGestureRecognizer(target: self, action: #selector(movePoint(_:)))
            grab.minimumPressDuration = 0
            let hold = UILongPressGestureRecognizer(target: self, action: #selector(movePoint(_:)))
            hold.minimumPressDuration = 0.25
            for gesture in [grab, hold] {
                gesture.delegate = self
                gesture.isEnabled = false
            }
            (self.double, self.grab, self.hold) = (double, grab, hold)
            for gesture in [turn, shift, pinch, double, tap, grab, hold] { view.addGestureRecognizer(gesture) }
        }

        private weak var double: UITapGestureRecognizer?
        private weak var grab: UILongPressGestureRecognizer?
        private weak var hold: UILongPressGestureRecognizer?
        /// Where and when the finger touched a point; nil once it moves it.
        private var touched: (place: CGPoint, time: CFTimeInterval)?

        /// Two points close in time must not count as a double tap.
        var setsPoints = false {
            didSet {
                guard setsPoints != oldValue else { return }
                double?.isEnabled = !setsPoints
                grab?.isEnabled = setsPoints
                hold?.isEnabled = setsPoints
            }
        }

        func gestureRecognizer(_ gesture: UIGestureRecognizer, shouldReceive touch: UITouch) -> Bool {
            guard gesture === grab || gesture === hold else { return true }
            return (parent.points?.holds(touch.location(in: gesture.view)) ?? false) == (gesture === grab)
        }

        @objc private func movePoint(_ gesture: UILongPressGestureRecognizer) {
            guard let points = parent.points else { return }
            let place = gesture.location(in: gesture.view), now = CACurrentMediaTime()
            switch gesture.state {
            case .began:
                if gesture === grab { touched = (place, now) } else { points.began(place, true) }
            case .changed:
                if let touched {
                    // A touch without a movement is a tap on the point.
                    let dx = place.x - touched.place.x, dy = place.y - touched.place.y
                    guard dx * dx + dy * dy > 9 else { return }
                    self.touched = nil
                    points.began(touched.place, false)
                }
                points.moved(place)
            case .ended:
                if touched != nil {
                    touched = nil
                    parent.onTap(place, shown)
                } else {
                    points.ended()
                }
            default:
                touched = nil
                points.cancelled()
            }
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
        @objc private func tap(_ gesture: UITapGestureRecognizer) { parent.onTap(gesture.location(in: gesture.view), shown) }

        // MARK: Tilting (E91)

        func setTilt(strength: Float, ease: Float, _ view: MTKView) {
            guard tilt.strength != strength || tilt.ease != ease else { return }
            (tilt.strength, tilt.ease) = (strength, ease)
            view.setNeedsDisplay()
        }

        func startTilting(_ view: MTKView) {
            guard tiltLink == nil, sensor.isDeviceMotionAvailable else { return }
            tiltView = view
            sensor.deviceMotionUpdateInterval = 1 / 100
            sensor.startDeviceMotionUpdates()
            let link = CADisplayLink(target: self, selector: #selector(followTilt(_:)))
            link.preferredFrameRateRange = CAFrameRateRange(minimum: 60, maximum: 60, preferred: 60)
            link.add(to: .main, forMode: .common)
            tiltLink = link
        }

        /// The link holds on to this object, so it has to end with the view.
        func stopTilting() {
            guard let tiltLink else { return }
            tiltLink.invalidate()
            self.tiltLink = nil
            lastTilt = nil
            sensor.stopDeviceMotionUpdates()
        }

        @objc private func followTilt(_ link: CADisplayLink) {
            guard let view = tiltView else { return stopTilting() }
            let seconds = Float(link.timestamp - (lastTilt ?? link.timestamp))
            lastTilt = link.timestamp
            var changed = false
            if parent.tilts {
                guard let rate = sensor.deviceMotion?.rotationRate else { return }
                let turns = switch view.window?.windowScene?.effectiveGeometry.interfaceOrientation {
                case .landscapeRight: 1
                case .portraitUpsideDown: 2
                case .landscapeLeft: 3
                default: 0
                }
                changed = tilt.turn(rate: SIMD3(Float(rate.x), Float(rate.y), Float(rate.z)), seconds: seconds, quarterTurns: turns)
            } else {
                changed = tilt.release(seconds: seconds)
                if tilt.isResting { stopTilting() }
            }
            guard changed else { return }
            if tilt.isMoving { parent.onTilting() }
            // A hand is never quite still: do not switch between coarse and sharp all the time.
            moved(view, settles: 0.4)
            view.setNeedsDisplay()
        }

        // MARK: Drawing

        /// Coarser while the camera moves, sharp again shortly after it rests.
        func moved(_ view: MTKView, settles: Double = 0.15) {
            if !moving { movingSince = CACurrentMediaTime() }
            moving = true
            settle?.cancel()
            settle = Task { [weak self, weak view] in
                try? await Task.sleep(for: .seconds(settles))
                guard !Task.isCancelled, let self else { return }
                moving = false
                renderer.details?.limit = nil
                view?.setNeedsDisplay()
            }
        }

        /// Draws continuously as long as the camera walks by itself.
        func startWalking(_ view: MTKView) {
            guard lastStep == nil else { return }
            lastStep = CACurrentMediaTime()
            run(view)
        }

        /// The clock starts with the first picture, not while the view is still being set up.
        func startFalling(_ view: MTKView) {
            guard !falls else { return }
            falls = true
            fallBegan = nil
            renderer.entranceTime = 0
            run(view)
        }

        private func run(_ view: MTKView) {
            view.preferredFramesPerSecond = 60
            view.enableSetNeedsDisplay = false
            view.isPaused = false
        }

        /// Back to drawing only when something changes.
        private func rest(_ view: MTKView) {
            guard lastStep == nil, !falls else { return }
            view.isPaused = true
            view.enableSetNeedsDisplay = true
            view.preferredFramesPerSecond = 120
            moved(view) // sharp once more
        }

        private func fall(_ view: MTKView) {
            guard falls else { return }
            let now = CACurrentMediaTime(), began = fallBegan ?? now
            fallBegan = began
            let time = Float(now - began)
            if time < SplatEntrance.duration {
                renderer.entranceTime = time
                moved(view)
            } else {
                renderer.entranceTime = nil
                falls = false
                parent.falling.wrappedValue = false
                rest(view)
            }
        }

        private func step(_ view: MTKView) {
            guard let last = lastStep else { return }
            let now = CACurrentMediaTime(), seconds = Float(min(0.1, max(0, now - last)))
            var camera = parent.orbit
            if parent.walk != .zero {
                let speed = OrbitCamera.walkingSpeed(parent.walk) * seconds
                camera.walk(right: speed.x, ahead: speed.y)
                if parent.destination != nil { parent.destination = nil } // the thumb decides
            } else if let place = parent.destination {
                if camera.glide(to: place, seconds: seconds) { parent.destination = nil }
            } else {
                lastStep = nil
                rest(view)
                return
            }
            lastStep = now
            parent.orbit = camera
            orbit = camera
            moved(view)
        }

        func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {
            view.setNeedsDisplay() // rotation or resize: draw once at the new size
        }

        func draw(in view: MTKView) {
            step(view)
            fall(view)
            guard let queue, let pass = view.currentRenderPassDescriptor, let drawable = view.currentDrawable,
                  let commandBuffer = queue.makeCommandBuffer() else { return }
            let size = view.drawableSize
            let width = Int(size.width), height = Int(size.height), orbit = shown
            motion.update(secondsPerPixel: renderer.timer.secondsPerPixel, fullPixels: width * height)
            var factor: Float = upscale ? MetalFXUpscaler.defaultFactor : 1
            if moving {
                factor = min(factor, motion.factor)
                let last = renderer.timer.last
                motion.moved(seconds: last.seconds, frame: last.frame, since: CACurrentMediaTime() - movingSince)
            }
            renderer.isMoving = moving
            // The full detail comes back as soon as the camera rests.
            renderer.details?.limit = moving ? motion.photos : nil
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
            // Photos still fade in or out (E92).
            if let details = renderer.details, !details.isResting, view.isPaused {
                Task { [weak view] in view?.setNeedsDisplay() }
            }
        }
    }
}

// MARK: Drawing a cut (E74)

enum DrawnShape { case circle, rectangle }

/// Takes one drag over the picture and shows the shape meanwhile.
struct DrawShapeView: View {
    let shape: DrawnShape
    let onDrawn: (CGPoint, CGPoint) -> Void
    @State private var drag: (start: CGPoint, end: CGPoint)?

    var body: some View {
        ZStack {
            Color.black.opacity(0.15)
            if let drag {
                let dx = drag.end.x - drag.start.x, dy = drag.end.y - drag.start.y
                switch shape {
                case .circle:
                    let radius = (dx * dx + dy * dy).squareRoot()
                    Circle().stroke(Theme.warning, lineWidth: 3)
                        .frame(width: 2 * radius, height: 2 * radius)
                        .position(drag.start)
                case .rectangle:
                    Rectangle().stroke(Theme.warning, lineWidth: 3)
                        .frame(width: abs(dx), height: abs(dy))
                        .position(x: drag.start.x + dx / 2, y: drag.start.y + dy / 2)
                }
            }
        }
        .contentShape(Rectangle())
        .gesture(
            DragGesture(minimumDistance: 4)
                .onChanged { drag = ($0.startLocation, $0.location) }
                .onEnded { value in
                    drag = nil
                    let dx = value.location.x - value.startLocation.x, dy = value.location.y - value.startLocation.y
                    if max(abs(dx), abs(dy)) > 15 { onDrawn(value.startLocation, value.location) }
                }
        )
    }
}

// MARK: Photo and model side by side (E72)

/// Decodes photos and draws the model from the same place, off the main thread.
private actor PhotoComparer {
    private let pictures: SplatSnapshots
    private let scan: ScanReconstructor

    init(cloud: GaussianCloud, scan: URL) throws {
        pictures = try SplatSnapshots(cloud)
        self.scan = ScanReconstructor(scan: scan)
    }

    func pair(_ frame: ScanFrameInfo) throws -> (photo: UIImage, model: UIImage)? {
        let photo = try scan.image(frame, width: 1920)
        let model = try pictures.image(frame.camera(width: photo.width, height: photo.height)).exposed(like: photo)
        let turns = frame.cameraToWorld.uprightQuarterTurns
        guard let a = UIImage(photo, quarterTurns: turns), let b = UIImage(model, quarterTurns: turns) else { return nil }
        return (a, b)
    }
}

struct PhotoCompareView: View {
    let cloud: GaussianCloud
    let scan: URL
    let frames: [ScanFrameInfo]
    @Binding var index: Int

    @State private var comparer: PhotoComparer?
    @State private var pair: (photo: UIImage, model: UIImage)?
    @State private var split: CGFloat = 0.5
    @State private var errorMessage: String?

    var body: some View {
        VStack(spacing: 12) {
            Spacer(minLength: 0)
            if let pair {
                comparison(pair)
            } else if let errorMessage {
                Text(errorMessage).font(.subheadline).foregroundStyle(.white)
            } else {
                ProgressView().tint(.white)
            }
            Spacer(minLength: 0)
            HStack(spacing: 12) {
                Button("Vorheriges Foto", systemImage: "chevron.left") { index = max(0, index - 1) }
                    .labelStyle(.iconOnly)
                    .buttonStyle(.bordered)
                Slider(value: Binding(get: { Double(index) }, set: { index = min(frames.count - 1, max(0, Int($0.rounded()))) }),
                       in: 0...Double(max(1, frames.count - 1)))
                Button("Nächstes Foto", systemImage: "chevron.right") { index = min(frames.count - 1, index + 1) }
                    .labelStyle(.iconOnly)
                    .buttonStyle(.bordered)
            }
            caption
        }
        .padding(.horizontal, 16)
        .padding(.bottom, 64) // the button for the views stays below
        .task(id: index) { await load() }
    }

    private var caption: some View {
        let blurred = frames.indices.contains(index) && frames[index].blurAt960 > 4
        return Text("Foto \(index + 1) von \(frames.count)\(blurred ? String(localized: ", verwackelt") : "")")
            .font(.caption.monospacedDigit())
            .foregroundStyle(.secondary)
    }

    private func comparison(_ pair: (photo: UIImage, model: UIImage)) -> some View {
        GeometryReader { geometry in
            let width = geometry.size.width
            ZStack(alignment: .leading) {
                Image(uiImage: pair.model).resizable()
                Image(uiImage: pair.photo).resizable()
                    .mask(alignment: .leading) { Rectangle().frame(width: width * split) }
                Rectangle().fill(.white).frame(width: 2).offset(x: width * split - 1)
            }
            .overlay(alignment: .topLeading) { label("Foto") }
            .overlay(alignment: .topTrailing) { label("Modell") }
            .contentShape(Rectangle())
            .gesture(DragGesture(minimumDistance: 0).onChanged { split = min(1, max(0, $0.location.x / max(1, width))) })
        }
        .aspectRatio(pair.photo.size.width / max(1, pair.photo.size.height), contentMode: .fit)
        .clipShape(.rect(cornerRadius: 12))
        .accessibilityLabel(Text("Links das Foto, rechts das Modell. Ziehen verschiebt die Grenze."))
    }

    private func label(_ text: LocalizedStringKey) -> some View {
        Text(text)
            .font(.caption.weight(.semibold))
            .padding(.horizontal, 10)
            .padding(.vertical, 5)
            .glassEffect(.regular, in: .capsule)
            .padding(8)
    }

    private func load() async {
        // Dragging the slider passes many photos: only where it rests.
        if pair != nil { try? await Task.sleep(for: .milliseconds(120)) }
        guard !Task.isCancelled, frames.indices.contains(index) else { return }
        do {
            if comparer == nil {
                let cloud = self.cloud, scan = self.scan
                comparer = try await Task.detached(priority: .userInitiated) { try PhotoComparer(cloud: cloud, scan: scan) }.value
            }
            let next = try await comparer?.pair(frames[index])
            guard !Task.isCancelled else { return }
            pair = next
            errorMessage = nil
        } catch {
            guard !Task.isCancelled else { return }
            pair = nil
            errorMessage = String(localized: "Foto nicht lesbar: \(error.localizedDescription)")
        }
    }
}
