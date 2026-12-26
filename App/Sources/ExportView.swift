import LiveSplatCore
import SwiftUI

/// What a mesh export (E75) needs beyond the splats: the whole model and its scan.
struct MeshSource {
    let cloud: GaussianCloud
    let scan: URL
    /// Cuts, scale and planes; format, detail and alignment come from the sheet.
    let options: MeshExportOptions
}

/// Export sheet of the viewer (M8): format, axes, alignment and Quest budget,
/// then the share sheet. Files also stay in "Auf meinem iPhone › LiveSplat › Exporte".
struct ExportView: View {
    let cloud: GaussianCloud
    let title: String
    /// Extra line under the splat count, e.g. that only the clip box is exported.
    var note: String? = nil
    /// Wall chosen in the viewer; nil aligns automatically.
    var wallNormal: SIMD3<Float>? = nil
    /// ARKit planes of the scan, the second source for floor and walls.
    var planes: [ScanPlane] = []
    /// nil for files without their scan: splats only.
    var mesh: MeshSource? = nil
    /// Training of this model that still goes on (E94).
    var training: BackgroundTrainer? = nil
    /// The viewer shows more than the splats hold (E92).
    var showsPhotoDetails = false

    private enum Kind: String { case splats, mesh }

    @AppStorage("export.kind") private var kind = Kind.splats
    @AppStorage("export.meshFormat") private var meshFormat = MeshFormat.glb
    @AppStorage("export.meshDetail") private var detail = MeshExportOptions.Detail.fine
    @AppStorage("export.meshFlatten") private var flatten = true
    @State private var meshProgress: (phase: ScanMesher.Phase, share: Double)?
    @State private var meshResult: MeshExporter.Result?
    @State private var meshWork: Task<Void, Never>?
    @AppStorage("export.format") private var format: SplatExportFormat = .spz
    @AppStorage("export.plyAxes") private var plyAxes: AxisConvention = .rdf
    @AppStorage("export.align") private var align = true
    @AppStorage("export.quest") private var questBudget = false
    @State private var working = false
    @State private var result: SplatExporter.Result?
    @State private var errorMessage: String?
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            Form {
                if mesh != nil {
                    Section {
                        Picker("Art", selection: $kind) {
                            Text("Splats").tag(Kind.splats)
                            Text("3D-Netz").tag(Kind.mesh)
                        }
                        .pickerStyle(.segmented)
                        .listRowBackground(Color.clear)
                        .listRowInsets(EdgeInsets())
                    } footer: {
                        Text(isMesh ? "Dreiecke mit Fototextur für Blender, CAD, AR und 3D-Druck. Ein maßstäbliches Abbild, kein bearbeitbares CAD-Modell."
                                    : "Das Modell, wie du es hier siehst.")
                    }
                    .disabled(working)
                }
                if let training, training.isRunning || training.isComplete && training.fraction > 0 { trainingSection(training) }
                if isMesh { meshSections } else { splatSections }
            }
            .navigationTitle("Exportieren")
            .navigationBarTitleDisplayMode(.inline)
            .interactiveDismissDisabled(meshWork != nil)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    if let meshWork {
                        Button("Abbrechen") { meshWork.cancel() }
                    } else {
                        Button("Schließen") { dismiss() }
                    }
                }
                ToolbarItem(placement: .confirmationAction) {
                    if working {
                        ProgressView()
                    } else {
                        Button("Exportieren") { if isMesh { exportMesh() } else { export() } }
                    }
                }
            }
            .onChange(of: options) { result = nil }
            .onChange(of: [meshFormat.rawValue, detail.rawValue, "\(align)", "\(flatten)"]) { meshResult = nil }
            // Both at once would need too much memory, and the file should hold one model only.
            .onChange(of: working) { training?.setPaused(working, by: .export) }
            .onDisappear {
                meshWork?.cancel()
                training?.setPaused(false, by: .export)
            }
            .alert("Export nicht möglich", isPresented: Binding(get: { errorMessage != nil }, set: { if !$0 { errorMessage = nil } })) {
                Button("OK") { errorMessage = nil }
            } message: {
                Text(errorMessage ?? "")
            }
        }
    }

    private var isMesh: Bool { mesh != nil && kind == .mesh }

    private func trainingSection(_ training: BackgroundTrainer) -> some View {
        Section {
            if training.isRunning {
                ProgressView(value: min(max(training.fraction, 0), 1)) {
                    Text("Das Modell wird noch schärfer")
                } currentValueLabel: {
                    Text("noch \(RunReport.clock(training.remaining))")
                }
                .tint(Theme.accent)
            } else {
                Label("Das Modell ist fertig gerechnet", systemImage: "checkmark.circle.fill")
            }
        } footer: {
            if training.isRunning {
                Text("Für die beste Qualität kurz warten: Das iPhone rechnet hier weiter. Exportieren geht auch sofort.")
            }
        }
    }

    @ViewBuilder private var splatSections: some View {
        Section {
            Picker("Format", selection: $format) {
                ForEach(SplatExportFormat.allCases, id: \.self) { Text($0.title).tag($0) }
            }
            .pickerStyle(.segmented)
            .listRowBackground(Color.clear)
            .listRowInsets(EdgeInsets())
        } footer: {
            Text(format.explanation)
        }

        Section {
            if format == .ply {
                Picker("Achsen", selection: $plyAxes) {
                    Text("COLMAP (Y unten)").tag(AxisConvention.rdf)
                    Text("Y oben").tag(AxisConvention.rub)
                }
            }
            Toggle(isOn: $align) {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Boden auf Y = 0, Wände achsparallel")
                    if wallNormal != nil {
                        Text("an der angetippten Wand").font(.caption).foregroundStyle(.secondary)
                    } else if !planes.isEmpty {
                        Text("mit den ARKit-Ebenen des Scans").font(.caption).foregroundStyle(.secondary)
                    }
                }
            }
            Toggle(isOn: $questBudget) {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Quest-Preset")
                    Text("höchstens \(SplatExportOptions.questBudget.formatted()) Splats")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }
            .disabled(cloud.count <= SplatExportOptions.questBudget)
        } footer: {
            VStack(alignment: .leading, spacing: 4) {
                Text("\(cloud.count.formatted()) Splats, in Metern. Das Preset behält die Splats mit dem größten Anteil am Bild.")
                if let note { Text(note) }
                if showsPhotoDetails { Text("Fotodetails gibt es nur in der App. Exportiert werden die Splats selbst.") }
            }
        }

        if let result {
            Section("Exportiert") {
                LabeledContent("Datei", value: result.url.lastPathComponent)
                LabeledContent("Größe", value: ByteCountFormatter.string(fromByteCount: Int64(result.bytes), countStyle: .file))
                LabeledContent("Splats", value: result.splats.formatted())
                if align {
                    LabeledContent("Boden", value: result.alignment.floorHeight == nil ? "nicht erkannt, tiefste Punkte" : "erkannt")
                    LabeledContent("Drehung", value: "\(Int((result.alignment.yaw * 180 / .pi).rounded()))°")
                }
                ShareLink(item: result.url) {
                    Label("Teilen", systemImage: "square.and.arrow.up")
                }
            }
        }
    }

    // MARK: Mesh (E75)

    @ViewBuilder private var meshSections: some View {
        Section {
            Picker("Format", selection: $meshFormat) {
                ForEach(MeshFormat.allCases, id: \.self) { Text($0.title).tag($0) }
            }
            .pickerStyle(.segmented)
            .listRowBackground(Color.clear)
            .listRowInsets(EdgeInsets())
        } footer: {
            Text(meshFormat.explanation)
        }
        .disabled(working)

        Section {
            Picker("Feinheit", selection: $detail) {
                ForEach(MeshExportOptions.Detail.allCases, id: \.self) { Text($0.title).tag($0) }
            }
            Toggle("Große Flächen glätten", isOn: $flatten)
            Toggle("Boden auf Y = 0, Wände achsparallel", isOn: $align)
        } footer: {
            VStack(alignment: .leading, spacing: 4) {
                Text("Glätten nimmt Wänden, Böden und Tischen die Dellen aus der Messung. Für flache Reliefs ausschalten.")
                Text(meshFormat.hasTexture
                     ? "Höchstens \(detail.triangles.formatted()) Dreiecke, \(detail.texturePages) × Textur mit \(detail.textureSize.formatted()) Pixeln Kantenlänge."
                     : "Höchstens \(detail.triangles.formatted()) Dreiecke.")
                Text("Glas, Spiegel und sehr dünne Teile kann ein Netz schlechter zeigen als die Splats.")
                if let note { Text(note) }
            }
        }
        .disabled(working)

        if let meshProgress {
            Section {
                ProgressView(value: meshProgress.share) { Text(meshProgress.phase.title) }
            } footer: {
                Text("Lass die App offen, bis die Datei fertig ist.")
            }
        }

        if let meshResult {
            Section("Exportiert") {
                LabeledContent("Datei", value: meshResult.url.lastPathComponent)
                LabeledContent("Größe", value: ByteCountFormatter.string(fromByteCount: Int64(meshResult.bytes), countStyle: .file))
                LabeledContent("Dreiecke", value: meshResult.triangles.formatted())
                LabeledContent("Raster der Form", value: millimeters(meshResult.voxel))
                if let pixel = meshResult.pixel { LabeledContent("Bildpunkt der Textur", value: millimeters(pixel)) }
                ShareLink(item: meshResult.url) {
                    Label("Teilen", systemImage: "square.and.arrow.up")
                }
            }
        }
    }

    private func millimeters(_ meters: Float) -> String { "\((Double(meters) * 1000).formatted(.number.precision(.fractionLength(1)))) mm" }

    private func exportMesh() {
        guard let mesh, meshWork == nil else { return }
        var options = mesh.options
        options.format = meshFormat
        options.detail = detail
        options.flatten = flatten
        options.align = align
        let final = options, cloud = mesh.cloud, scan = mesh.scan, name = Self.fileName(title) + " Netz"
        working = true
        meshResult = nil
        meshProgress = (.depth, 0)
        UIApplication.shared.isIdleTimerDisabled = true
        meshWork = Task {
            let report: @Sendable (ScanMesher.Phase, Double) -> Void = { phase, share in
                Task { @MainActor in if meshWork != nil { meshProgress = (phase, share) } }
            }
            do {
                let directory = try Self.exportDirectory()
                let work = Task.detached(priority: .userInitiated) { () throws -> MeshExporter.Result? in
                    let pictures = try SplatSnapshots(cloud)
                    return try MeshExporter.export(ScanReconstructor(scan: scan), cloud: cloud, name: name, to: directory, options: final,
                                                   depth: pictures.depth) { phase, share in
                        report(phase, share)
                        return !Task.isCancelled
                    }
                }
                let result = try await withTaskCancellationHandler { try await work.value } onCancel: { work.cancel() }
                if !Task.isCancelled { meshResult = result }
            } catch MeshExporter.Failure.noSurface {
                errorMessage = String(localized: "In diesem Ausschnitt wurde keine Oberfläche gefunden.")
            } catch {
                if !Task.isCancelled { errorMessage = error.localizedDescription }
            }
            meshWork = nil
            meshProgress = nil
            working = false
            UIApplication.shared.isIdleTimerDisabled = false
        }
    }

    // MARK: Splats

    private var options: SplatExportOptions {
        var options = SplatExportOptions(format: format, plyAxes: plyAxes, align: align,
                                         maxSplats: questBudget && cloud.count > SplatExportOptions.questBudget ? SplatExportOptions.questBudget : nil)
        options.wallNormal = wallNormal
        options.planes = planes
        return options
    }

    private func export() {
        let cloud = cloud, options = options, name = Self.fileName(title)
        working = true
        Task {
            do {
                let directory = try Self.exportDirectory()
                let result = try await Task.detached(priority: .userInitiated) {
                    try SplatExporter.export(cloud, name: name, to: directory, options: options)
                }.value
                self.result = result
            } catch {
                errorMessage = error.localizedDescription
            }
            working = false
        }
    }

    static func exportDirectory() throws -> URL {
        let documents = try FileManager.default.url(for: .documentDirectory, in: .userDomainMask, appropriateFor: nil, create: true)
        return documents.appendingPathComponent("Exporte", isDirectory: true)
    }

    /// "Raum · 18. Dez., 14:30" -> "Raum 18. Dez. 14-30".
    static func fileName(_ title: String) -> String {
        var title = title
        let ext = (title as NSString).pathExtension.lowercased()
        if SplatFile.extensions.contains(ext) { title = (title as NSString).deletingPathExtension }
        let forbidden = CharacterSet(charactersIn: "/\\:?%*|\"<>·,")
        let parts = title.components(separatedBy: forbidden).map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
        let name = parts.joined(separator: " ")
        return name.isEmpty ? "LiveSplat" : name
    }
}

extension SplatExportFormat {
    var title: LocalizedStringKey {
        switch self {
        case .spz: ".spz"
        case .ply: ".ply"
        case .glb: "glTF"
        }
    }

    var explanation: LocalizedStringKey {
        switch self {
        case .spz: "Kompakt, drei- bis siebenmal kleiner als .ply. Zum Teilen, für SuperSplat und die Quest."
        case .ply: "3DGS-Standard für Desktop-Werkzeuge wie SuperSplat, gsplat, Brush und Blender."
        case .glb: "glTF mit KHR_gaussian_splatting für Engines und das Web. Programme ohne Splat-Unterstützung zeigen eine Punktwolke."
        }
    }
}

extension MeshFormat {
    var title: LocalizedStringKey {
        switch self {
        case .glb: "GLB"
        case .usdz: "USDZ"
        case .obj: "OBJ"
        case .stl: "STL"
        }
    }

    var explanation: LocalizedStringKey {
        switch self {
        case .glb: "Alles in einer Datei: für Blender, SketchUp, Rhino, Unity, Unreal und das Web. In Metern."
        case .usdz: "Für iPhone, iPad und Mac: Vorschau, AR im Raum und Cinema 4D. In Metern."
        case .obj: "Mit Textur als .zip, liest fast jedes 3D-Programm. In Metern."
        case .stl: "Nur die Form ohne Farbe, für CAD und 3D-Druck. In Millimetern, Z oben."
        }
    }
}

extension MeshExportOptions.Detail {
    var title: LocalizedStringKey {
        switch self {
        case .light: "Leicht"
        case .fine: "Fein"
        case .maximum: "Maximal"
        }
    }
}

extension ScanMesher.Phase {
    var title: LocalizedStringKey {
        switch self {
        case .depth: "Oberfläche aus Splats und LiDAR sammeln"
        case .surface: "Netz bilden"
        case .simplify: "Netz vereinfachen"
        case .texture: "Textur aus den Fotos"
        }
    }
}
