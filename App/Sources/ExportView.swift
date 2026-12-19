import LiveSplatCore
import SwiftUI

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
            .navigationTitle("Exportieren")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Schließen") { dismiss() }
                }
                ToolbarItem(placement: .confirmationAction) {
                    if working {
                        ProgressView()
                    } else {
                        Button("Exportieren", action: export)
                    }
                }
            }
            .onChange(of: options) { result = nil }
            .alert("Export nicht möglich", isPresented: Binding(get: { errorMessage != nil }, set: { if !$0 { errorMessage = nil } })) {
                Button("OK") { errorMessage = nil }
            } message: {
                Text(errorMessage ?? "")
            }
        }
    }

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
