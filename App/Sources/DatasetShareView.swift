import LiveSplatCore
import SwiftUI

/// Packs a scan into one .zip for training on a PC, as the Nerfstudio dataset
/// it is stored as or in COLMAP's layout, then offers the share sheet.
struct DatasetShareView: View {
    let scan: ScanSummary

    enum Format: String, CaseIterable, Identifiable {
        case nerfstudio, colmap
        var id: String { rawValue }
        var title: String {
            switch self {
            case .nerfstudio: "Nerfstudio"
            case .colmap: "COLMAP"
            }
        }
        var explanation: LocalizedStringKey {
            switch self {
            case .nerfstudio: "Der ganze Scan: Bilder, Tiefe, Konfidenz, Posen und Splats, metrisch. Für Nerfstudio, Brush und eigene Skripte."
            case .colmap: "Bilder, Kameras und Startpunkte in der Ordnung von COLMAP, metrisch. Für 3D Gaussian Splatting, gsplat, Postshot und andere. Tiefe und Splats sind nicht dabei."
            }
        }
    }

    @AppStorage("dataset.format") private var format = Format.nerfstudio
    @State private var packing = false
    @State private var showsPeople = false
    @State private var fraction = 0.0
    @State private var archive: URL?
    @State private var errorMessage: String?
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            VStack(spacing: 20) {
                if let archive {
                    Image(systemName: "doc.zipper")
                        .font(.system(size: 48))
                        .foregroundStyle(.tint)
                    Text(archive.lastPathComponent).font(.headline)
                    if let size = try? archive.resourceValues(forKeys: [.fileSizeKey]).fileSize {
                        Text(ByteCountFormatter.string(fromByteCount: Int64(size), countStyle: .file))
                            .foregroundStyle(.secondary)
                    }
                    ShareLink(item: archive) {
                        Label("Teilen", systemImage: "square.and.arrow.up")
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.borderedProminent)
                } else if let errorMessage {
                    ContentUnavailableView("Packen nicht möglich", systemImage: "exclamationmark.triangle", description: Text(errorMessage))
                } else if packing {
                    ProgressView(value: fraction) {
                        Text("Datensatz wird gepackt …")
                    }
                } else {
                    Picker("Format", selection: $format) {
                        ForEach(Format.allCases) { Text($0.title).tag($0) }
                    }
                    .pickerStyle(.segmented)
                    Button { Task { await pack() } } label: {
                        Label("Packen", systemImage: "doc.zipper").frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.borderedProminent)
                }
                Text(format.explanation)
                    .font(.footnote)
                    .foregroundStyle(.secondary)
                    .multilineTextAlignment(.center)
                if showsPeople {
                    Label("Die Fotos bleiben unverändert: Ausgeblendete Personen sind darauf zu sehen.", systemImage: "person.fill.questionmark")
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                }
            }
            .padding(Theme.screenPadding)
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
            .navigationTitle("Datensatz teilen")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button("Schließen") { dismiss() } }
            }
        }
        .onAppear { showsPeople = (ScanDatasetReader.imagesWithPeople(root: scan.url) ?? 0) > 0 }
        .onDisappear {
            // The archive is a copy; the share sheet has finished with it.
            if let archive { try? FileManager.default.removeItem(at: archive) }
        }
    }

    private func pack() async {
        packing = true
        defer { packing = false }
        let folder = scan.url, format = format
        let name = folder.lastPathComponent + (format == .colmap ? "_colmap" : "")
        let destination = FileManager.default.temporaryDirectory.appendingPathComponent(name + ".zip")
        do {
            try? FileManager.default.removeItem(at: destination)
            let progress = ProgressRelay { value in fraction = value }
            _ = try await Task.detached(priority: .userInitiated) {
                switch format {
                case .nerfstudio: try ZipWriter.zip(folder: folder, to: destination, skip: ScanStorage.isPrivate, progress: { progress.send($0) })
                case .colmap: try ZipWriter.zip(ColmapDataset.entries(scan: folder, name: name), to: destination, progress: { progress.send($0) })
                }
            }.value
            archive = destination
        } catch {
            errorMessage = String(describing: error)
        }
    }
}

/// Hands progress from a background thread to the main actor.
final class ProgressRelay: @unchecked Sendable {
    private let update: @MainActor (Double) -> Void
    private let lock = NSLock()
    private var last = -1.0

    init(_ update: @escaping @MainActor (Double) -> Void) {
        self.update = update
    }

    func send(_ value: Double) {
        // At most about a hundred updates.
        let due = lock.withLock { () -> Bool in
            guard value - last >= 0.01 || value >= 1 else { return false }
            last = value
            return true
        }
        guard due else { return }
        Task { @MainActor in update(value) }
    }
}
