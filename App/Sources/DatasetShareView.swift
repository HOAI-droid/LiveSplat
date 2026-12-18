import LiveSplatCore
import SwiftUI

/// Packs a scan folder (Nerfstudio dataset with images, depth, poses and
/// splats) into one .zip for training on a PC, then offers the share sheet.
struct DatasetShareView: View {
    let scan: ScanSummary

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
                } else {
                    ProgressView(value: fraction) {
                        Text("Datensatz wird gepackt …")
                    }
                }
                Text("Nerfstudio-Format mit Bildern, Tiefe, Konfidenz, Posen und Splats, metrisch. Am PC z. B. mit gsplat oder Brush weitertrainieren.")
                    .font(.footnote)
                    .foregroundStyle(.secondary)
                    .multilineTextAlignment(.center)
            }
            .padding(Theme.screenPadding)
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
            .navigationTitle("Datensatz teilen")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button("Schließen") { dismiss() } }
            }
        }
        .task { await pack() }
        .onDisappear {
            // The archive is a copy; the share sheet has finished with it.
            if let archive { try? FileManager.default.removeItem(at: archive) }
        }
    }

    private func pack() async {
        let folder = scan.url
        let destination = FileManager.default.temporaryDirectory.appendingPathComponent(folder.lastPathComponent + ".zip")
        do {
            try? FileManager.default.removeItem(at: destination)
            let progress = ProgressRelay { value in fraction = value }
            try await Task.detached(priority: .userInitiated) {
                try ZipWriter.zip(folder: folder, to: destination) { progress.send($0) }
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
