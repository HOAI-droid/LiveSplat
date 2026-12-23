// Keeps earlier models of a scan (E79). Computing again or sharpening moves
// the old model into versions/<number>/ instead of overwriting it; the current
// one stays where every other part of the app looks for it. All versions share
// the scan's coordinates, so they can be compared from the same camera.

import Foundation

public struct ModelVersion: Identifiable, Hashable, Sendable {
    public var number: Int
    public var isCurrent: Bool
    /// The splats.
    public var file: URL
    public var date: Date?
    /// Everything stored for this version.
    public var bytes: Int64
    /// How it was computed; nil for files without a readable summary.
    public var summary: ScanReconstructor.Summary?

    public var id: Int { number }
}

public enum ModelVersions {
    public static let folder = "versions"
    /// What belongs to a model. The splats come last: a folder with them is complete.
    static let files = [ScanSummary.previewFile, ScanReconstructor.summaryFile, TrainingState.file, ScanReconstructor.resultFile]

    /// All versions, newest number first.
    public static func list(_ scan: URL) -> [ModelVersion] {
        let fm = FileManager.default, base = scan.appendingPathComponent(folder, isDirectory: true)
        var out: [ModelVersion] = []
        for name in (try? fm.contentsOfDirectory(atPath: base.path)) ?? [] {
            guard let n = Int(name), let v = version(in: base.appendingPathComponent(name, isDirectory: true), number: n) else { continue }
            out.append(v)
        }
        if var current = version(in: scan, number: 0) {
            current.number = current.summary?.version ?? (out.map(\.number).max() ?? 0) + 1
            current.isCurrent = true
            out.append(current)
        }
        return out.sorted { $0.number > $1.number }
    }

    /// Number the next model gets.
    static func next(_ scan: URL) -> Int { (list(scan).map(\.number).max() ?? 0) + 1 }

    /// Moves the current model into the archive, so that another one can take
    /// its place. Without a model nothing happens.
    static func archiveCurrent(_ scan: URL) throws {
        guard let current = list(scan).first(where: \.isCurrent) else { return }
        let base = scan.appendingPathComponent(folder, isDirectory: true)
        func target(_ n: Int) -> URL { base.appendingPathComponent(String(n), isDirectory: true) }
        // Never over another complete version, e.g. in a scan copied back by hand.
        var number = current.number
        while version(in: target(number), number: number) != nil { number += 1 }
        try move(from: scan, to: target(number))
        // The number moves along, so the model keeps it when it comes back.
        if var summary = current.summary, summary.version != number {
            summary.version = number
            try? JSONEncoder().encode(summary).write(to: target(number).appendingPathComponent(ScanReconstructor.summaryFile), options: .atomic)
        }
    }

    /// Makes an archived version the current one; the current one goes into the archive.
    public static func activate(_ number: Int, scan: URL) throws {
        let source = scan.appendingPathComponent(folder, isDirectory: true).appendingPathComponent(String(number), isDirectory: true)
        guard version(in: source, number: number) != nil else { throw CocoaError(.fileNoSuchFile) }
        try archiveCurrent(scan)
        try move(from: source, to: scan)
        try? FileManager.default.removeItem(at: source)
    }

    /// Deletes an archived version for good. The current one cannot be deleted here.
    public static func delete(_ number: Int, scan: URL) throws {
        try FileManager.default.removeItem(at: scan.appendingPathComponent(folder, isDirectory: true).appendingPathComponent(String(number), isDirectory: true))
    }

    private static func version(in directory: URL, number: Int) -> ModelVersion? {
        let fm = FileManager.default, file = directory.appendingPathComponent(ScanReconstructor.resultFile)
        guard let attributes = try? fm.attributesOfItem(atPath: file.path) else { return nil }
        var bytes: Int64 = 0
        for name in files {
            bytes += ((try? fm.attributesOfItem(atPath: directory.appendingPathComponent(name).path))?[.size] as? NSNumber)?.int64Value ?? 0
        }
        let data = try? Data(contentsOf: directory.appendingPathComponent(ScanReconstructor.summaryFile))
        return ModelVersion(number: number, isCurrent: false, file: file, date: attributes[.modificationDate] as? Date, bytes: bytes,
                            summary: data.flatMap { try? JSONDecoder().decode(ScanReconstructor.Summary.self, from: $0) })
    }

    private static func move(from source: URL, to target: URL) throws {
        let fm = FileManager.default
        try fm.createDirectory(at: target, withIntermediateDirectories: true)
        for name in files {
            let from = source.appendingPathComponent(name), to = target.appendingPathComponent(name)
            guard fm.fileExists(atPath: from.path) else { continue }
            if fm.fileExists(atPath: to.path) { try fm.removeItem(at: to) }
            try fm.moveItem(at: from, to: to)
        }
    }
}
