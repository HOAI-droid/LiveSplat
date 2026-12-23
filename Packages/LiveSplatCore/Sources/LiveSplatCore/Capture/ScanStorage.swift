// Where scans live: Documents/Scans/<date>_<mode>/, visible in the Files app
// (UIFileSharingEnabled), so datasets can be copied to the Mac or PC.

import Foundation

public struct ScanSummary: Hashable, Identifiable, Sendable {
    public var id: URL { url }
    public var url: URL
    public var name: String
    public var createdAt: Date?
    /// Keyframes in transforms.json; nil while the scan is incomplete.
    public var keyframes: Int?

    /// Mode taken from the directory name ("…_room", "…_room_2").
    public var mode: ScanMode? {
        let parts = name.split(separator: "_")
        return parts.reversed().prefix(2).lazy.compactMap { ScanMode(rawValue: String($0)) }.first
    }

    /// Picture of the finished splats, written by the app after computing.
    public static let previewFile = "preview.jpg"

    /// Picture of the result, else the middle keyframe; nil without images.
    public var previewImage: URL? {
        let result = url.appendingPathComponent(Self.previewFile)
        if FileManager.default.fileExists(atPath: result.path) { return result }
        let images = url.appendingPathComponent("images", isDirectory: true)
        let files = ((try? FileManager.default.contentsOfDirectory(atPath: images.path)) ?? [])
            .filter { !$0.hasPrefix(".") }
            .sorted()
        guard !files.isEmpty else { return nil }
        return images.appendingPathComponent(files[files.count / 2])
    }
}

public struct ScanStorage: Sendable {
    /// Below this much free space no scan is started (keyframes, depth, points).
    public static let minimumFreeBytes: Int64 = 1_000_000_000

    public var root: URL

    public init(root: URL) {
        self.root = root
    }

    /// Files of a scan folder that do not belong into a shared dataset:
    /// earlier models and the reports of the computations.
    public static func isPrivate(_ path: String) -> Bool {
        [ModelVersions.folder, RunReport.folder].contains { path.hasPrefix($0 + "/") }
    }

    /// Documents/Scans of the app.
    public static func `default`() throws -> ScanStorage {
        let documents = try FileManager.default.url(for: .documentDirectory, in: .userDomainMask, appropriateFor: nil, create: true)
        return ScanStorage(root: documents.appendingPathComponent("Scans", isDirectory: true))
    }

    public func newScanDirectory(mode: ScanMode, date: Date = Date()) throws -> URL {
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.dateFormat = "yyyy-MM-dd_HH-mm-ss"
        var url = root.appendingPathComponent("\(formatter.string(from: date))_\(mode.rawValue)", isDirectory: true)
        var suffix = 2
        while FileManager.default.fileExists(atPath: url.path) {
            url = root.appendingPathComponent("\(formatter.string(from: date))_\(mode.rawValue)_\(suffix)", isDirectory: true)
            suffix += 1
        }
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    public func list() -> [ScanSummary] {
        let fm = FileManager.default
        let entries = (try? fm.contentsOfDirectory(at: root, includingPropertiesForKeys: [.isDirectoryKey, .creationDateKey])) ?? []
        return entries.compactMap { url -> ScanSummary? in
            let values = try? url.resourceValues(forKeys: [.isDirectoryKey, .creationDateKey])
            guard values?.isDirectory == true else { return nil }
            return ScanSummary(url: url, name: url.lastPathComponent, createdAt: values?.creationDate, keyframes: Self.keyframeCount(in: url))
        }
        .sorted { $0.name > $1.name }
    }

    public func delete(_ scan: ScanSummary) throws {
        try FileManager.default.removeItem(at: scan.url)
    }

    static func keyframeCount(in scan: URL) -> Int? {
        guard let data = try? Data(contentsOf: scan.appendingPathComponent("transforms.json")),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let frames = json["frames"] as? [Any] else { return nil }
        return frames.count
    }

    /// Free space for important data, nil where the platform cannot tell.
    public func availableBytes() -> Int64? {
        #if canImport(Darwin)
        try? FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let values = try? root.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey])
        return values?.volumeAvailableCapacityForImportantUsage
        #else
        return nil
        #endif
    }

    public var hasEnoughSpace: Bool {
        guard let free = availableBytes() else { return true }
        return free >= Self.minimumFreeBytes
    }
}

public enum DeviceInfo {
    /// Hardware identifier such as "iPhone17,1" (Apple) or the machine type.
    public static var modelIdentifier: String {
        var info = utsname()
        uname(&info)
        return withUnsafeBytes(of: &info.machine) { buffer in
            String(decoding: buffer.prefix { $0 != 0 }, as: UTF8.self)
        }
    }
}
