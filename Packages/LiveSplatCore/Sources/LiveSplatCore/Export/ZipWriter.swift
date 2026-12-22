// Writes a folder as a .zip file (PKWARE APPNOTE 6.3, no ZIP64), used to
// share a scan's Nerfstudio dataset in one file. Images that are already
// compressed (JPEG, PNG) are stored, everything else is deflated when that
// makes it smaller. Files are streamed one at a time to keep memory low.

import Foundation

public enum ZipWriter {
    public enum ZipError: Error, CustomStringConvertible {
        case tooLarge(String)
        case cannotWrite(URL)
        public var description: String {
            switch self {
            case .tooLarge(let what): return "zip without ZIP64 cannot hold \(what)"
            case .cannotWrite(let url): return "cannot write \(url.lastPathComponent)"
            }
        }
    }

    static let storedExtensions: Set<String> = ["jpg", "jpeg", "png", "heic", "zip", "spz", "gz"]

    /// Zips every regular file below `folder` (hidden files skipped) into
    /// `destination`, with paths relative to the folder's parent so the
    /// archive unpacks into one folder. `progress` gets fractions 0...1.
    @discardableResult
    public static func zip(folder: URL, to destination: URL, skip: (String) -> Bool = { _ in false },
                           progress: (Double) -> Void = { _ in }) throws -> Int {
        let fm = FileManager.default
        let base = folder.standardizedFileURL
        let prefix = base.lastPathComponent
        var files: [(url: URL, path: String)] = []
        if let walker = fm.enumerator(at: base, includingPropertiesForKeys: [.isRegularFileKey], options: [.skipsHiddenFiles]) {
            for case let url as URL in walker {
                guard (try? url.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true else { continue }
                let relative = String(url.standardizedFileURL.path.dropFirst(base.path.count + 1))
                if skip(relative) { continue }
                files.append((url, prefix + "/" + relative))
            }
        }
        return try zip(files.sorted { $0.path < $1.path }.map { Entry(path: $0.path, source: .file($0.url)) }, to: destination, progress: progress)
    }

    /// A file of the archive under its path there.
    public struct Entry: Sendable {
        public enum Source: Sendable { case file(URL), data(Data) }
        public var path: String
        public var source: Source
        public init(path: String, source: Source) {
            self.path = path
            self.source = source
        }
    }

    /// Zips the given files in their order. `usdz`: nothing compressed and every
    /// file's data on a multiple of 64 bytes, as the USDZ specification asks.
    @discardableResult
    public static func zip(_ files: [Entry], to destination: URL, usdz: Bool = false, progress: (Double) -> Void = { _ in }) throws -> Int {
        let fm = FileManager.default
        guard files.count < 0xFFFF else { throw ZipError.tooLarge("\(files.count) files") }

        _ = fm.createFile(atPath: destination.path, contents: nil)
        guard let handle = try? FileHandle(forWritingTo: destination) else { throw ZipError.cannotWrite(destination) }
        defer { try? handle.close() }
        var central = Data()
        var offset = 0
        let total = max(1, files.count)
        for (n, file) in files.enumerated() {
            let raw: [UInt8], modified: Date?
            switch file.source {
            case .file(let url):
                raw = try [UInt8](Data(contentsOf: url))
                modified = try? url.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate
            case .data(let data):
                raw = [UInt8](data)
                modified = nil
            }
            let crc = CRC32.checksum(raw)
            var method: UInt16 = 0
            var body = raw
            if !usdz && !storedExtensions.contains((file.path as NSString).pathExtension.lowercased()) && !raw.isEmpty {
                var packed: [UInt8] = []
                Deflate.compress(raw, into: &packed)
                if packed.count < raw.count {
                    method = 8
                    body = packed
                }
            }
            guard raw.count < 0xFFFF_FFFF, offset + body.count + 30 + file.path.utf8.count < 0xFFFF_FFFF else {
                throw ZipError.tooLarge("more than 4 GB")
            }
            let (time, date) = dosTime(modified ?? Date())
            let name = Array(file.path.utf8)
            var padding = Data() // extra field that moves the data to its place
            if usdz {
                let fill = (64 - (offset + 30 + name.count + 4) % 64) % 64
                padding.u16(0x1986)
                padding.u16(UInt16(fill))
                padding.append(contentsOf: [UInt8](repeating: 0, count: fill))
            }
            var local = Data()
            local.u32(0x0403_4B50)
            local.u16(20) // version needed
            local.u16(0x0800) // UTF-8 names
            local.u16(method)
            local.u16(time)
            local.u16(date)
            local.u32(crc)
            local.u32(UInt32(body.count))
            local.u32(UInt32(raw.count))
            local.u16(UInt16(name.count))
            local.u16(UInt16(padding.count))
            local.append(contentsOf: name)
            local.append(padding)
            try handle.write(contentsOf: local)
            try handle.write(contentsOf: Data(body))

            central.u32(0x0201_4B50)
            central.u16(0x031E) // made by: Unix, 3.0
            central.u16(20)
            central.u16(0x0800)
            central.u16(method)
            central.u16(time)
            central.u16(date)
            central.u32(crc)
            central.u32(UInt32(body.count))
            central.u32(UInt32(raw.count))
            central.u16(UInt16(name.count))
            central.u16(0) // extra: only needed in front of the data
            central.u16(0) // comment
            central.u16(0) // disk
            central.u16(0) // internal attributes
            central.u32(0o100644 << 16) // regular file, rw-r--r--
            central.u32(UInt32(offset))
            central.append(contentsOf: name)
            offset += local.count + body.count
            progress(Double(n + 1) / Double(total))
        }
        guard offset < 0xFFFF_FFFF else { throw ZipError.tooLarge("more than 4 GB") }
        var end = Data()
        end.u32(0x0605_4B50)
        end.u16(0)
        end.u16(0)
        end.u16(UInt16(files.count))
        end.u16(UInt16(files.count))
        end.u32(UInt32(central.count))
        end.u32(UInt32(offset))
        end.u16(0)
        try handle.write(contentsOf: central)
        try handle.write(contentsOf: end)
        return files.count
    }

    /// MS-DOS time and date (local time, 2-second resolution).
    static func dosTime(_ date: Date) -> (UInt16, UInt16) {
        let c = Calendar.current.dateComponents([.year, .month, .day, .hour, .minute, .second], from: date)
        let year: Int = max(1980, min(2107, c.year ?? 1980))
        let hour: Int = c.hour ?? 0, minute: Int = c.minute ?? 0, second: Int = c.second ?? 0
        let month: Int = c.month ?? 1, day: Int = c.day ?? 1
        let time: Int = (hour << 11) | (minute << 5) | (second / 2)
        let date: Int = ((year - 1980) << 9) | (month << 5) | day
        return (UInt16(time), UInt16(date))
    }
}

extension Data {
    mutating func u16(_ v: UInt16) { append(UInt8(v & 0xFF)); append(UInt8(v >> 8)) }
    mutating func u32(_ v: UInt32) { for k in 0..<4 { append(UInt8(truncatingIfNeeded: v >> (8 * UInt32(k)))) } }
}
