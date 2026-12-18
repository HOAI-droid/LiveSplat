import Foundation
import Testing
@testable import LiveSplatCore

@Suite struct ZipWriterTests {
    /// Minimal reader: central directory, then each local entry.
    static func entries(_ zip: [UInt8]) throws -> [String: [UInt8]] {
        func u16(_ o: Int) -> Int { Int(zip[o]) | Int(zip[o + 1]) << 8 }
        func u32(_ o: Int) -> Int { u16(o) | u16(o + 2) << 16 }
        let end = zip.count - 22
        #expect(u32(end) == 0x0605_4B50)
        let count = u16(end + 10)
        var at = u32(end + 16)
        var out: [String: [UInt8]] = [:]
        for _ in 0..<count {
            #expect(u32(at) == 0x0201_4B50)
            let method = u16(at + 10), crc = u32(at + 16), size = u32(at + 20), raw = u32(at + 24)
            let nameLength = u16(at + 28), extra = u16(at + 30), comment = u16(at + 32)
            let local = u32(at + 42)
            let name = String(decoding: zip[(at + 46)..<(at + 46 + nameLength)], as: UTF8.self)
            #expect(u32(local) == 0x0403_4B50)
            let dataAt = local + 30 + u16(local + 26) + u16(local + 28)
            var data: [UInt8] = []
            if method == 8 {
                _ = try Inflate.inflate(Array(zip[dataAt..<(dataAt + size)]), from: 0, into: &data)
            } else {
                data = Array(zip[dataAt..<(dataAt + size)])
            }
            #expect(data.count == raw)
            #expect(Int(CRC32.checksum(data)) == crc)
            out[name] = data
            at += 46 + nameLength + extra + comment
        }
        return out
    }

    @Test func zipsAFolderAndReadsBack() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("zip-\(UUID().uuidString)")
        let scan = root.appendingPathComponent("2026-12-18_room")
        try FileManager.default.createDirectory(at: scan.appendingPathComponent("images"), withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        var rng = SplitMix(seed: 1)
        let jpeg = (0..<20_000).map { _ in UInt8(truncatingIfNeeded: rng.next()) }
        let json = Array(String(repeating: "{\"frame\": 1, \"transform_matrix\": [1, 0, 0]}\n", count: 300).utf8)
        try Data(jpeg).write(to: scan.appendingPathComponent("images/frame_00001.jpg"))
        try Data(json).write(to: scan.appendingPathComponent("transforms.json"))
        try Data().write(to: scan.appendingPathComponent("empty.txt"))
        try Data([1, 2, 3]).write(to: scan.appendingPathComponent(".DS_Store"))
        try Data([9]).write(to: scan.appendingPathComponent("trained_splats.ply"))

        let destination = root.appendingPathComponent("scan.zip")
        var fractions: [Double] = []
        let count = try ZipWriter.zip(folder: scan, to: destination, skip: { $0 == "trained_splats.ply" }) { fractions.append($0) }
        #expect(count == 3)
        #expect(fractions.last == 1)
        let zip = try [UInt8](Data(contentsOf: destination))
        let entries = try Self.entries(zip)
        #expect(Set(entries.keys) == ["2026-12-18_room/images/frame_00001.jpg", "2026-12-18_room/transforms.json", "2026-12-18_room/empty.txt"])
        #expect(entries["2026-12-18_room/images/frame_00001.jpg"] == jpeg)
        #expect(entries["2026-12-18_room/transforms.json"] == json)
        // JSON is deflated, the JPEG stored.
        #expect(zip.count < jpeg.count + json.count / 5 + 500)
    }
}
