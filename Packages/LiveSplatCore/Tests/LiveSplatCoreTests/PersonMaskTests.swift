import Foundation
import Testing
@testable import LiveSplatCore

@Suite struct PersonMaskTests {
    static let w = 192, h = 144

    /// Detector output: certain inside the rectangle.
    static func confidence(_ x: Range<Int>, _ y: Range<Int>) -> [UInt8] {
        (0..<(w * h)).map { x.contains($0 % w) && y.contains($0 / w) ? 255 : 0 }
    }

    /// A slanted wall about 3 m away; `body` changes the depth inside the rectangle.
    static func wall(_ x: Range<Int>, _ y: Range<Int>, body: (Int, Int, Float) -> Float = { _, _, z in z }) -> DepthMap {
        DepthMap(width: w, height: h, meters: (0..<(w * h)).map { i in
            let u = i % w, v = i / w, z = 1 / (0.33 + 0.0004 * Float(u) + 0.0002 * Float(v)) + 0.004 * Float((i * 7) % 5 - 2)
            return x.contains(u) && y.contains(v) ? body(u, v, z) : z
        })
    }

    @Test func peopleAreHiddenPicturesAreNot() {
        let x = 60..<100, y = 40..<130, c = Self.confidence(x, y)
        // A rounded body half a meter in front of the wall.
        let person = Self.wall(x, y) { u, _, z in z - 0.5 - 0.12 * (1 - pow(Float(u - 80) / 20, 2)) }
        let mask = PersonMask(confidence: c, width: Self.w, height: Self.h, depth: person)
        #expect(mask.hidden[80 * Self.w + 80])
        // The margin covers the soft edge, not more.
        #expect(mask.hidden[80 * Self.w + 58] && !mask.hidden[80 * Self.w + 50])
        // The same outline on the wall is a poster, also 3 cm in front of it.
        #expect(PersonMask(confidence: c, width: Self.w, height: Self.h, depth: Self.wall(x, y)).isEmpty)
        #expect(PersonMask(confidence: c, width: Self.w, height: Self.h, depth: Self.wall(x, y) { _, _, z in z - 0.03 }).isEmpty)
        // Flat but far in front of everything (an arm close to the camera) stays hidden.
        #expect(!PersonMask(confidence: c, width: Self.w, height: Self.h, depth: Self.wall(x, y) { _, _, _ in 0.6 }).isEmpty)
        // No LiDAR: trust the detector.
        #expect(!PersonMask(confidence: c, width: Self.w, height: Self.h, depth: nil).isEmpty)
        // Specks and weak hints are nothing.
        #expect(PersonMask(confidence: Self.confidence(10..<12, 10..<13), width: Self.w, height: Self.h, depth: nil).isEmpty)
        #expect(PersonMask(confidence: c.map { $0 / 4 }, width: Self.w, height: Self.h, depth: nil).isEmpty)
    }

    @Test func growingMatchesTheDefinition() {
        var rng = SplitMix(seed: 4)
        let mask = PersonMask(width: 40, height: 30, hidden: (0..<1200).map { _ in rng.uniform(0, 1) < 0.01 })
        let grown = mask.grown(by: 3)
        for y in 0..<30 {
            for x in 0..<40 {
                var near = false
                for v in max(0, y - 3)...min(29, y + 3) { for u in max(0, x - 3)...min(39, x + 3) where mask.hidden[v * 40 + u] { near = true } }
                #expect(grown.hidden[y * 40 + x] == near)
            }
        }
    }

    /// The detector sees the photo upright, the mask comes back in sensor orientation.
    @Test func detectionSurvivesTheTurn() throws {
        for turns in 0..<4 {
            var image = ColorImage(width: 64, height: 48)
            for y in 8..<24 { for x in 10..<20 { image[x, y] = [1, 0, 0] } }
            let detector = PersonDetector { upright in
                #expect(upright.width == (turns % 2 == 0 ? 64 : 48))
                // Half the size, as Vision may do.
                let w = upright.width / 2, h = upright.height / 2
                return .init(width: w, height: h, values: (0..<(w * h)).map { upright[$0 % w * 2, $0 / w * 2].x > 0.5 ? 255 : 0 })
            }
            var c = PersonMask.Cleaning()
            c.margin = 0
            let mask = try detector.mask(image, turns: turns, depth: nil, cleaning: c)
            let expected = (0..<(64 * 48)).map { (10..<20).contains($0 % 64) && (8..<24).contains($0 / 64) }
            #expect(mask.hidden == expected, "\(turns)")
        }
    }

    @Test func filesAreSmallAndExact() throws {
        let hidden = (0..<(1920 * 1440)).map { (300..<700).contains($0 % 1920) && $0 / 1920 > 500 }
        let mask = PersonMask(width: 1920, height: 1440, hidden: hidden), png = mask.png
        #expect(png.count < 60_000, "\(png.count)")
        #expect(try PersonMask(png: png) == mask)
        // Old depth files with stored blocks are still read.
        let depth = (0..<600).map { UInt16($0 * 91) }
        #expect(try StoredPNGReader.gray16(PNGEncoder.gray16(width: 30, height: 20, pixels: depth)).values == depth)
    }

    @Test func depthOnPeopleIsDropped() {
        let mask = PersonMask(width: 8, height: 8, hidden: (0..<64).map { $0 == 27 }) // (3, 3)
        let depth = mask.removed(from: DepthMap(width: 4, height: 4, meters: .init(repeating: 2, count: 16)))
        #expect(depth.meters.enumerated().allSatisfy { $0.element == ($0.offset == 5 ? 0 : 2) })
    }

    @Test func masksAreListedAndRemoved() throws {
        let room = TestRoom(count: 3), (scan, _) = try room.scan(poses: room.poses)
        defer { try? FileManager.default.removeItem(at: scan) }
        try FileManager.default.createDirectory(at: scan.appendingPathComponent("masks"), withIntermediateDirectories: true)
        #expect(ScanDatasetReader.imagesWithPeople(root: scan) == nil)
        try ScanDatasetReader.writeMasks(root: scan, ["images/frame_001.jpg": "masks/frame_001.png"])
        #expect(ScanDatasetReader.imagesWithPeople(root: scan) == 1)
        #expect(try ScanDatasetReader.frames(root: scan).map(\.maskPath) == [nil, "masks/frame_001.png", nil])
        // Nerfstudio: a mask for every image, in the size of the photo.
        let json = try #require(JSONSerialization.jsonObject(with: Data(contentsOf: scan.appendingPathComponent("transforms.json"))) as? [String: Any])
        #expect((json["frames"] as? [[String: Any]])?.compactMap { $0["mask_path"] as? String }.count == 3)
        let blank = try PersonMask(png: Data(contentsOf: scan.appendingPathComponent("masks/none.png")))
        #expect(blank.isEmpty && blank.width == 1920 && blank.height == 1440)
        try ScanDatasetReader.writeMasks(root: scan, nil)
        #expect(ScanDatasetReader.imagesWithPeople(root: scan) == nil)
        #expect(!FileManager.default.fileExists(atPath: scan.appendingPathComponent("masks").path))
    }
}
