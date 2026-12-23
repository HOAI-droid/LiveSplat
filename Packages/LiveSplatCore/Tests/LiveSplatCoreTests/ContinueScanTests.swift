import Foundation
import Testing
@testable import LiveSplatCore

/// Continuing a finished scan (E84).
struct ContinueScanTests {
    private func frame(_ pose: Pose, as given: Pose? = nil) -> AlignmentFrame {
        let photo = TestRoom.photo(pose, width: PlaceFinder.width)
        return AlignmentFrame(luma: photo.luma, depth: TestRoom.depth(pose), confidence: nil,
                              intrinsics: TestRoom.full.scaled(toWidth: photo.width, height: photo.height), cameraToWorld: given ?? pose)
    }

    /// The second session starts elsewhere and looks another way.
    private var start: Pose {
        var p = Pose.exp(rotation: [0, 2.1, 0], translation: .zero)
        p.translation = [3, 0.7, -1]
        return p
    }

    private func off(_ a: Pose, _ b: Pose) -> Float {
        [SIMD3<Float>(0, 1, 0), [1.5, 0.5, 1], [-1.5, 2, -1]].map { length((a * b).transform($0) - $0) }.max()!
    }

    @Test func recognizesThePlaceFromAnyStart() throws {
        let room = TestRoom(count: 12)
        let finder = try PlaceFinder(count: 12) { self.frame(room.poses[$0]) }
        var vote = PlaceVote(), found: Pose?, tried = 0
        for (eye, target) in [([0.3, 1.5, 0.2], [2, 1, 0.4]), ([-0.2, 1.4, 0.1], [2, 0.8, 0]), ([0.1, 1.2, -0.3], [1.8, 1.2, 0.6])] as [(SIMD3<Float>, SIMD3<Float>)] {
            let pose = Pose.lookAt(eye: eye, target: target)
            #expect(found == nil, "one image is not enough")
            let e = try #require(finder.locate(frame(pose, as: start * pose)))
            #expect(off(e.pose, start) < 0.05)
            found = vote.add(e)
            tried += 1
        }
        #expect(tried == 3)
        #expect(off(try #require(found), start) < 0.03)
    }

    /// Floor and table spots have no vertical as an axis: they need the turn.
    @Test func recognizesTheFloor() throws {
        let eyes = [SIMD3<Float>(0, 1.6, 0), [0.4, 1.5, 0.2], [-0.4, 1.6, -0.2]]
        let down = eyes.map { Pose.lookAt(eye: $0, target: SIMD3($0.x + 0.1, 0, $0.z + 0.3)) }
        let finder = try PlaceFinder(count: 3) { self.frame(down[$0]) }
        let pose = Pose.lookAt(eye: [0.1, 1.4, 0.1], target: [0.1, 0, -0.3])
        let e = try #require(finder.locate(frame(pose, as: start * pose)))
        #expect(off(e.pose, start) < 0.05)
    }

    @Test func doesNotRecognizeOtherPlaces() throws {
        let room = TestRoom(count: 12)
        // Only the wall at +x was scanned; the new image shows the one at -x.
        let known = room.poses.filter { $0.rotate([0, 0, -1]).x > 0.75 }
        let finder = try PlaceFinder(count: known.count) { self.frame(known[$0]) }
        let other = Pose.lookAt(eye: [0, 1.3, 0], target: [-2, 1.3, 0])
        #expect(finder.locate(frame(other)) == nil)
    }

    /// Estimates that contradict each other never add up.
    @Test func votesOnlyOnAgreement() {
        var vote = PlaceVote()
        for i in 0..<10 {
            let e = PlaceFinder.Estimate(pose: Pose.exp(rotation: [0, Float(i), 0], translation: [Float(i), 0, 0]), inliers: 30, center: [1, 1, 1])
            #expect(vote.add(e) == nil)
        }
    }

    private func write(_ poses: [Pose], to writer: NerfstudioDatasetWriter) throws {
        for (i, p) in poses.enumerated() {
            try writer.add(KeyframeRecord(index: i, timestamp: Double(i), cameraToWorld: p, intrinsics: TestRoom.full, image: Data([UInt8(i)]), depth: TestRoom.depth(p, width: 32)))
        }
    }

    private func metadata(_ version: String) -> CaptureMetadata {
        CaptureMetadata(appVersion: version, device: "test", mode: .component, quality: .standard1440p, startedAt: Date(timeIntervalSince1970: 0), policy: KeyframePolicy())
    }

    @Test func newPhotosJoinTheOldOnes() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("continue-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: directory) }
        let room = TestRoom(count: 6), point = ColoredPoint(position: [1, 2, 3], color: [9, 8, 7])
        let first = try NerfstudioDatasetWriter(directory: directory, metadata: metadata("1"))
        try write(Array(room.poses[..<4]), to: first)
        try first.finish(startPoints: [point])
        try FileManager.default.createDirectory(at: directory.appendingPathComponent("masks"), withIntermediateDirectories: true)
        try ScanDatasetReader.writeMasks(root: directory, ["images/frame_00001.jpg": "masks/frame_00001.png"])
        let before = try Data(contentsOf: directory.appendingPathComponent("transforms.json"))

        // Stopped before the first new photo: nothing changes.
        let empty = try NerfstudioDatasetWriter(continuing: directory, metadata: metadata("2"))
        #expect(throws: NerfstudioDatasetWriter.WriterError.self) { try empty.finish(startPoints: []) }
        #expect(try Data(contentsOf: directory.appendingPathComponent("transforms.json")) == before)

        for (n, pose) in room.poses[4...].enumerated() {
            let more = try NerfstudioDatasetWriter(continuing: directory, metadata: metadata("2"))
            #expect(more.firstIndex == 4 + n && more.session == 1 + n)
            try write([pose], to: more)
            try more.finish(startPoints: [point])
        }
        let frames = try ScanDatasetReader.frames(root: directory)
        #expect(frames.map(\.session) == [0, 0, 0, 0, 1, 2])
        #expect(frames.map(\.imagePath).last == "images/frame_00005.jpg")
        #expect(zip(frames, room.poses).allSatisfy { $0.cameraToWorld.distance(to: $1) < 1e-4 })
        #expect(try Data(contentsOf: directory.appendingPathComponent("images/frame_00001.jpg")) == Data([1]), "old photos stay")
        #expect(frames[1].maskPath != nil && ScanDatasetReader.imagesWithPeople(root: directory) == nil, "people are looked for again")
        #expect(ScanDatasetReader.metadata(root: directory)?.appVersion == "1" && ScanDatasetReader.mode(root: directory) == .component)
        let points = try #require(PLYWriter.readPointCloud(Data(contentsOf: directory.appendingPathComponent(NerfstudioDatasetWriter.startPointsFile))))
        #expect(points.count == 3)
    }

    /// Two recordings, the second placed a few centimeters wrong: aligned
    /// together, and the first stays where it was.
    @Test func alignsBothRecordingsInTheOldWorld() throws {
        let room = TestRoom(count: 24)
        var written = room.drifted(centimeters: 3)
        let shift = Pose.exp(rotation: [0, 0.02, 0], translation: [0.06, 0, -0.05])
        for i in 14..<24 { written[i] = shift * written[i] }
        let (scan, loader) = try room.scan(poses: written)
        defer { try? FileManager.default.removeItem(at: scan) }
        let url = scan.appendingPathComponent("transforms.json")
        var json = try #require(JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any])
        var frames = try #require(json["frames"] as? [[String: Any]])
        // The first recording already has corrected poses.
        for i in 0..<14 {
            frames[i]["arkit_transform_matrix"] = frames[i]["transform_matrix"]
            frames[i]["transform_matrix"] = room.poses[i].rows.map { $0.map(Double.init) }
        }
        for i in 14..<24 { frames[i][NerfstudioDatasetWriter.sessionKey] = 1 }
        json["frames"] = frames
        try JSONSerialization.data(withJSONObject: json).write(to: url)

        let result = try #require(try ScanReconstructor(scan: scan, loadImage: loader).align())
        // No fit here: the poses must be right in the old world itself.
        let errors = zip(result.poses, room.poses).map { $0.distance(to: $1) }
        #expect(errors[..<14].max()! < 0.02 && errors[14...].max()! < 0.03, "\(errors)")
    }

    @Test func averagesTheCameraLuma() {
        let bytes: [UInt8] = [0, 255, 10, 10, 99, 255, 0, 10, 10, 99]
        let image = bytes.withUnsafeBufferPointer { GrayImage(luma: $0, width: 4, height: 2, bytesPerRow: 5, step: 2) }
        #expect(image.width == 2 && image.height == 1 && abs(image.values[0] - 0.5) < 1e-6 && abs(image.values[1] - 10 / 255) < 1e-6)
    }
}
