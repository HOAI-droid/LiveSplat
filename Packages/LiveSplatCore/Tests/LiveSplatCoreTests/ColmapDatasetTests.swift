import Foundation
import Testing
@testable import LiveSplatCore

@Suite struct ColmapDatasetTests {
    struct Reader {
        var bytes: [UInt8], at = 0
        init(_ data: Data) { bytes = [UInt8](data) }
        mutating func u64() -> UInt64 { defer { at += 8 }; return (0..<8).reduce(0) { $0 | UInt64(bytes[at + $1]) << (8 * UInt64($1)) } }
        mutating func u32() -> UInt32 { defer { at += 4 }; return (0..<4).reduce(0) { $0 | UInt32(bytes[at + $1]) << (8 * UInt32($1)) } }
        mutating func f64() -> Double { Double(bitPattern: u64()) }
        mutating func string() -> String {
            let end = bytes[at...].firstIndex(of: 0)!
            defer { at = end + 1 }
            return String(decoding: bytes[at..<end], as: UTF8.self)
        }
    }

    /// A world point lands on the same pixel in both conventions, for
    /// cameras turned every way (all branches of the quaternion).
    @Test func projectionsAgree() throws {
        var rng = SplitMix(seed: 9)
        let k = CameraIntrinsics(fx: 1400, fy: 1410, cx: 955, cy: 722, width: 1920, height: 1440)
        var frames: [ScanFrameInfo] = [], points: [ColoredPoint] = []
        for i in 0..<40 {
            var pose = Pose.exp(rotation: SIMD3(rng.uniform(-3, 3), rng.uniform(-3, 3), rng.uniform(-3, 3)), translation: .zero)
            pose.translation = SIMD3(rng.uniform(-2, 2), rng.uniform(0, 2), rng.uniform(-2, 2))
            var own = k
            if i % 2 == 1 { own.fx = 1402 }
            frames.append(ScanFrameInfo(imagePath: "images/frame_\(i).jpg", cameraToWorld: pose, intrinsics: own))
            points.append(ColoredPoint(position: pose.transform(SIMD3(0.3, -0.2, -2)), color: [1, 2, 3]))
        }
        let model = ColmapDataset.model(frames, points: points)
        var c = Reader(model.cameras), im = Reader(model.images), p = Reader(model.points)
        #expect(c.u64() == 2)
        var cameras: [UInt32: [Double]] = [:]
        for _ in 0..<2 {
            let id = c.u32()
            #expect(c.u32() == 1 && c.u64() == 1920 && c.u64() == 1440)
            cameras[id] = (0..<4).map { _ in c.f64() }
        }
        #expect(c.at == model.cameras.count)
        #expect(im.u64() == 40 && p.u64() == 40)
        for i in 0..<40 {
            #expect(im.u32() == UInt32(i + 1))
            let q = (0..<4).map { _ in im.f64() }, t = (0..<3).map { _ in im.f64() }, camera = try #require(cameras[im.u32()])
            #expect(im.string() == "frame_\(i).jpg" && im.u64() == 0)
            #expect(p.u64() == UInt64(i + 1))
            let x = (0..<3).map { _ in p.f64() }
            #expect(Array(p.bytes[p.at..<(p.at + 3)]) == [1, 2, 3])
            p.at += 3
            #expect(p.f64() == 0 && p.u64() == 0)
            // Rotate by the quaternion (w, x, y, z), as COLMAP does.
            let v = SIMD3(q[1], q[2], q[3]), X = SIMD3(x[0], x[1], x[2])
            func cross(_ a: SIMD3<Double>, _ b: SIMD3<Double>) -> SIMD3<Double> { SIMD3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x) }
            let u = cross(v, X) * 2, r = X + u * q[0] + cross(v, u), s = r + SIMD3(t[0], t[1], t[2])
            #expect(abs(s.z - 2) < 1e-4)
            // Right of and below the center: x = 0.3, y = -0.2 in camera axes with y up.
            #expect(abs(camera[0] * s.x / s.z + camera[2] - (Double(frames[i].intrinsics.fx) * 0.15 + 955)) < 0.05)
            #expect(abs(camera[1] * s.y / s.z + camera[3] - (1410 * 0.1 + 722)) < 0.05)
        }
        #expect(im.at == model.images.count && p.at == model.points.count)
    }

    @Test func datasetHoldsPhotosMasksAndModel() throws {
        let room = TestRoom(count: 3), (scan, _) = try room.scan(poses: room.poses)
        defer { try? FileManager.default.removeItem(at: scan) }
        for d in ["images", "masks"] { try FileManager.default.createDirectory(at: scan.appendingPathComponent(d), withIntermediateDirectories: true) }
        for i in 0..<3 { try Data([UInt8(i)]).write(to: scan.appendingPathComponent("images/frame_00\(i).jpg")) }
        try PersonMask(width: 4, height: 4, hidden: .init(repeating: true, count: 16)).png.write(to: scan.appendingPathComponent("masks/frame_001.png"))
        try ScanDatasetReader.writeMasks(root: scan, ["images/frame_001.jpg": "masks/frame_001.png"])
        let points = [ColoredPoint(position: [1, 2, 3], color: [4, 5, 6]), ColoredPoint(position: [-1, 0.5, 9], color: [0, 255, 7])]
        let ply = PLYWriter.pointCloud(points)
        #expect(PLYWriter.readPointCloud(ply) == points && PLYWriter.readPointCloud(ply.dropLast(1)) == nil)
        try ply.write(to: scan.appendingPathComponent("sparse_pc.ply"))
        let zip = scan.appendingPathComponent("out.zip")
        try ZipWriter.zip(ColmapDataset.entries(scan: scan, name: "raum"), to: zip)
        let entries = try ZipWriterTests.entries([UInt8](Data(contentsOf: zip)))
        #expect(Set(entries.keys) == ["raum/images/frame_000.jpg", "raum/images/frame_001.jpg", "raum/images/frame_002.jpg",
                                      "raum/masks/frame_001.jpg.png", "raum/sparse/0/cameras.bin", "raum/sparse/0/images.bin", "raum/sparse/0/points3D.bin"])
        #expect(entries["raum/images/frame_002.jpg"] == [2])
        #expect(entries["raum/sparse/0/points3D.bin"]?.count == 8 + 2 * 51)
    }
}
