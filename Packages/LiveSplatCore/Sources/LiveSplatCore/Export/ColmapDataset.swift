// A scan as a COLMAP dataset, the input of the original 3DGS code and most
// desktop trainers:
//
//   images/frame_00000.jpg            the photos, unchanged
//   sparse/0/cameras.bin, images.bin, points3D.bin
//   masks/frame_00000.jpg.png         people to leave out (0), only where there are any
//
// Conventions: images.bin holds world-to-camera with x right, y down, z
// forward. The world is turned the same way (x, -y, -z), like the .ply files
// with COLMAP axes, so a splat file from the app lies on this dataset. Meters.
//
// The points come from LiDAR, not from matched features, so they have no
// tracks: fine for training, not enough for COLMAP's own bundle adjustment.

import Foundation

public enum ColmapDataset {
    public enum ExportError: Error, CustomStringConvertible {
        case noFrames
        public var description: String { "Der Scan hat keine Bilder." }
    }

    /// Everything of the dataset below the folder `name`.
    public static func entries(scan: URL, name: String) throws -> [ZipWriter.Entry] {
        let frames = try ScanDatasetReader.frames(root: scan)
        guard !frames.isEmpty else { throw ExportError.noFrames }
        let points = (try? Data(contentsOf: scan.appendingPathComponent(NerfstudioDatasetWriter.startPointsFile))).flatMap(PLYWriter.readPointCloud) ?? []
        let model = model(frames, points: points)
        var out: [ZipWriter.Entry] = []
        for f in frames {
            out.append(.init(path: "\(name)/images/\(imageName(f))", source: .file(scan.appendingPathComponent(f.imagePath))))
            if let mask = f.maskPath {
                out.append(.init(path: "\(name)/masks/\(imageName(f)).png", source: .file(scan.appendingPathComponent(mask))))
            }
        }
        out.append(.init(path: "\(name)/sparse/0/cameras.bin", source: .data(model.cameras)))
        out.append(.init(path: "\(name)/sparse/0/images.bin", source: .data(model.images)))
        out.append(.init(path: "\(name)/sparse/0/points3D.bin", source: .data(model.points)))
        return out
    }

    static func imageName(_ f: ScanFrameInfo) -> String { (f.imagePath as NSString).lastPathComponent }

    /// The three files of a sparse model (COLMAP's binary format).
    static func model(_ frames: [ScanFrameInfo], points: [ColoredPoint]) -> (cameras: Data, images: Data, points: Data) {
        // Autofocus moves the intrinsics a little: one camera per distinct set.
        var ids: [CameraIntrinsics: UInt32] = [:], order: [CameraIntrinsics] = []
        for f in frames where ids[f.intrinsics] == nil {
            order.append(f.intrinsics)
            ids[f.intrinsics] = UInt32(order.count)
        }
        var cameras = Data()
        cameras.u64(UInt64(order.count))
        for (i, k) in order.enumerated() {
            cameras.u32(UInt32(i + 1))
            cameras.u32(1) // PINHOLE: fx, fy, cx, cy
            cameras.u64(UInt64(k.width))
            cameras.u64(UInt64(k.height))
            for v in [k.fx, k.fy, k.cx, k.cy] { cameras.f64(Double(v)) }
        }

        var images = Data()
        images.u64(UInt64(frames.count))
        for (i, f) in frames.enumerated() {
            let (q, t) = worldToCamera(f.cameraToWorld)
            images.u32(UInt32(i + 1))
            for v in [q.w, q.x, q.y, q.z, t.x, t.y, t.z] { images.f64(v) }
            images.u32(ids[f.intrinsics]!)
            images.append(contentsOf: Array(imageName(f).utf8) + [0])
            images.u64(0) // 2D points
        }

        var cloud = Data(capacity: 8 + points.count * 51)
        cloud.u64(UInt64(points.count))
        for (i, p) in points.enumerated() {
            cloud.u64(UInt64(i + 1))
            for v in [p.position.x, -p.position.y, -p.position.z] { cloud.f64(Double(v)) }
            cloud.append(contentsOf: [p.color.x, p.color.y, p.color.z])
            cloud.f64(0) // reprojection error
            cloud.u64(0) // track
        }
        return (cameras, images, cloud)
    }

    /// Unit quaternion (w >= 0) and translation in COLMAP's axes.
    static func worldToCamera(_ pose: Pose) -> (q: SIMD4<Double>, t: SIMD3<Double>) {
        // R = F Rcw^T F and t = -F Rcw^T c with F = diag(1, -1, -1).
        let f: [Double] = [1, -1, -1]
        let c = [pose.c0, pose.c1, pose.c2].map { [Double($0.x), Double($0.y), Double($0.z)] }
        var r = [[Double]](repeating: [0, 0, 0], count: 3)
        for i in 0..<3 { for j in 0..<3 { r[i][j] = f[i] * c[i][j] * f[j] } }
        let center = [Double(pose.c3.x), -Double(pose.c3.y), -Double(pose.c3.z)]
        let t = (0..<3).map { i in -(r[i][0] * center[0] + r[i][1] * center[1] + r[i][2] * center[2]) }
        // The largest component first keeps the division well conditioned.
        let trace = r[0][0] + r[1][1] + r[2][2]
        var q: SIMD4<Double> // x, y, z, w
        if trace > 0 {
            let s = 2 * (trace + 1).squareRoot()
            q = SIMD4((r[2][1] - r[1][2]) / s, (r[0][2] - r[2][0]) / s, (r[1][0] - r[0][1]) / s, s / 4)
        } else if r[0][0] > r[1][1], r[0][0] > r[2][2] {
            let s = 2 * (1 + r[0][0] - r[1][1] - r[2][2]).squareRoot()
            q = SIMD4(s / 4, (r[0][1] + r[1][0]) / s, (r[0][2] + r[2][0]) / s, (r[2][1] - r[1][2]) / s)
        } else if r[1][1] > r[2][2] {
            let s = 2 * (1 + r[1][1] - r[0][0] - r[2][2]).squareRoot()
            q = SIMD4((r[0][1] + r[1][0]) / s, s / 4, (r[1][2] + r[2][1]) / s, (r[0][2] - r[2][0]) / s)
        } else {
            let s = 2 * (1 + r[2][2] - r[0][0] - r[1][1]).squareRoot()
            q = SIMD4((r[0][2] + r[2][0]) / s, (r[1][2] + r[2][1]) / s, s / 4, (r[1][0] - r[0][1]) / s)
        }
        q /= (q * q).sum().squareRoot()
        return (q.w < 0 ? -q : q, SIMD3(t[0], t[1], t[2]))
    }
}

private extension Data {
    mutating func u64(_ v: UInt64) { Swift.withUnsafeBytes(of: v.littleEndian) { append(contentsOf: $0) } }
    mutating func f64(_ v: Double) { u64(v.bitPattern) }
}
