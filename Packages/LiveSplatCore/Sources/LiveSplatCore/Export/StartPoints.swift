// Colored start points from LiDAR depth, written as sparse_pc.ply next to
// transforms.json (Nerfstudio's `ply_file_path`, used by splatfacto and Brush
// as initialization instead of COLMAP points).

import Foundation

public struct ColoredPoint: Hashable, Sendable {
    public var position: SIMD3<Float>
    public var color: SIMD3<UInt8>

    public init(position: SIMD3<Float>, color: SIMD3<UInt8>) {
        self.position = position
        self.color = color
    }
}

/// Collects points from many keyframes, keeping at most one point per voxel
/// so the cloud grows with the scanned area, not with the scan duration. When
/// it is full the voxels grow: every area keeps points, also the one scanned last.
public struct StartPointCloud: Sendable {
    public private(set) var voxelSize: Float
    public var maxPoints: Int
    public private(set) var points: [ColoredPoint] = []
    private var occupied: Set<SIMD3<Int32>> = []

    public init(voxelSize: Float = 0.01, maxPoints: Int = 1_000_000) {
        self.voxelSize = voxelSize
        self.maxPoints = maxPoints
    }

    /// Half as fine again: the first point of each larger voxel stays.
    private mutating func coarsen() {
        while points.count >= maxPoints {
            voxelSize *= 1.5
            occupied.removeAll(keepingCapacity: true)
            points = points.filter { occupied.insert(SIMD3<Int32>(($0.position / voxelSize).rounded(.down))).inserted }
        }
    }

    /// Back-projects high-confidence depth pixels of one keyframe.
    /// - Parameters:
    ///   - intrinsics: intrinsics of the color image; scaled to the depth map here.
    ///   - color: color at a continuous position in color-image pixels.
    /// - Returns: number of points added (some may have gone again if the cloud was full).
    @discardableResult
    public mutating func add(
        depth: DepthMap,
        confidence: ConfidenceMap?,
        intrinsics: CameraIntrinsics,
        cameraToWorld: Pose,
        stride: Int = 2,
        minConfidence: UInt8 = ConfidenceMap.high,
        color: (Float, Float) -> SIMD3<UInt8>
    ) -> Int {
        let k = intrinsics.scaled(toWidth: depth.width, height: depth.height)
        let toImageX = Float(intrinsics.width) / Float(depth.width)
        let toImageY = Float(intrinsics.height) / Float(depth.height)
        var added = 0
        var y = 0
        while y < depth.height {
            var x = 0
            while x < depth.width {
                defer { x += stride }
                if points.count >= maxPoints { coarsen() }
                let d = depth[x, y]
                guard d.isFinite, d > 0 else { continue }
                if let confidence, confidence.values[y * depth.width + x] < minConfidence { continue }
                let u = Float(x) + 0.5, v = Float(y) + 0.5
                let world = cameraToWorld.transform(k.unproject(u: u, v: v, depth: d))
                let voxel = SIMD3<Int32>((world / voxelSize).rounded(.down))
                guard occupied.insert(voxel).inserted else { continue }
                points.append(ColoredPoint(position: world, color: color(u * toImageX, v * toImageY)))
                added += 1
            }
            y += stride
        }
        return added
    }
}

public enum PLYWriter {
    /// Reads back what `pointCloud` writes.
    public static func readPointCloud(_ data: Data) -> [ColoredPoint]? {
        let marker = Data("end_header\n".utf8)
        guard let end = data.range(of: marker) else { return nil }
        let header = String(decoding: data[data.startIndex..<end.lowerBound], as: UTF8.self).split(separator: "\n")
        guard header.contains("format binary_little_endian 1.0"),
              header.filter({ $0.hasPrefix("property") }) == ["property float x", "property float y", "property float z",
                                                              "property uchar red", "property uchar green", "property uchar blue"],
              let n = header.first(where: { $0.hasPrefix("element vertex ") }).flatMap({ Int($0.dropFirst(15)) }),
              n >= 0, data.endIndex - end.upperBound >= n * 15 else { return nil }
        let body = [UInt8](data[end.upperBound...])
        return body.withUnsafeBytes { (b: UnsafeRawBufferPointer) -> [ColoredPoint] in
            (0..<n).map { i in
                func f(_ k: Int) -> Float { Float(bitPattern: UInt32(littleEndian: b.loadUnaligned(fromByteOffset: i * 15 + k * 4, as: UInt32.self))) }
                return ColoredPoint(position: SIMD3(f(0), f(1), f(2)), color: SIMD3(b[i * 15 + 12], b[i * 15 + 13], b[i * 15 + 14]))
            }
        }
    }

    /// Binary little-endian PLY with float x/y/z and uchar red/green/blue.
    public static func pointCloud(_ points: [ColoredPoint]) -> Data {
        var data = Data("""
        ply
        format binary_little_endian 1.0
        comment LiveSplat start points, meters, Y up
        element vertex \(points.count)
        property float x
        property float y
        property float z
        property uchar red
        property uchar green
        property uchar blue
        end_header

        """.utf8)
        data.reserveCapacity(data.count + points.count * 15)
        for p in points {
            data.appendLittleEndian(p.position.x)
            data.appendLittleEndian(p.position.y)
            data.appendLittleEndian(p.position.z)
            data.append(contentsOf: [p.color.x, p.color.y, p.color.z])
        }
        return data
    }
}
