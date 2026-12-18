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
/// so the cloud grows with the scanned area, not with the scan duration.
public struct StartPointCloud: Sendable {
    public var voxelSize: Float
    public var maxPoints: Int
    public private(set) var points: [ColoredPoint] = []
    private var occupied: Set<SIMD3<Int32>> = []

    public init(voxelSize: Float = 0.01, maxPoints: Int = 1_000_000) {
        self.voxelSize = voxelSize
        self.maxPoints = maxPoints
    }

    /// Back-projects high-confidence depth pixels of one keyframe.
    /// - Parameters:
    ///   - intrinsics: intrinsics of the color image; scaled to the depth map here.
    ///   - color: color at a continuous position in color-image pixels.
    /// - Returns: number of points added.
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
                guard points.count < maxPoints else { return added }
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
