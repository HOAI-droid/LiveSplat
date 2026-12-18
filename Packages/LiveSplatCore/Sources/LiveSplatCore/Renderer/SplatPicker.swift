// Picking a surface point under a pixel (M8 measuring tool).
//
// The pixel is composited front to back exactly as the rasterizer does; the
// surface is where the accumulated opacity first reaches one half (median
// depth). The 3D point comes from the splat that crosses that threshold:
// for a flat splat the ray meets its plane, otherwise the point on the ray
// closest to its center. A ray prefilter keeps this cheap enough for a tap
// on a million splats.

import Foundation

public struct SplatHit: Equatable, Sendable {
    /// World position of the surface point.
    public var point: SIMD3<Float>
    /// Distance from the camera along the ray.
    public var distance: Float
    /// Opacity accumulated along the whole ray, 0...1.
    public var coverage: Float
    /// Splat that crossed the threshold.
    public var splat: Int
}

public enum SplatPicker {
    /// World-space ray through a continuous pixel position.
    public static func ray(camera: RenderCamera, pixel: SIMD2<Float>) -> (origin: SIMD3<Float>, direction: SIMD3<Float>) {
        let local = camera.intrinsics.unproject(u: pixel.x, v: pixel.y, depth: 1)
        let target = camera.pose.transform(local)
        let origin = camera.position
        let d = target - origin
        return (origin, d / (d * d).sum().squareRoot())
    }

    /// Screen position of a world point, nil behind the camera.
    public static func screen(_ point: SIMD3<Float>, camera: RenderCamera) -> SIMD2<Float>? {
        let p = camera.view.transform(point)
        guard -p.z > camera.near else { return nil }
        return camera.intrinsics.project(p)
    }

    public static func pick(_ cloud: GaussianCloud, camera: RenderCamera, pixel: SIMD2<Float>, threshold: Float = 0.5) -> SplatHit? {
        let (origin, direction) = ray(camera: camera, pixel: pixel)
        let forward = camera.pose.transform(SIMD3(0, 0, -1)) - origin
        // Size of one pixel per meter of depth, for the low-pass filter.
        let pixelAngle = 1 / camera.intrinsics.fx

        var candidates: [(depth: Float, index: Int, alpha: Float)] = []
        for i in 0..<cloud.count {
            let c = cloud.position(i) - origin
            let along = (c * direction).sum()
            guard along > camera.near else { continue }
            let off = c - along * direction
            let s = cloud.scale(i)
            let reach = 3 * max(s.x, s.y, s.z) + 2 * pixelAngle * along
            guard (off * off).sum() <= reach * reach else { continue }
            guard let p = Projection.project(cloud: cloud, index: i, camera: camera) else { continue }
            let d = pixel - p.center
            let power = -0.5 * (p.conic.x * d.x * d.x + p.conic.z * d.y * d.y) - p.conic.y * d.x * d.y
            guard power <= 0 else { continue }
            let alpha = min(0.99, p.opacity * exp(power))
            guard alpha >= 1 / 255 else { continue }
            candidates.append(((c * forward).sum(), i, alpha))
        }
        candidates.sort { $0.depth < $1.depth }

        var transmittance: Float = 1
        var hit: Int?
        for candidate in candidates {
            transmittance *= 1 - candidate.alpha
            if hit == nil && 1 - transmittance >= threshold { hit = candidate.index }
        }
        guard let index = hit else { return nil }
        let t = surfaceDistance(cloud, index, origin: origin, direction: direction)
        return SplatHit(point: origin + t * direction, distance: t, coverage: 1 - transmittance, splat: index)
    }

    /// Where the ray meets one splat: its plane if it is flat (and the
    /// intersection stays within 3 sigma), else the closest point to its center.
    static func surfaceDistance(_ cloud: GaussianCloud, _ i: Int, origin: SIMD3<Float>, direction: SIMD3<Float>) -> Float {
        let center = cloud.position(i)
        let closest = ((center - origin) * direction).sum()
        let s = cloud.scale(i)
        let sorted = [s.x, s.y, s.z].sorted()
        guard sorted[0] < 0.25 * sorted[1] else { return closest }
        let (normal, _) = SceneAlignment.normalAndArea(cloud, i)
        let facing = (normal * direction).sum()
        guard abs(facing) > 0.05 else { return closest }
        let t = ((center - origin) * normal).sum() / facing
        let p = origin + t * direction - center
        return (p * p).sum() <= 9 * sorted[2] * sorted[2] ? t : closest
    }
}

// MARK: Measurements

/// Measured segments and the scale correction of one scan or splat file:
/// `measurements.json` in a scan folder (shared by its instant and trained
/// splats, which use the same coordinates), else `<file>.measure.json`. Points are in the file's own coordinates;
/// `scale` multiplies every length (1 = ARKit metric as recorded).
public struct MeasurementSet: Codable, Equatable, Sendable {
    public struct Segment: Codable, Equatable, Identifiable, Sendable {
        public var id = UUID()
        public var a: SIMD3<Float>
        public var b: SIMD3<Float>
        /// Rejects measurements whose rays found little opacity.
        public var weakest: Float

        public init(a: SIMD3<Float>, b: SIMD3<Float>, weakest: Float = 1) {
            self.a = a
            self.b = b
            self.weakest = weakest
        }

        public var rawLength: Float {
            let d = b - a
            return (d * d).sum().squareRoot()
        }
    }

    public var scale: Float = 1
    public var segments: [Segment] = []
    /// Reference length entered by the user for the segment that set `scale`.
    public var reference: Reference?

    public struct Reference: Codable, Equatable, Sendable {
        public var segment: UUID
        public var meters: Float
        public var measuredMeters: Float
    }

    public init() {}

    public func length(_ segment: Segment) -> Float { segment.rawLength * scale }

    /// Relative deviation of a measured length from the reference, (measured - true) / true.
    public static func deviation(measured: Float, reference: Float) -> Float {
        (measured - reference) / reference
    }

    /// Sets the scale so that `segment` measures exactly `meters`.
    public mutating func calibrate(_ segment: Segment, toMeters meters: Float) {
        guard segment.rawLength > 0, meters > 0 else { return }
        reference = Reference(segment: segment.id, meters: meters, measuredMeters: length(segment))
        scale = meters / segment.rawLength
    }

    public static func sidecar(for file: URL) -> URL {
        let folder = file.deletingLastPathComponent()
        if FileManager.default.fileExists(atPath: folder.appendingPathComponent("transforms.json").path) {
            return folder.appendingPathComponent("measurements.json")
        }
        return file.deletingPathExtension().appendingPathExtension("measure.json")
    }

    public static func load(for file: URL) -> MeasurementSet {
        guard let data = try? Data(contentsOf: sidecar(for: file)),
              let set = try? JSONDecoder().decode(MeasurementSet.self, from: data) else { return MeasurementSet() }
        return set
    }

    public func save(for file: URL) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(self).write(to: Self.sidecar(for: file), options: .atomic)
    }
}

public extension GaussianCloud {
    /// Uniform scale about the origin (positions and Gaussian sizes).
    func scaled(by factor: Float) -> GaussianCloud {
        guard factor != 1, factor > 0 else { return self }
        var copy = self
        let logFactor = log(factor)
        for k in positions.indices { copy.positions[k] *= factor }
        for k in logScales.indices { copy.logScales[k] += logFactor }
        return copy
    }
}
