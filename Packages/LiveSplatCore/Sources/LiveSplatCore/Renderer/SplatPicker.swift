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
    /// How far the splats in front of and behind the surface spread along the
    /// ray (half the distance between 16 and 84 % of the opacity, m).
    public var spread: Float = 0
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

        let total = 1 - candidates.reduce(Float(1)) { $0 * (1 - $1.alpha) }
        var transmittance: Float = 1
        var hit: Int?, near: Float?, far: Float?
        for candidate in candidates {
            transmittance *= 1 - candidate.alpha
            let covered = 1 - transmittance
            if hit == nil && covered >= threshold { hit = candidate.index }
            if near == nil && covered >= 0.16 * total { near = candidate.depth }
            if far == nil && covered >= 0.84 * total { far = candidate.depth }
        }
        guard let index = hit else { return nil }
        let t = surfaceDistance(cloud, index, origin: origin, direction: direction)
        // Depths are along the camera axis, the spread along the ray.
        let spread = max(0, (far ?? 0) - (near ?? 0)) / 2 / max(0.2, (forward * direction).sum())
        return SplatHit(point: origin + t * direction, distance: t, coverage: total, splat: index, spread: spread)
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
    /// How exactly a point could be set (E82), along the view and across it.
    public struct PointError: Codable, Equatable, Sendable {
        /// View direction, unit length.
        public var direction: SIMD3<Float>
        /// Spread of the splats along the view (m), see `SplatHit.spread`.
        public var spread: Float
        /// Reach of a fingertip on the surface (m).
        public var touch: Float

        /// `metersPerPoint`: size of a screen point at the distance of the hit.
        public init(hit: SplatHit, from origin: SIMD3<Float>, metersPerPoint: Float) {
            let d = hit.point - origin
            direction = d / max((d * d).sum().squareRoot(), 1e-6)
            spread = hit.spread
            touch = 2 * metersPerPoint
        }

        /// A point on the geometry (E95). At an edge or corner the picture
        /// decides, not the fingertip.
        public init(snapped hit: GeometrySnap.Hit, from origin: SIMD3<Float>, metersPerPoint: Float) {
            let d = hit.point - origin
            direction = d / max((d * d).sum().squareRoot(), 1e-6)
            spread = hit.scatter
            touch = (hit.kind == .surface ? 2 : 1.5) * metersPerPoint
        }

        /// Squared share in a length along `axis`.
        func share(along axis: SIMD3<Float>) -> Float {
            let c = (axis * direction).sum(), along = Tolerance.spread * spread * c
            return along * along + touch * touch * max(0, 1 - c * c)
        }
    }

    /// Measured against a laser scan of two rooms and two close-up objects
    /// (Bench/README.md): 81 to 93 % of 53 000 lengths lie within the tolerance.
    enum Tolerance {
        /// Of every length, for both ends together (m).
        static let base: Float = 0.008
        /// Times the spread of the splats.
        static let spread: Float = 2
        /// Share of the length without and with a Kontrollmaß.
        static let scale: Float = 0.025, calibrated: Float = 0.017
    }

    public struct Segment: Codable, Equatable, Identifiable, Sendable {
        public var id = UUID()
        public var a: SIMD3<Float>
        public var b: SIMD3<Float>
        /// Rejects measurements whose rays found little opacity.
        public var weakest: Float
        /// nil in measurements from before the tolerance existed.
        public var errorA: PointError?
        public var errorB: PointError?

        public init(a: SIMD3<Float>, b: SIMD3<Float>, weakest: Float = 1, errorA: PointError? = nil, errorB: PointError? = nil) {
            self.a = a
            self.b = b
            self.weakest = weakest
            self.errorA = errorA
            self.errorB = errorB
        }

        /// Uncertainty of the two ends (m, not scaled).
        var ends: Float {
            let axis = (b - a) / max(rawLength, 1e-6)
            let share = [errorA, errorB].compactMap { $0?.share(along: axis) }.reduce(0, +)
            return (Tolerance.base * Tolerance.base + share).squareRoot()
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
        /// Relative uncertainty the reference length itself brings in: large for short ones.
        public var uncertainty: Float?
    }

    public init() {}

    /// One end of a segment.
    public struct End: Hashable, Sendable {
        public var segment: UUID
        public var first: Bool
        public init(segment: UUID, first: Bool) {
            self.segment = segment
            self.first = first
        }
    }

    public func point(_ end: End) -> SIMD3<Float>? {
        segments.first { $0.id == end.segment }.map { end.first ? $0.a : $0.b }
    }

    /// The end closest to a place on the screen, within `reach` points.
    public func end(near at: SIMD2<Float>, camera: RenderCamera, reach: Float) -> End? {
        var best: (End, Float)?
        for s in segments {
            for first in [true, false] {
                guard let p = SplatPicker.screen(first ? s.a : s.b, camera: camera) else { continue }
                let d = p - at, away = (d * d).sum().squareRoot()
                if away <= reach, away < best?.1 ?? .infinity { best = (End(segment: s.id, first: first), away) }
            }
        }
        return best?.0
    }

    /// Sets an end elsewhere. A segment with a known length keeps it: then the scale changes.
    public mutating func move(_ end: End, to point: SIMD3<Float>, error: PointError?) {
        guard let i = segments.firstIndex(where: { $0.id == end.segment }) else { return }
        if end.first {
            segments[i].a = point
            segments[i].errorA = error
        } else {
            segments[i].b = point
            segments[i].errorB = error
        }
        if let reference, reference.segment == end.segment { calibrate(segments[i], toMeters: reference.meters) }
    }

    public func length(_ segment: Segment) -> Float { segment.rawLength * scale }

    /// The true length lies within `length` ± this in about nine of ten cases (m).
    public func tolerance(_ segment: Segment) -> Float {
        var share = Tolerance.scale
        if let reference {
            // Without a stored value (older files) the length tells how much its ends matter.
            let own = reference.uncertainty ?? Tolerance.base / max(reference.meters, 0.01)
            share = (Tolerance.calibrated * Tolerance.calibrated + own * own).squareRoot()
        }
        let ends = segment.ends * scale, length = share * length(segment)
        return (ends * ends + length * length).squareRoot()
    }

    /// Whether a reference of this length makes other measurements more certain.
    public static func isUseful(reference meters: Float, segment: Segment) -> Bool {
        let own = segment.ends / max(meters, 0.01)
        return (Tolerance.calibrated * Tolerance.calibrated + own * own).squareRoot() < Tolerance.scale
    }

    /// Length and tolerance as shown: "82,4 cm ± 0,9", "82 cm ± 2", "2,43 m ± 0,06".
    /// No digits beyond what the tolerance allows.
    public static func format(_ meters: Float, tolerance: Float, decimalSeparator: String = ",") -> String {
        func text(_ v: Float, _ digits: Int) -> String {
            String(format: "%.\(digits)f", Double(v)).replacingOccurrences(of: ".", with: decimalSeparator)
        }
        if meters >= 1 {
            // Never "± 0,00".
            return "\(text(meters, 2)) m ± \(text(max(tolerance, 0.01), 2))"
        }
        let cm = tolerance * 100
        return cm < 0.95 ? "\(text(meters * 100, 1)) cm ± \(text(max(cm, 0.1), 1))" : "\(text(meters * 100, 0)) cm ± \(text(cm, 0))"
    }

    /// Relative deviation of a measured length from the reference, (measured - true) / true.
    public static func deviation(measured: Float, reference: Float) -> Float {
        (measured - reference) / reference
    }

    /// Sets the scale so that `segment` measures exactly `meters`.
    public mutating func calibrate(_ segment: Segment, toMeters meters: Float) {
        guard segment.rawLength > 0, meters > 0 else { return }
        reference = Reference(segment: segment.id, meters: meters, measuredMeters: length(segment),
                              uncertainty: segment.ends / meters)
        scale = meters / segment.rawLength
    }

    public static func sidecar(for file: URL) -> URL {
        Sidecar.url(for: file, scanFile: "measurements.json", suffix: "measure.json")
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
