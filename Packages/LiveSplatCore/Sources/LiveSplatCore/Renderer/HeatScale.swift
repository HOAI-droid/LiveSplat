// Color scales of the viewer's heat maps (E72).

import Foundation

enum RendererResources {
    /// Source of the viewer's shaders, compiled at run time.
    static var splatShader: URL? { Bundle.module.url(forResource: "GaussianSplat", withExtension: "metal") }
}

public struct HeatScale: Hashable, Sendable {
    public struct Stop: Hashable, Sendable {
        public var value: Float
        public var color: SIMD3<Float>
    }

    /// Ascending values.
    public var stops: [Stop]
    /// Values are interpolated on a logarithmic scale.
    public var logarithmic: Bool

    public func color(_ value: Float) -> SIMD3<Float> {
        guard let first = stops.first, value > first.value else { return stops.first?.color ?? .zero }
        for (a, b) in zip(stops, stops.dropFirst()) where value < b.value {
            let t = logarithmic ? log(value / a.value) / log(b.value / a.value) : (value - a.value) / (b.value - a.value)
            return a.color + (b.color - a.color) * t
        }
        return stops.last!.color
    }

    /// Shaded layers per pixel; the same stops as OVERDRAW_STOPS in GaussianSplat.metal.
    public static let overdraw = HeatScale(stops: [
        Stop(value: 1, color: SIMD3(0.02, 0.02, 0.10)), Stop(value: 8, color: SIMD3(0.05, 0.25, 0.95)),
        Stop(value: 24, color: SIMD3(0.00, 0.75, 0.80)), Stop(value: 64, color: SIMD3(0.20, 0.80, 0.25)),
        Stop(value: 128, color: SIMD3(0.98, 0.80, 0.10)), Stop(value: 256, color: SIMD3(0.90, 0.12, 0.10)),
    ], logarithmic: true)

    /// ScanQuality.difference. Sharp models of two objects lie below the
    /// middle, the same ones blurred to twice the splat size above it.
    public static let quality = HeatScale(stops: [
        Stop(value: 0.010, color: SIMD3(0.15, 0.75, 0.30)), Stop(value: 0.016, color: SIMD3(0.98, 0.82, 0.12)),
        Stop(value: 0.026, color: SIMD3(0.90, 0.15, 0.10)),
    ], logarithmic: false)
}
