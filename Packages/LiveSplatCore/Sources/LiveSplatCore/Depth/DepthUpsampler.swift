// Dense depth for instant splats (T1): joint bilateral upsampling of the
// LiDAR depth (256 x 192) to the working resolution, guided by the color
// image (Kopf et al. 2007). Two additions for LiDAR:
//   - ARKit confidence weights each sample; low confidence is ignored.
//   - Edge-preserving selection: only samples close in depth to the
//     strongest sample are used, so no "flying pixels" appear between
//     foreground and background at depth edges.
//   - A weighted linear fit instead of the weighted mean, so sloped
//     surfaces keep their depth at the image border too.
//
// This file is the CPU reference. Shaders/DepthUpsample.metal implements the
// same math per pixel; MetalDepthUpsampler runs it.

import Foundation

/// Single-channel image, row-major, values usually in 0...1.
public struct GrayImage: Hashable, Sendable {
    public var width: Int
    public var height: Int
    public var values: [Float]

    public init(width: Int, height: Int, values: [Float]) {
        precondition(values.count == width * height)
        self.width = width
        self.height = height
        self.values = values
    }

    public subscript(x: Int, y: Int) -> Float { values[y * width + x] }
}

/// RGB image, row-major, interleaved, values in 0...1 (sRGB encoded as captured).
public struct ColorImage: Hashable, Sendable {
    public var width: Int
    public var height: Int
    public var rgb: [Float]

    public init(width: Int, height: Int, rgb: [Float]) {
        precondition(rgb.count == width * height * 3)
        self.width = width
        self.height = height
        self.rgb = rgb
    }

    public init(width: Int, height: Int, fill: SIMD3<Float> = .zero) {
        self.width = width
        self.height = height
        rgb = [Float](repeating: 0, count: width * height * 3)
        for i in 0..<(width * height) {
            rgb[i * 3] = fill.x
            rgb[i * 3 + 1] = fill.y
            rgb[i * 3 + 2] = fill.z
        }
    }

    public subscript(x: Int, y: Int) -> SIMD3<Float> {
        get {
            let o = (y * width + x) * 3
            return SIMD3(rgb[o], rgb[o + 1], rgb[o + 2])
        }
        set {
            let o = (y * width + x) * 3
            rgb[o] = newValue.x
            rgb[o + 1] = newValue.y
            rgb[o + 2] = newValue.z
        }
    }

    /// BT.601 luma, the guide for depth upsampling.
    public var luma: GrayImage {
        var values = [Float](repeating: 0, count: width * height)
        for i in 0..<(width * height) {
            values[i] = 0.299 * rgb[i * 3] + 0.587 * rgb[i * 3 + 1] + 0.114 * rgb[i * 3 + 2]
        }
        return GrayImage(width: width, height: height, values: values)
    }

    /// Box-filtered copy, e.g. 1920 x 1440 -> 480 x 360 with factor 4.
    public func downsampled(by factor: Int) -> ColorImage {
        precondition(factor >= 1)
        guard factor > 1 else { return self }
        let w = width / factor, h = height / factor
        var out = ColorImage(width: w, height: h)
        let norm = 1 / Float(factor * factor)
        for y in 0..<h {
            for x in 0..<w {
                var sum = SIMD3<Float>.zero
                for dy in 0..<factor {
                    for dx in 0..<factor { sum += self[x * factor + dx, y * factor + dy] }
                }
                out[x, y] = sum * norm
            }
        }
        return out
    }
}

/// Depth at the working resolution. 0 = no depth.
public struct DenseDepth: Hashable, Sendable {
    public var width: Int
    public var height: Int
    public var meters: [Float]
    /// Working pixels per source (LiDAR) pixel.
    public var sourceScale: Float

    public init(width: Int, height: Int, meters: [Float], sourceScale: Float = 1) {
        precondition(meters.count == width * height)
        self.width = width
        self.height = height
        self.meters = meters
        self.sourceScale = sourceScale
    }

    public subscript(x: Int, y: Int) -> Float { meters[y * width + x] }

    public var validFraction: Float {
        guard !meters.isEmpty else { return 0 }
        return Float(meters.lazy.filter { $0 > 0 }.count) / Float(meters.count)
    }
}

public struct DepthUpsampler: Sendable {
    public struct Parameters: Hashable, Sendable {
        /// Low-resolution window radius: 2 means 4 x 4 samples.
        public var radius = 2
        /// Spatial sigma in low-resolution pixels.
        public var sigmaSpatial: Float = 1.0
        /// Range sigma on the luma guide (0...1).
        public var sigmaRange: Float = 0.08
        /// Sample weights by ARKit confidence (low, medium, high).
        public var confidenceWeights: SIMD3<Float> = [0, 0.4, 1]
        /// Samples farther than this from the strongest sample are left out:
        /// relative part times depth plus an absolute part, in meters.
        public var edgeRelative: Float = 0.04
        public var edgeAbsolute: Float = 0.02
        /// Below this summed spatial and confidence weight (of the samples
        /// kept) the pixel stays without depth. The range term only chooses
        /// between samples; a pixel whose color matches no sample still gets
        /// the depth of the most similar one.
        public var minWeight: Float = 0.05
        /// Depths beyond this are dropped (scan mode limit).
        public var maxDepth: Float = .infinity

        public init(maxDepth: Float = .infinity) { self.maxDepth = maxDepth }
    }

    public var parameters: Parameters

    /// Keeps the range term from vanishing, so the strongest sample is
    /// still found when no sample matches the guide.
    static let rangeFloor: Float = 1e-4

    public init(parameters: Parameters = Parameters()) {
        self.parameters = parameters
    }

    /// Upsamples `depth` to the size of `guide`.
    public func upsample(depth: DepthMap, confidence: ConfidenceMap?, guide: GrayImage) -> DenseDepth {
        let p = parameters
        let w = guide.width, h = guide.height
        let sx = Float(depth.width) / Float(w)
        let sy = Float(depth.height) / Float(h)
        let invSpatial = 1 / (2 * p.sigmaSpatial * p.sigmaSpatial)
        let invRange = 1 / (2 * p.sigmaRange * p.sigmaRange)
        let window = 2 * p.radius
        var out = [Float](repeating: 0, count: w * h)
        var candidateDepth = [Float](repeating: 0, count: window * window)
        var candidateWeight = [Float](repeating: 0, count: window * window)
        var candidateSupport = [Float](repeating: 0, count: window * window)
        var candidateX = [Float](repeating: 0, count: window * window)
        var candidateY = [Float](repeating: 0, count: window * window)
        var included = [Bool](repeating: false, count: window * window)

        for y in 0..<h {
            let ly = (Float(y) + 0.5) * sy - 0.5
            let y0 = Int(ly.rounded(.down)) - p.radius + 1
            for x in 0..<w {
                let lx = (Float(x) + 0.5) * sx - 0.5
                let x0 = Int(lx.rounded(.down)) - p.radius + 1
                let g = guide[x, y]
                var count = 0
                var best = -1
                var bestWeight: Float = 0
                for j in 0..<window {
                    let qy = y0 + j
                    guard qy >= 0, qy < depth.height else { continue }
                    for i in 0..<window {
                        let qx = x0 + i
                        guard qx >= 0, qx < depth.width else { continue }
                        let d = depth[qx, qy]
                        guard d.isFinite, d > 0, d <= p.maxDepth else { continue }
                        let c = confidence.map { p.confidenceWeights[Int(min($0.values[qy * depth.width + qx], 2))] } ?? 1
                        guard c > 0 else { continue }
                        let dx = Float(qx) - lx, dy = Float(qy) - ly
                        // Guide value at the sample's position in the target image.
                        let gx = min(max(Int((Float(qx) + 0.5) / sx), 0), w - 1)
                        let gy = min(max(Int((Float(qy) + 0.5) / sy), 0), h - 1)
                        let dg = g - guide[gx, gy]
                        let support = c * exp(-(dx * dx + dy * dy) * invSpatial)
                        let weight = support * (exp(-dg * dg * invRange) + Self.rangeFloor)
                        candidateDepth[count] = d
                        candidateWeight[count] = weight
                        candidateSupport[count] = support
                        candidateX[count] = Float(qx)
                        candidateY[count] = Float(qy)
                        if weight > bestWeight {
                            bestWeight = weight
                            best = count
                        }
                        count += 1
                    }
                }
                guard best >= 0 else { continue }
                let reference = candidateDepth[best]
                let tolerance = p.edgeRelative * reference + p.edgeAbsolute
                // Weighted linear fit d = a + b dx + c dy around the pixel
                // (moving least squares of degree 1). Unlike a weighted mean
                // it reproduces sloped surfaces, also at the image border
                // where the window is one-sided.
                var s0: Float = 0, mx: Float = 0, my: Float = 0, md: Float = 0, support: Float = 0
                var lowest = Float.infinity, highest: Float = 0
                let rx = candidateX[best], ry = candidateY[best]
                for k in 0..<count {
                    // The tolerance grows with the distance to the strongest
                    // sample, so steep but smooth surfaces (a floor seen at a
                    // grazing angle) are not mistaken for depth edges.
                    let spacing = ((candidateX[k] - rx) * (candidateX[k] - rx) + (candidateY[k] - ry) * (candidateY[k] - ry)).squareRoot()
                    included[k] = abs(candidateDepth[k] - reference) <= tolerance * (1 + spacing)
                    guard included[k] else { continue }
                    let wk = candidateWeight[k], d = candidateDepth[k]
                    s0 += wk
                    mx += wk * (candidateX[k] - lx)
                    my += wk * (candidateY[k] - ly)
                    md += wk * d
                    support += candidateSupport[k]
                    lowest = min(lowest, d)
                    highest = max(highest, d)
                }
                guard support >= p.minWeight else { continue }
                mx /= s0; my /= s0; md /= s0
                // Second pass, centered on the weighted mean (well conditioned).
                var cxx: Float = 0, cxy: Float = 0, cyy: Float = 0, cxd: Float = 0, cyd: Float = 0
                for k in 0..<count where included[k] {
                    let wk = candidateWeight[k]
                    let dx = candidateX[k] - lx - mx, dy = candidateY[k] - ly - my, dd = candidateDepth[k] - md
                    cxx += wk * dx * dx; cxy += wk * dx * dy; cyy += wk * dy * dy
                    cxd += wk * dx * dd; cyd += wk * dy * dd
                }
                var value = md
                let det = cxx * cyy - cxy * cxy
                if det > 1e-4 * cxx * cyy, det > 0 {
                    let gx = (cyy * cxd - cxy * cyd) / det
                    let gy = (cxx * cyd - cxy * cxd) / det
                    // Value of the plane at the pixel (offset -mean from the centroid),
                    // extrapolated at most one tolerance beyond the samples used.
                    value = min(max(md - gx * mx - gy * my, lowest - tolerance), highest + tolerance)
                }
                out[y * w + x] = value
            }
        }
        return DenseDepth(width: w, height: h, meters: out, sourceScale: 1 / max(sx, sy))
    }
}
