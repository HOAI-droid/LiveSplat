// Training loss of 3DGS: (1 - w) L1 + w (1 - SSIM), with the SSIM of the
// reference implementation (11 x 11 Gaussian window, sigma 1.5, zero
// padding, C1 = 0.01^2, C2 = 0.03^2, per channel) and its analytic gradient.

import Foundation

public enum PhotometricLoss {
    public static let windowRadius = 5
    static let c1: Float = 0.0001
    static let c2: Float = 0.0009

    static let kernel: [Float] = {
        let raw = (-windowRadius...windowRadius).map { exp(-Float($0 * $0) / (2 * 1.5 * 1.5)) }
        let sum = raw.reduce(0, +)
        return raw.map { $0 / sum }
    }()

    /// Separable Gaussian blur of one plane with zero padding ("same" size).
    /// Self-adjoint, so it also carries gradients back.
    static func blur(_ plane: [Float], width: Int, height: Int) -> [Float] {
        let r = windowRadius
        var tmp = [Float](repeating: 0, count: plane.count)
        for y in 0..<height {
            for x in 0..<width {
                var s: Float = 0
                for k in max(-r, -x)...min(r, width - 1 - x) { s += kernel[k + r] * plane[y * width + x + k] }
                tmp[y * width + x] = s
            }
        }
        var out = [Float](repeating: 0, count: plane.count)
        for y in 0..<height {
            for x in 0..<width {
                var s: Float = 0
                for k in max(-r, -y)...min(r, height - 1 - y) { s += kernel[k + r] * tmp[(y + k) * width + x] }
                out[y * width + x] = s
            }
        }
        return out
    }

    public struct Result: Sendable {
        public var loss: Float
        public var l1: Float
        public var ssim: Float
        /// dLoss / d rendered, same layout as the input.
        public var gradient: [Float]
    }

    /// Loss of an interleaved RGB image against its target. `scale` multiplies
    /// loss and gradient (to average over several patches).
    /// `channelWeights` weight each channel's L1 and SSIM terms (T6: luma
    /// over chroma); they should sum to 3 to keep the loss scale.
    public static func evaluate(rendered x: [Float], target y: [Float], width: Int, height: Int,
                                ssimWeight w: Float, scale: Float = 1,
                                channelWeights cw: SIMD3<Float> = SIMD3(repeating: 1)) -> Result {
        precondition(x.count == width * height * 3 && y.count == x.count)
        let n = width * height
        var gradient = [Float](repeating: 0, count: x.count)
        var l1Sum = 0.0 // sums in Double: exact enough for finite differences
        let l1Scale = (1 - w) * scale / Float(x.count)
        for i in x.indices {
            let d = x[i] - y[i]
            let weight = cw[i % 3]
            l1Sum += Double(weight * abs(d))
            gradient[i] = d > 0 ? weight * l1Scale : (d < 0 ? -weight * l1Scale : 0)
        }
        let l1 = Float(l1Sum / Double(x.count))

        var ssimSum = 0.0
        if w > 0 {
            for c in 0..<3 {
                let ssimScale = -w * scale * cw[c] / Float(x.count) // d(-w mean SSIM)
                var channelSum = 0.0
                var px = [Float](repeating: 0, count: n), py = px
                for i in 0..<n { px[i] = x[i * 3 + c]; py[i] = y[i * 3 + c] }
                let mx = blur(px, width: width, height: height)
                let my = blur(py, width: width, height: height)
                let exx = blur(px.map { $0 * $0 }, width: width, height: height)
                let eyy = blur(py.map { $0 * $0 }, width: width, height: height)
                let exy = blur(zip(px, py).map { $0 * $1 }, width: width, height: height)
                var dMu = [Float](repeating: 0, count: n), dXX = dMu, dXY = dMu
                for i in 0..<n {
                    let ux = mx[i], uy = my[i]
                    let sxx = exx[i] - ux * ux, syy = eyy[i] - uy * uy, sxy = exy[i] - ux * uy
                    let n1 = 2 * ux * uy + c1, n2 = 2 * sxy + c2
                    let d1 = ux * ux + uy * uy + c1, d2 = sxx + syy + c2
                    let s = n1 * n2 / (d1 * d2)
                    channelSum += Double(s)
                    let dsdMu = 2 * uy * n2 / (d1 * d2) - s * 2 * ux / d1
                    let dsdSxx = -s / d2
                    let dsdSxy = 2 * n1 / (d1 * d2)
                    // Back to raw moments: sxx = E[x^2] - ux^2, sxy = E[xy] - ux uy.
                    dMu[i] = (dsdMu - 2 * ux * dsdSxx - uy * dsdSxy) * ssimScale
                    dXX[i] = dsdSxx * ssimScale
                    dXY[i] = dsdSxy * ssimScale
                }
                let bMu = blur(dMu, width: width, height: height)
                let bXX = blur(dXX, width: width, height: height)
                let bXY = blur(dXY, width: width, height: height)
                for i in 0..<n {
                    gradient[i * 3 + c] += bMu[i] + 2 * px[i] * bXX[i] + py[i] * bXY[i]
                }
                ssimSum += Double(cw[c]) * channelSum
            }
        }
        // With weights summing to 3 the weighted SSIM mean is 1 for equal images.
        let weightMean = Double(cw.sum()) / 3
        let ssim = w > 0 ? Float(ssimSum / Double(x.count)) : 1
        let loss = Double(scale) * (Double(1 - w) * l1Sum / Double(x.count)
            + Double(w) * (weightMean - (w > 0 ? ssimSum / Double(x.count) : weightMean)))
        return Result(loss: Float(loss), l1: l1, ssim: ssim, gradient: gradient)
    }

    // MARK: T6, loss in YCbCr

    /// Full-range BT.601 (as ARKit's captured image), chroma offset by 0.5
    /// so that SSIM sees positive means.
    @inline(__always) static func ycbcr(_ r: Float, _ g: Float, _ b: Float) -> SIMD3<Float> {
        SIMD3(0.299 * r + 0.587 * g + 0.114 * b,
              -0.168_736 * r - 0.331_264 * g + 0.5 * b + 0.5,
              0.5 * r - 0.418_688 * g - 0.081_312 * b + 0.5)
    }

    public static func toYCbCr(_ rgb: [Float]) -> [Float] {
        var out = [Float](repeating: 0, count: rgb.count)
        for p in 0..<(rgb.count / 3) {
            let v = ycbcr(rgb[p * 3], rgb[p * 3 + 1], rgb[p * 3 + 2])
            out[p * 3] = v.x; out[p * 3 + 1] = v.y; out[p * 3 + 2] = v.z
        }
        return out
    }

    /// Loss in YCbCr with the luma weighted by `lumaWeight` against each
    /// chroma channel; the gradient is carried back to RGB (transpose of the
    /// linear map), so the trainer is unchanged.
    public static func evaluateYCbCr(rendered x: [Float], target y: [Float], width: Int, height: Int,
                                     ssimWeight w: Float, scale: Float = 1, lumaWeight: Float = 2) -> Result {
        let chroma = 3 / (lumaWeight + 2)
        var r = evaluate(rendered: toYCbCr(x), target: toYCbCr(y), width: width, height: height, ssimWeight: w,
                         scale: scale, channelWeights: SIMD3(lumaWeight * chroma, chroma, chroma))
        let g = r.gradient
        for p in 0..<(g.count / 3) {
            let gy = g[p * 3], gb = g[p * 3 + 1], gr = g[p * 3 + 2]
            r.gradient[p * 3] = 0.299 * gy - 0.168_736 * gb + 0.5 * gr
            r.gradient[p * 3 + 1] = 0.587 * gy - 0.331_264 * gb - 0.418_688 * gr
            r.gradient[p * 3 + 2] = 0.114 * gy + 0.5 * gb - 0.081_312 * gr
        }
        return r
    }
}
