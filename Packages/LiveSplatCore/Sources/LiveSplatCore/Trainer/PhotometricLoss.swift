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
    public static func evaluate(rendered x: [Float], target y: [Float], width: Int, height: Int,
                                ssimWeight w: Float, scale: Float = 1) -> Result {
        precondition(x.count == width * height * 3 && y.count == x.count)
        let n = width * height
        var gradient = [Float](repeating: 0, count: x.count)
        var l1Sum = 0.0 // sums in Double: exact enough for finite differences
        let l1Scale = (1 - w) * scale / Float(x.count)
        for i in x.indices {
            let d = x[i] - y[i]
            l1Sum += Double(abs(d))
            gradient[i] = d > 0 ? l1Scale : (d < 0 ? -l1Scale : 0)
        }
        let l1 = Float(l1Sum / Double(x.count))

        var ssimSum = 0.0
        if w > 0 {
            let ssimScale = -w * scale / Float(x.count) // d(-w mean SSIM)
            for c in 0..<3 {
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
                    ssimSum += Double(s)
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
            }
        }
        let ssim = w > 0 ? Float(ssimSum / Double(x.count)) : 1
        let loss = Double(scale) * (Double(1 - w) * l1Sum / Double(x.count) + Double(w) * (1 - (w > 0 ? ssimSum / Double(x.count) : 1)))
        return Result(loss: Float(loss), l1: l1, ssim: ssim, gradient: gradient)
    }
}
