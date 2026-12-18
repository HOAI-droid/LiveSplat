// Image quality metrics.
//
// Definitions follow the original 3DGS evaluation code (graphdeco-inria,
// utils/loss_utils.py and utils/image_utils.py) so that numbers are directly
// comparable with published results and the desktop references:
// - PSNR from the MSE over all pixels and channels, peak value 1.
// - SSIM with an 11x11 Gaussian window (sigma 1.5), per channel, zero padding
//   ("same" convolution), C1 = 0.01^2, C2 = 0.03^2, averaged over all pixels
//   and channels.

import Foundation

public enum Metrics {
    public static func mse(_ a: RGBImage, _ b: RGBImage) -> Double {
        precondition(a.width == b.width && a.height == b.height, "image sizes differ")
        var sum = 0.0
        for i in a.pixels.indices {
            let d = Double(a.pixels[i]) - Double(b.pixels[i])
            sum += d * d
        }
        return sum / Double(a.pixels.count)
    }

    /// PSNR in dB. Identical images give +infinity.
    public static func psnr(_ a: RGBImage, _ b: RGBImage) -> Double {
        let error = mse(a, b)
        return error == 0 ? .infinity : -10 * log10(error)
    }

    public static func ssim(_ a: RGBImage, _ b: RGBImage) -> Double {
        precondition(a.width == b.width && a.height == b.height, "image sizes differ")
        var total = 0.0
        for c in 0..<3 {
            total += ssimPlane(a.channel(c), b.channel(c), width: a.width, height: a.height)
        }
        return total / 3
    }

    static let windowSize = 11
    static let windowSigma = 1.5

    /// Normalized 1D Gaussian; the 2D window is its outer product.
    static let gaussian: [Double] = {
        let center = Double(windowSize / 2)
        let raw = (0..<windowSize).map { exp(-pow(Double($0) - center, 2) / (2 * windowSigma * windowSigma)) }
        let sum = raw.reduce(0, +)
        return raw.map { $0 / sum }
    }()

    /// Mean SSIM of one channel.
    static func ssimPlane(_ x: [Float], _ y: [Float], width: Int, height: Int) -> Double {
        let n = width * height
        var xx = [Double](repeating: 0, count: n)
        var yy = [Double](repeating: 0, count: n)
        var xy = [Double](repeating: 0, count: n)
        let xd = x.map(Double.init)
        let yd = y.map(Double.init)
        for i in 0..<n {
            xx[i] = xd[i] * xd[i]
            yy[i] = yd[i] * yd[i]
            xy[i] = xd[i] * yd[i]
        }
        let muX = blur(xd, width: width, height: height)
        let muY = blur(yd, width: width, height: height)
        let eXX = blur(xx, width: width, height: height)
        let eYY = blur(yy, width: width, height: height)
        let eXY = blur(xy, width: width, height: height)

        let c1 = 0.01 * 0.01
        let c2 = 0.03 * 0.03
        var sum = 0.0
        for i in 0..<n {
            let mx = muX[i], my = muY[i]
            let sxx = eXX[i] - mx * mx
            let syy = eYY[i] - my * my
            let sxy = eXY[i] - mx * my
            sum += ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx * mx + my * my + c1) * (sxx + syy + c2))
        }
        return sum / Double(n)
    }

    /// Separable Gaussian blur with zero padding, output size == input size.
    static func blur(_ input: [Double], width: Int, height: Int) -> [Double] {
        let k = gaussian
        let r = windowSize / 2
        var horizontal = [Double](repeating: 0, count: input.count)
        for y in 0..<height {
            let row = y * width
            for x in 0..<width {
                var acc = 0.0
                for t in 0..<windowSize {
                    let sx = x + t - r
                    if sx >= 0 && sx < width { acc += k[t] * input[row + sx] }
                }
                horizontal[row + x] = acc
            }
        }
        var output = [Double](repeating: 0, count: input.count)
        for y in 0..<height {
            for x in 0..<width {
                var acc = 0.0
                for t in 0..<windowSize {
                    let sy = y + t - r
                    if sy >= 0 && sy < height { acc += k[t] * horizontal[sy * width + x] }
                }
                output[y * width + x] = acc
            }
        }
        return output
    }
}
