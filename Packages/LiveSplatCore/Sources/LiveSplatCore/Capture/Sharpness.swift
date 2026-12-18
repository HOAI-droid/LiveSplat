// Edge score of a luma image: variance of the Laplacian on a sparse grid.
// Blur removes high frequencies, so the variance drops. Evaluating every
// `step`-th pixel of a 1920 x 1440 Y plane with step 8 touches ~43k pixels
// and stays well below the 1 ms frame budget of the keyframe decision.

import Foundation

public enum Sharpness {
    /// - Parameters:
    ///   - luma: 8-bit luma plane (e.g. plane 0 of ARKit's YCbCr buffer).
    ///   - bytesPerRow: row stride of the plane in bytes.
    ///   - step: grid spacing of the evaluated pixels.
    public static func laplacianVariance(
        luma: UnsafeBufferPointer<UInt8>,
        width: Int,
        height: Int,
        bytesPerRow: Int,
        step: Int = 8
    ) -> Float {
        precondition(step >= 1 && width >= 3 && height >= 3)
        precondition(luma.count >= (height - 1) * bytesPerRow + width)
        var sum = 0.0
        var sumSquares = 0.0
        var count = 0
        var y = 1
        while y < height - 1 {
            let row = y * bytesPerRow
            var x = 1
            while x < width - 1 {
                let center = Int(luma[row + x]) * 4
                let neighbors = Int(luma[row + x - 1]) + Int(luma[row + x + 1])
                    + Int(luma[row - bytesPerRow + x]) + Int(luma[row + bytesPerRow + x])
                let laplacian = Double(center - neighbors)
                sum += laplacian
                sumSquares += laplacian * laplacian
                count += 1
                x += step
            }
            y += step
        }
        guard count > 0 else { return 0 }
        let mean = sum / Double(count)
        return Float(sumSquares / Double(count) - mean * mean)
    }

    public static func laplacianVariance(luma: [UInt8], width: Int, height: Int, step: Int = 8) -> Float {
        luma.withUnsafeBufferPointer {
            laplacianVariance(luma: $0, width: width, height: height, bytesPerRow: width, step: step)
        }
    }
}

/// ARKit delivers full-range BT.601 YCbCr (420f). Used to color start points.
public enum YCbCr {
    public static func toRGB(y: UInt8, cb: UInt8, cr: UInt8) -> SIMD3<UInt8> {
        let yf = Float(y), cbf = Float(cb) - 128, crf = Float(cr) - 128
        let r = yf + 1.402 * crf
        let g = yf - 0.344136 * cbf - 0.714136 * crf
        let b = yf + 1.772 * cbf
        func clamp(_ v: Float) -> UInt8 { UInt8(min(max(v.rounded(), 0), 255)) }
        return SIMD3(clamp(r), clamp(g), clamp(b))
    }
}
