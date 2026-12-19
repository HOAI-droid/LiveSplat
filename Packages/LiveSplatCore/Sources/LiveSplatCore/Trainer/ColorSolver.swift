// Color solver (T3, M5): with the geometry fixed, the rendered color is a
// weighted sum of splat colors, C_p = sum_i w_ip c_i + T_p bg with
// w_ip = alpha_ip T_ip, so the colors follow from a linear least-squares
// problem. A few passes over the keyframes,
//
//     c_i <- c_i + omega * sum_p w_ip (I_p - C_p) / (sum_p w_ip W_p + lambda),
//     W_p = sum_j w_jp,
//
// replace hundreds of Adam steps on the base color (KONZEPT, T3). The
// concept's denominator sum_p w_ip^2 (plain Jacobi) diverges when splats
// share pixels; sum_p w_ip W_p bounds the row sums of the normal matrix, so
// the update cannot overshoot for omega < 2 (Gershgorin), and it equals the
// concept's formula where one splat covers a pixel. Only SH band 0 is
// solved; higher bands stay as they are.

import Foundation

public enum ColorSolver {
    public struct Parameters: Sendable {
        public var passes = 3
        /// Step factor omega, converges for 0 < omega < 2.
        public var damping: Float = 1.5
        /// Regularizer in units of squared weight (about pixels): keeps
        /// barely seen splats where they are.
        public var lambda: Float = 0.5
        public var background: SIMD3<Float> = .zero
        public var threads = ProcessInfo.processInfo.activeProcessorCount
        /// Only these splats are updated (live: the ones just added); nil for all.
        public var only: Range<Int>? = nil
        public init() {}
    }

    public struct Pass: Sendable {
        /// Mean squared error over the views before this pass's update.
        public var mse: Double
        public var updated: Int
    }

    /// Sums per splat over one view: numerator (3) and denominator.
    struct Sums {
        var numerator: [SIMD3<Float>]
        var denominator: [Float]
        var squaredError: Double
    }

    static func accumulate(_ cloud: GaussianCloud, view: TrainingView, background: SIMD3<Float>) -> Sums {
        let projected = DifferentiableRasterizer.project(cloud, camera: view.camera)
        let patch = DifferentiableRasterizer.Patch.full(view.camera.intrinsics)
        let f = DifferentiableRasterizer.forward(projected, camera: view.camera, patch: patch, background: background)
        var sums = Sums(numerator: .init(repeating: .zero, count: cloud.count),
                        denominator: .init(repeating: 0, count: cloud.count), squaredError: 0)
        let s = Projection.tileSize
        let w = patch.width
        for py in 0..<patch.height {
            for px in 0..<w {
                let o = py * w + px
                let residual = SIMD3(view.image.rgb[o * 3] - f.image[o * 3],
                                     view.image.rgb[o * 3 + 1] - f.image[o * 3 + 1],
                                     view.image.rgb[o * 3 + 2] - f.image[o * 3 + 2])
                sums.squaredError += Double((residual * residual).sum())
                let range = f.ranges[(py / s) * f.tilesX + px / s]
                let pixel = SIMD2<Float>(Float(px) + 0.5, Float(py) + 0.5)
                // Same splats as the forward pass, up to its end index; first
                // their weights, then the sums.
                var weights: [(Int, Float)] = []
                var transmittance: Float = 1
                for k in range.lowerBound..<Int(f.end[o]) {
                    let index = Int(f.splats[k])
                    let p = projected[index]
                    let d = pixel - p.center
                    let power = -0.5 * (p.conic.x * d.x * d.x + p.conic.z * d.y * d.y) - p.conic.y * d.x * d.y
                    guard power <= 0 else { continue }
                    let alpha = min(0.99, p.opacity * exp(power))
                    guard alpha >= 1 / 255 else { continue }
                    weights.append((index, alpha * transmittance))
                    transmittance *= 1 - alpha
                }
                let total = weights.reduce(Float(0)) { $0 + $1.1 }
                for (index, weight) in weights {
                    sums.numerator[index] += weight * residual
                    sums.denominator[index] += weight * total
                }
            }
        }
        return sums
    }

    /// Runs the passes on `cloud` in place; returns one report per pass.
    @discardableResult
    public static func solve(_ cloud: inout GaussianCloud, views: [TrainingView], parameters p: Parameters = .init()) -> [Pass] {
        var reports: [Pass] = []
        for _ in 0..<p.passes {
            let snapshot = cloud
            let slots = Slots<Sums>(count: views.count)
            let work: @Sendable (Int) -> Void = { v in
                slots[v] = accumulate(snapshot, view: views[v], background: p.background)
            }
            if p.threads > 1 && views.count > 1 {
                DispatchQueue.concurrentPerform(iterations: views.count, execute: work)
            } else {
                for v in views.indices { work(v) }
            }
            var numerator = [SIMD3<Float>](repeating: .zero, count: cloud.count)
            var denominator = [Float](repeating: 0, count: cloud.count)
            var squaredError = 0.0, values = 0
            for (v, sums) in slots.values.enumerated() {
                guard let sums else { continue }
                for i in 0..<cloud.count {
                    numerator[i] += sums.numerator[i]
                    denominator[i] += sums.denominator[i]
                }
                squaredError += sums.squaredError
                values += views[v].image.rgb.count
            }
            var updated = 0
            let indices = p.only.map { $0.clamped(to: 0..<cloud.count) } ?? 0..<cloud.count
            for i in indices where denominator[i] > 0 {
                let delta = p.damping * numerator[i] / (denominator[i] + p.lambda)
                // color = C0 dc + 0.5 (band 0), kept in [0, 1].
                for c in 0..<3 {
                    let color = cloud.shDC[i * 3 + c] * GaussianCloud.shC0 + 0.5
                    let next = min(max(color + delta[c], 0), 1)
                    cloud.shDC[i * 3 + c] = (next - 0.5) / GaussianCloud.shC0
                }
                updated += 1
            }
            reports.append(Pass(mse: squaredError / Double(max(1, values)), updated: updated))
        }
        return reports
    }
}
