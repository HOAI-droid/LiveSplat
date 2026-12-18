// Differentiable CPU rasterizer (M4): the forward pass of CPURasterizer plus
// the analytic backward pass of 3DGS (backward.cu) for positions, log
// scales, rotations, opacity logits and the SH band 0. It is the oracle for
// the Metal training kernels and runs the CPU trainer.
//
// The forward pass is CPURasterizer.render up to float rounding (same
// projection, culling and early termination), so held-out views rendered by
// the viewer show exactly what was trained. Higher SH bands are used in the
// forward pass but neither trained nor differentiated with respect to the
// view direction (instant splats start at band 0; training higher bands is
// part of the Metal trainer).

import Foundation

/// Gradients for a GaussianCloud, same layout as the cloud's arrays.
public struct CloudGradients: Sendable {
    public var positions: [Float]
    public var logScales: [Float]
    public var rotations: [Float]
    public var logitOpacities: [Float]
    public var shDC: [Float]

    public init(count: Int) {
        positions = .init(repeating: 0, count: count * 3)
        logScales = .init(repeating: 0, count: count * 3)
        rotations = .init(repeating: 0, count: count * 4)
        logitOpacities = .init(repeating: 0, count: count)
        shDC = .init(repeating: 0, count: count * 3)
    }

    public var count: Int { logitOpacities.count }

    public mutating func add(_ other: CloudGradients) {
        precondition(other.count == count)
        func add(_ a: inout [Float], _ b: [Float]) { for i in a.indices { a[i] += b[i] } }
        add(&positions, other.positions)
        add(&logScales, other.logScales)
        add(&rotations, other.rotations)
        add(&logitOpacities, other.logitOpacities)
        add(&shDC, other.shDC)
    }
}

public enum DifferentiableRasterizer {
    /// Pixel rectangle [x0, x1) x [y0, y1) of the full camera image.
    public struct Patch: Hashable, Sendable {
        public var x0, y0, x1, y1: Int
        public init(x0: Int, y0: Int, x1: Int, y1: Int) {
            self.x0 = x0; self.y0 = y0; self.x1 = x1; self.y1 = y1
        }
        public static func full(_ k: CameraIntrinsics) -> Patch { Patch(x0: 0, y0: 0, x1: k.width, y1: k.height) }
        public var width: Int { x1 - x0 }
        public var height: Int { y1 - y0 }
    }

    /// Per-splat values of the projection that the backward pass needs.
    public struct Projected: Sendable {
        public var visible: Bool
        public var center: SIMD2<Float>
        public var depth: Float
        public var conic: SIMD3<Float>
        public var radius: Float
        public var opacity: Float
        public var color: SIMD3<Float>
        /// 1 per channel where the color is not clamped at 0, else 0.
        public var colorActive: SIMD3<Float>
    }

    /// What the forward pass keeps for the backward pass of one patch.
    public struct Forward: Sendable {
        public var patch: Patch
        /// Rendered RGB of the patch, row-major.
        public var image: [Float]
        /// Transmittance after the last blended splat, per pixel.
        public var finalT: [Float]
        /// Exclusive end into the splat list of the pixel's tile, per pixel.
        public var end: [Int32]
        /// Splat indices front to back, grouped by tile (tiles of the full image).
        public var splats: [UInt32]
        public var ranges: [Range<Int>]
        public var tilesX: Int
        public var background: SIMD3<Float>
    }

    // MARK: Projection

    /// Same math as Projection.project, without allocations.
    public static func project(_ cloud: GaussianCloud, camera: RenderCamera) -> [Projected] {
        var out = [Projected](repeating: Projected(visible: false, center: .zero, depth: 0, conic: .zero, radius: 0,
                                                   opacity: 0, color: .zero, colorActive: .zero), count: cloud.count)
        let v = camera.view
        let k = camera.intrinsics
        let limX = 1.3 * Float(k.width) * 0.5 / k.fx
        let limY = 1.3 * Float(k.height) * 0.5 / k.fy
        let camPos = camera.position
        for i in 0..<cloud.count {
            let p = cloud.position(i)
            let t = v.transform(p)
            let d = -t.z
            guard d > camera.near else { continue }
            let tx = min(max(t.x / d, -limX), limX) * d
            let ty = min(max(t.y / d, -limY), limY) * d
            // T = J W, rows of a 2x3 matrix.
            let j00 = k.fx / d, j02 = k.fx * tx / (d * d)
            let j11 = -k.fy / d, j12 = -k.fy * ty / (d * d)
            let w0 = SIMD3(v.c0.x, v.c1.x, v.c2.x), w1 = SIMD3(v.c0.y, v.c1.y, v.c2.y), w2 = SIMD3(v.c0.z, v.c1.z, v.c2.z)
            let t0 = j00 * w0 + j02 * w2
            let t1 = j11 * w1 + j12 * w2
            let sigma = covariance(cloud, i)
            let s0 = sigma.mul(t0), s1 = sigma.mul(t1)
            let a = dot3(t0, s0) + Projection.lowPass, b = dot3(t0, s1), c = dot3(t1, s1) + Projection.lowPass
            let det = a * c - b * b
            guard det > 0 else { continue }
            let mid = 0.5 * (a + c)
            let lambda = mid + max(0.1, mid * mid - det).squareRoot()
            let color = SphericalHarmonics.color(cloud: cloud, index: i, cameraPosition: camPos)
            out[i] = Projected(
                visible: true,
                center: SIMD2(k.fx * t.x / d + k.cx, -k.fy * t.y / d + k.cy),
                depth: d,
                conic: SIMD3(c / det, -b / det, a / det),
                radius: (3 * lambda.squareRoot()).rounded(.up),
                opacity: cloud.opacity(i),
                color: color,
                colorActive: SIMD3(color.x > 0 ? 1 : 0, color.y > 0 ? 1 : 0, color.z > 0 ? 1 : 0)
            )
        }
        return out
    }

    struct Sym3 {
        var xx, xy, xz, yy, yz, zz: Float
        func mul(_ v: SIMD3<Float>) -> SIMD3<Float> {
            SIMD3(xx * v.x + xy * v.y + xz * v.z, xy * v.x + yy * v.y + yz * v.z, xz * v.x + yz * v.y + zz * v.z)
        }
    }

    /// Rotation matrix rows (same as Projection.rotationMatrix).
    static func rotation(_ q: SIMD4<Float>) -> (SIMD3<Float>, SIMD3<Float>, SIMD3<Float>) {
        let x = q.x, y = q.y, z = q.z, w = q.w
        return (
            SIMD3(1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)),
            SIMD3(2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)),
            SIMD3(2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y))
        )
    }

    static func covariance(_ cloud: GaussianCloud, _ i: Int) -> Sym3 {
        // Projection.project uses the stored quaternion as is (gradients too);
        // the trainer renormalizes it after every step.
        let (r0, r1, r2) = rotation(cloud.rotation(i))
        let s = cloud.scale(i)
        let m0 = r0 * s, m1 = r1 * s, m2 = r2 * s // rows of M = R S
        return Sym3(xx: dot3(m0, m0), xy: dot3(m0, m1), xz: dot3(m0, m2), yy: dot3(m1, m1), yz: dot3(m1, m2), zz: dot3(m2, m2))
    }

    @inline(__always) static func dot3(_ a: SIMD3<Float>, _ b: SIMD3<Float>) -> Float { a.x * b.x + a.y * b.y + a.z * b.z }

    // MARK: Forward

    /// Tile lists for the tiles that overlap `patch` (tiles of the full image, so
    /// results match a full render).
    static func bin(_ projected: [Projected], camera: RenderCamera, patch: Patch) -> (splats: [UInt32], ranges: [Range<Int>], tilesX: Int) {
        let k = camera.intrinsics
        let s = Projection.tileSize
        let tilesX = (k.width + s - 1) / s, tilesY = (k.height + s - 1) / s
        let ptx0 = patch.x0 / s, pty0 = patch.y0 / s
        let ptx1 = (patch.x1 + s - 1) / s, pty1 = (patch.y1 + s - 1) / s
        var pairs: [(key: UInt64, splat: UInt32)] = []
        for (i, p) in projected.enumerated() where p.visible {
            let rect = Projection.tileRect(center: p.center, radius: p.radius, tilesX: tilesX, tilesY: tilesY)
            let x0 = max(rect.min.x, ptx0), x1 = min(rect.max.x, ptx1)
            let y0 = max(rect.min.y, pty0), y1 = min(rect.max.y, pty1)
            guard x0 < x1, y0 < y1 else { continue }
            for ty in y0..<y1 {
                for tx in x0..<x1 {
                    pairs.append((UInt64(ty * tilesX + tx) << 32 | UInt64(p.depth.bitPattern), UInt32(i)))
                }
            }
        }
        // Stable order: key, then splat index (as TileBins.build).
        pairs.sort { $0.key != $1.key ? $0.key < $1.key : $0.splat < $1.splat }
        var ranges = [Range<Int>](repeating: 0..<0, count: tilesX * tilesY)
        var start = 0
        while start < pairs.count {
            let tile = Int(pairs[start].key >> 32)
            var end = start + 1
            while end < pairs.count, Int(pairs[end].key >> 32) == tile { end += 1 }
            ranges[tile] = start..<end
            start = end
        }
        return (pairs.map(\.splat), ranges, tilesX)
    }

    public static func forward(_ projected: [Projected], camera: RenderCamera, patch: Patch,
                               background: SIMD3<Float> = .zero) -> Forward {
        let (splats, ranges, tilesX) = bin(projected, camera: camera, patch: patch)
        let n = patch.width * patch.height
        var image = [Float](repeating: 0, count: n * 3)
        var finalT = [Float](repeating: 1, count: n)
        var end = [Int32](repeating: 0, count: n)
        let s = Projection.tileSize
        for py in patch.y0..<patch.y1 {
            for px in patch.x0..<patch.x1 {
                let range = ranges[(py / s) * tilesX + px / s]
                let pixel = SIMD2<Float>(Float(px) + 0.5, Float(py) + 0.5)
                var transmittance: Float = 1
                var color = SIMD3<Float>.zero
                var last = range.lowerBound
                for k in range {
                    let p = projected[Int(splats[k])]
                    let d = pixel - p.center
                    let power = -0.5 * (p.conic.x * d.x * d.x + p.conic.z * d.y * d.y) - p.conic.y * d.x * d.y
                    guard power <= 0 else { continue }
                    let alpha = min(0.99, p.opacity * exp(power))
                    guard alpha >= 1 / 255 else { continue }
                    let next = transmittance * (1 - alpha)
                    if next < 0.0001 { break }
                    color += p.color * alpha * transmittance
                    transmittance = next
                    last = k + 1
                }
                color += background * transmittance
                let o = (py - patch.y0) * patch.width + (px - patch.x0)
                image[o * 3] = color.x
                image[o * 3 + 1] = color.y
                image[o * 3 + 2] = color.z
                finalT[o] = transmittance
                end[o] = Int32(last)
            }
        }
        return Forward(patch: patch, image: image, finalT: finalT, end: end, splats: splats, ranges: ranges,
                       tilesX: tilesX, background: background)
    }

    // MARK: Backward

    /// Gradients of the 2D quantities per splat, accumulated over pixels.
    public struct ScreenGradients: Sendable {
        public var center: [SIMD2<Float>]
        public var conic: [SIMD3<Float>]
        public var opacity: [Float]
        public var color: [SIMD3<Float>]
        public init(count: Int) {
            center = .init(repeating: .zero, count: count)
            conic = .init(repeating: .zero, count: count)
            opacity = .init(repeating: 0, count: count)
            color = .init(repeating: .zero, count: count)
        }
    }

    /// Back-to-front pass over each pixel (3DGS renderCUDA backward).
    /// `dLdImage` has the layout of `forward.image`.
    public static func backwardPixels(_ projected: [Projected], forward f: Forward, dLdImage: [Float],
                                      into g: inout ScreenGradients) {
        let patch = f.patch
        let s = Projection.tileSize
        for py in patch.y0..<patch.y1 {
            for px in patch.x0..<patch.x1 {
                let o = (py - patch.y0) * patch.width + (px - patch.x0)
                let dC = SIMD3(dLdImage[o * 3], dLdImage[o * 3 + 1], dLdImage[o * 3 + 2])
                if dC == .zero { continue }
                let range = f.ranges[(py / s) * f.tilesX + px / s]
                let pixel = SIMD2<Float>(Float(px) + 0.5, Float(py) + 0.5)
                var transmittance = f.finalT[o]
                // Light reaching the eye from behind the current splat.
                var behind = f.background * transmittance
                var k = Int(f.end[o]) - 1
                while k >= range.lowerBound {
                    let index = Int(f.splats[k])
                    let p = projected[index]
                    k -= 1
                    let d = pixel - p.center
                    let power = -0.5 * (p.conic.x * d.x * d.x + p.conic.z * d.y * d.y) - p.conic.y * d.x * d.y
                    guard power <= 0 else { continue }
                    let gaussian = exp(power)
                    let raw = p.opacity * gaussian
                    let alpha = min(0.99, raw)
                    guard alpha >= 1 / 255 else { continue }
                    transmittance /= (1 - alpha) // now T before this splat
                    let weight = alpha * transmittance
                    g.color[index] += dC * weight
                    // dC/dalpha = c T - behind / (1 - alpha)
                    let dAlpha = dot3(dC, p.color * transmittance - behind / (1 - alpha))
                    behind += p.color * weight
                    guard raw < 0.99 else { continue }
                    g.opacity[index] += dAlpha * gaussian
                    let dPower = dAlpha * alpha
                    g.conic[index] += dPower * SIMD3(-0.5 * d.x * d.x, -d.x * d.y, -0.5 * d.y * d.y)
                    // d power / d center = -d power / d delta
                    g.center[index] += dPower * SIMD2(p.conic.x * d.x + p.conic.y * d.y, p.conic.z * d.y + p.conic.y * d.x)
                }
            }
        }
    }

    /// Chain rule from screen quantities to the cloud's parameters. Returns
    /// the gradient of a camera correction applied in camera space,
    /// t' = (I + [omega]x) t + shift, at omega = 0, shift = 0 (T7).
    @discardableResult
    public static func backwardProjection(_ cloud: GaussianCloud, camera: RenderCamera, projected: [Projected],
                                          screen g: ScreenGradients, into out: inout CloudGradients)
        -> (rotation: SIMD3<Float>, translation: SIMD3<Float>) {
        var gOmega = SIMD3<Float>.zero, gShift = SIMD3<Float>.zero
        let v = camera.view
        let k = camera.intrinsics
        let limX = 1.3 * Float(k.width) * 0.5 / k.fx
        let limY = 1.3 * Float(k.height) * 0.5 / k.fy
        let w0 = SIMD3(v.c0.x, v.c1.x, v.c2.x), w1 = SIMD3(v.c0.y, v.c1.y, v.c2.y), w2 = SIMD3(v.c0.z, v.c1.z, v.c2.z)
        for i in 0..<cloud.count where projected[i].visible {
            let gCenter = g.center[i], gConic = g.conic[i], gOpacity = g.opacity[i], gColor = g.color[i]
            if gCenter == .zero && gConic == .zero && gOpacity == 0 && gColor == .zero { continue }
            let p = projected[i]

            // Color: SH band 0, zero where the output was clamped.
            let gDC = gColor * p.colorActive * GaussianCloud.shC0
            out.shDC[i * 3] += gDC.x; out.shDC[i * 3 + 1] += gDC.y; out.shDC[i * 3 + 2] += gDC.z

            // Opacity = sigmoid(logit).
            out.logitOpacities[i] += gOpacity * p.opacity * (1 - p.opacity)

            // Recompute the projection terms.
            let t = v.transform(cloud.position(i))
            let d = -t.z
            let rx = t.x / d, ry = t.y / d
            let clampX = rx < -limX || rx > limX, clampY = ry < -limY || ry > limY
            let tx = min(max(rx, -limX), limX) * d
            let ty = min(max(ry, -limY), limY) * d
            let j00 = k.fx / d, j02 = k.fx * tx / (d * d)
            let j11 = -k.fy / d, j12 = -k.fy * ty / (d * d)
            let t0 = j00 * w0 + j02 * w2
            let t1 = j11 * w1 + j12 * w2
            let sigma = covariance(cloud, i)
            let s0 = sigma.mul(t0), s1 = sigma.mul(t1)
            let a = dot3(t0, s0) + Projection.lowPass, b = dot3(t0, s1), c = dot3(t1, s1) + Projection.lowPass
            let det = a * c - b * b

            // Conic (A, B, C) = (c, -b, a) / det; dL/dSigma2 = -Q G Q with G symmetric.
            let qa = c / det, qb = -b / det, qc = a / det
            let ga = gConic.x, gb = 0.5 * gConic.y, gc = gConic.z
            // M = G Q, then -Q M
            let m00 = ga * qa + gb * qb, m01 = ga * qb + gb * qc
            let m10 = gb * qa + gc * qb, m11 = gb * qb + gc * qc
            let dA = -(qa * m00 + qb * m10)
            let dB = -(qa * m01 + qb * m11) // off-diagonal entry of the symmetric gradient
            let dC = -(qb * m01 + qc * m11)
            // Sigma2 = T Sigma T^T: dL/dT = 2 G2 T Sigma, G2 = [[dA, dB], [dB, dC]].
            let gT0 = 2 * (dA * s0 + dB * s1)
            let gT1 = 2 * (dB * s0 + dC * s1)
            // dL/dSigma = T^T G2 T.
            var gSigma = Sym3(xx: 0, xy: 0, xz: 0, yy: 0, yz: 0, zz: 0)
            func outer(_ u: SIMD3<Float>, _ w: SIMD3<Float>, _ f: Float) {
                gSigma.xx += f * u.x * w.x
                gSigma.yy += f * u.y * w.y
                gSigma.zz += f * u.z * w.z
                gSigma.xy += f * 0.5 * (u.x * w.y + u.y * w.x)
                gSigma.xz += f * 0.5 * (u.x * w.z + u.z * w.x)
                gSigma.yz += f * 0.5 * (u.y * w.z + u.z * w.y)
            }
            outer(t0, t0, dA)
            outer(t0, t1, 2 * dB)
            outer(t1, t1, dC)

            // T rows: t0 = j00 w0 + j02 w2, t1 = j11 w1 + j12 w2.
            let gj00 = dot3(gT0, w0), gj02 = dot3(gT0, w2)
            let gj11 = dot3(gT1, w1), gj12 = dot3(gT1, w2)
            var gt = SIMD3<Float>.zero // dL/d camera point (x, y, z)
            var gd: Float = 0 // dL/d depth (d = -z)
            gd += gj00 * (-k.fx / (d * d)) + gj11 * (k.fy / (d * d))
            gd += gj02 * (-2 * k.fx * tx / (d * d * d)) + gj12 * (2 * k.fy * ty / (d * d * d))
            let gtx = gj02 * k.fx / (d * d), gty = gj12 * (-k.fy) / (d * d)
            if clampX { gd += gtx * (rx < 0 ? -limX : limX) } else { gt.x += gtx }
            if clampY { gd += gty * (ry < 0 ? -limY : limY) } else { gt.y += gty }
            // Center: u = fx x / d + cx, v = -fy y / d + cy.
            gt.x += gCenter.x * k.fx / d
            gt.y += gCenter.y * (-k.fy) / d
            gd += gCenter.x * (-k.fx * t.x / (d * d)) + gCenter.y * (k.fy * t.y / (d * d))
            gt.z -= gd
            // Camera correction: point term t x dL/dt, and the rotation of W
            // in the covariance (rows w0, w1, w2 of W).
            gShift += gt
            gOmega += SIMD3(t.y * gt.z - t.z * gt.y, t.z * gt.x - t.x * gt.z, t.x * gt.y - t.y * gt.x)
            let gw0 = j00 * gT0, gw1 = j11 * gT1, gw2 = j02 * gT0 + j12 * gT1
            // M_rs = g_r . w_s; dL/domega = (M21 - M12, M02 - M20, M10 - M01).
            gOmega += SIMD3(dot3(gw2, w1) - dot3(gw1, w2), dot3(gw0, w2) - dot3(gw2, w0), dot3(gw1, w0) - dot3(gw0, w1))
            // World position: t = W p + c, dL/dp = W^T dL/dt.
            let gp = w0 * gt.x + w1 * gt.y + w2 * gt.z
            out.positions[i * 3] += gp.x; out.positions[i * 3 + 1] += gp.y; out.positions[i * 3 + 2] += gp.z

            // Sigma = M M^T, M = R S: dL/dM = 2 gSigma M.
            let q = cloud.rotation(i)
            let (r0, r1, r2) = rotation(q)
            let sc = cloud.scale(i)
            let mr0 = r0 * sc, mr1 = r1 * sc, mr2 = r2 * sc
            // Columns of M as vectors per row: row r of dL/dM = 2 * sum_k gSigma[r][k] * row k of M.
            let gs0 = SIMD3(gSigma.xx, gSigma.xy, gSigma.xz), gs1 = SIMD3(gSigma.xy, gSigma.yy, gSigma.yz), gs2 = SIMD3(gSigma.xz, gSigma.yz, gSigma.zz)
            let gm0 = 2 * (gs0.x * mr0 + gs0.y * mr1 + gs0.z * mr2)
            let gm1 = 2 * (gs1.x * mr0 + gs1.y * mr1 + gs1.z * mr2)
            let gm2 = 2 * (gs2.x * mr0 + gs2.y * mr1 + gs2.z * mr2)
            // dL/ds_j = sum_r dL/dM[r][j] R[r][j]; log scale: times s_j.
            let gScale = (gm0 * r0 + gm1 * r1 + gm2 * r2) * sc
            out.logScales[i * 3] += gScale.x; out.logScales[i * 3 + 1] += gScale.y; out.logScales[i * 3 + 2] += gScale.z
            // dL/dR[r][j] = dL/dM[r][j] s_j.
            let g0 = gm0 * sc, g1 = gm1 * sc, g2 = gm2 * sc
            let x = q.x, y = q.y, z = q.z, w = q.w
            var gq = SIMD4<Float>.zero
            gq.x = 2 * (y * g0.y + z * g0.z + y * g1.x - 2 * x * g1.y - w * g1.z + z * g2.x + w * g2.y - 2 * x * g2.z)
            gq.y = 2 * (-2 * y * g0.x + x * g0.y + w * g0.z + x * g1.x + z * g1.z - w * g2.x + z * g2.y - 2 * y * g2.z)
            gq.z = 2 * (-2 * z * g0.x - w * g0.y + x * g0.z + w * g1.x - 2 * z * g1.y + y * g1.z + x * g2.x + y * g2.y)
            gq.w = 2 * (-z * g0.y + y * g0.z + z * g1.x - x * g1.z - y * g2.x + x * g2.y)
            out.rotations[i * 4] += gq.x; out.rotations[i * 4 + 1] += gq.y
            out.rotations[i * 4 + 2] += gq.z; out.rotations[i * 4 + 3] += gq.w
        }
        return (gOmega, gShift)
    }
}
