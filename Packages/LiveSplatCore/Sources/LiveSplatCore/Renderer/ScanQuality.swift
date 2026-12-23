// "Scan quality" view (E72): how far the finished model is from the photos,
// per splat, and which places hardly any photo shows.
//
// Measured on held-out photos of two rooms: the number of photos or the angle
// between them says little about the error at a place (rank correlation within
// +-0.2). The difference in drawing on the training photos predicts it (0.72
// and 0.78): the worst fifth is 4 to 6 times as far off as the best.
//
// Platform independent; the caller supplies the renderer.

import Foundation

public struct ScanQuality: Sendable {
    public struct Parameters: Sendable {
        /// Photos compared with the model, evenly spread over the scan.
        public var photos = 48
        public var width = 480
        /// Keyframes looked at to count how often a place was photographed.
        public var maxFrames = 240
        /// Fewer photos than this: "hardly photographed", no judgement.
        public var minViews = 3
        /// Half size of the window the difference is averaged over (pixels).
        public var window = 5
        /// Motion blur (pixels at 960 px width) at which a photo counts half.
        public var blurHalf: Float = 4
        /// How much a mere difference in brightness counts (sun, exposure).
        public var light: Float = 0.2
        /// Contrast of the photo (mean deviation from its surroundings) at
        /// which the same difference counts half: fine needles that are drawn
        /// a little off are sharp, a wall with the same difference is not.
        public var structure: Float = 0.04
        public init() {}
    }

    /// Mean difference to the photos per splat (0...1), -1 where hardly any photo shows it.
    public let difference: [Float]
    /// Shares of the visible surface (sum 1).
    public let good: Float, medium: Float, weak: Float, unseen: Float

    public static let unseenColor = SIMD3<Float>(0.55, 0.30, 0.85)

    public typealias Render = (RenderCamera) throws -> ColorImage

    /// nil if `progress` returned false.
    public init?(cloud: GaussianCloud, scan: ScanReconstructor, frames: [ScanFrameInfo], parameters p: Parameters = .init(),
                 render: Render, progress: (Double) -> Bool = { _ in true }) throws {
        let step = max(1, (frames.count + p.maxFrames - 1) / max(1, p.maxFrames))
        let used = stride(from: 0, to: frames.count, by: step).map { frames[$0] }
        let every = max(1, Double(used.count) / Double(max(1, p.photos)))
        let compared = Set((0..<min(p.photos, used.count)).map { min(used.count - 1, Int((Double($0) + 0.5) * every)) })
        let count = cloud.count, positions = cloud.positions
        let part = 16_384, parts = (count + part - 1) / part
        var views = [UInt16](repeating: 0, count: count), sum = [Float](repeating: 0, count: count), weight = sum

        for (n, frame) in used.enumerated() {
            guard progress(Double(n) / Double(used.count)) else { return nil }
            let depth = frame.depthPath == nil ? nil : try scan.depth(frame, maxDepth: 5).0
            let map = compared.contains(n) ? try Self.differences(frame, scan: scan, parameters: p, render: render) : nil
            let k = frame.intrinsics, view = frame.cameraToWorld.inverse
            let blur = frame.blurAt960 / p.blurHalf, w = 1 / (1 + blur * blur)
            // Per splat: not visible -2, visible without comparison -1, else the difference.
            let found = parallelMap(parts) { chunk -> [Float] in
                (chunk * part..<min(count, (chunk + 1) * part)).map { i in
                    let q = view.transform(SIMD3(positions[i * 3], positions[i * 3 + 1], positions[i * 3 + 2])), d = -q.z
                    guard d > 0.05 else { return -2 }
                    let u = (k.fx * q.x / d + k.cx) / Float(k.width), v = (k.cy - k.fy * q.y / d) / Float(k.height)
                    guard u >= 0, v >= 0, u < 1, v < 1 else { return -2 }
                    if let depth {
                        let z = depth[Int(u * Float(depth.width)), Int(v * Float(depth.height))]
                        if z > 0, abs(z - d) > 0.05 + 0.04 * z { return -2 }
                    }
                    guard let map else { return -1 }
                    return map.values[Int(v * Float(map.height)) * map.width + Int(u * Float(map.width))]
                }
            }
            var i = 0
            for chunk in found {
                for f in chunk {
                    if f > -2 { views[i] += 1 }
                    if f >= 0 {
                        sum[i] += w * f
                        weight[i] += w
                    }
                    i += 1
                }
            }
        }
        var difference = [Float](repeating: -1, count: count), area = SIMD4<Float>.zero
        let stops = HeatScale.quality.stops, limits = ((stops[0].value + stops[1].value) / 2, (stops[1].value + stops[2].value) / 2)
        for i in 0..<count {
            if Int(views[i]) >= p.minViews, weight[i] > 0 { difference[i] = sum[i] / weight[i] }
            let d = difference[i], a = cloud.opacity(i) * SceneAlignment.normalAndArea(cloud, i).1
            guard a.isFinite else { continue }
            area[d < 0 ? 3 : d < limits.0 ? 0 : d < limits.1 ? 1 : 2] += a
        }
        area /= max(area.sum(), 1e-9)
        self.difference = difference
        (good, medium, weak, unseen) = (area[0], area[1], area[2], area[3])
    }

    private struct Map: Sendable {
        var width: Int, height: Int
        var values: [Float]
    }

    /// Smoothed difference between a photo and the model from the same place;
    /// -1 on people. Brightness counts little: moving sunlight and exposure
    /// say nothing about the scan.
    private static func differences(_ frame: ScanFrameInfo, scan: ScanReconstructor, parameters p: Parameters, render: Render) throws -> Map {
        let photo = try scan.image(frame, width: p.width), w = photo.width, h = photo.height
        let mask = try scan.mask(frame)
        func hidden(_ x: Int, _ y: Int) -> Bool {
            guard let mask else { return false }
            return mask.hidden[y * mask.height / h * mask.width + x * mask.width / w]
        }
        let model = try render(frame.camera(width: w, height: h)).exposed(like: photo, ignoring: hidden)
        // Light first: the mean of model and photo around each pixel.
        var both = [SIMD4<Float>](repeating: .zero, count: w * h) // model, photo (luma), weight
        for y in 0..<h {
            for x in 0..<w where !hidden(x, y) {
                let m = model[x, y], t = photo[x, y]
                both[y * w + x] = SIMD4(0.299 * m.x + 0.587 * m.y + 0.114 * m.z, 0.299 * t.x + 0.587 * t.y + 0.114 * t.z, 1, 0)
            }
        }
        let light = boxMean(both, width: w, height: h, half: p.window)
        // Then the drawing: what differs beyond the light.
        for i in both.indices where both[i].z > 0 {
            let shift = light[i].x - light[i].y
            both[i].x = abs(both[i].x - both[i].y - shift) + p.light * abs(shift)
            both[i].y = abs(both[i].y - light[i].y)
        }
        let mean = boxMean(both, width: w, height: h, half: p.window)
        return Map(width: w, height: h, values: both.indices.map { both[$0].z > 0 ? mean[$0].x / (1 + mean[$0].y / p.structure) : -1 })
    }

    /// Weighted mean (weight in z) over a square window, by summed-area table.
    private static func boxMean(_ v: [SIMD4<Float>], width w: Int, height h: Int, half: Int) -> [SIMD4<Float>] {
        var table = [SIMD4<Double>](repeating: .zero, count: (w + 1) * (h + 1))
        for y in 0..<h {
            var row = SIMD4<Double>.zero
            for x in 0..<w {
                row += SIMD4<Double>(v[y * w + x])
                table[(y + 1) * (w + 1) + x + 1] = table[y * (w + 1) + x + 1] + row
            }
        }
        var out = v
        for y in 0..<h {
            let above = max(0, y - half) * (w + 1), below = min(h, y + half + 1) * (w + 1)
            for x in 0..<w {
                let left = max(0, x - half), right = min(w, x + half + 1)
                var sum = table[below + right] - table[above + right]
                sum -= table[below + left] - table[above + left]
                out[y * w + x] = SIMD4<Float>(sum / max(1, sum.z))
            }
        }
        return out
    }

    /// The model in the colors of the map. Some of its own brightness stays,
    /// so that things remain recognizable.
    public func painted(_ cloud: GaussianCloud) -> GaussianCloud {
        precondition(cloud.count == difference.count)
        var out = cloud
        out.shDegree = 0
        out.shRest = []
        for i in 0..<cloud.count {
            let dc = SIMD3(cloud.shDC[i * 3], cloud.shDC[i * 3 + 1], cloud.shDC[i * 3 + 2]) * GaussianCloud.shC0 + 0.5
            let luma = min(max(0.299 * dc.x + 0.587 * dc.y + 0.114 * dc.z, 0), 1)
            let heat = difference[i] < 0 ? Self.unseenColor : HeatScale.quality.color(difference[i])
            let color = (heat * (0.45 + 0.65 * luma) - 0.5) / GaussianCloud.shC0
            for c in 0..<3 { out.shDC[i * 3 + c] = color[c] }
        }
        return out
    }
}
