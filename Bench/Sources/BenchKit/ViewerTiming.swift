// Reference times of the viewer's CPU path (M2): file loading, projection,
// radix sort. They are the baseline the Metal renderer has to beat; the
// GPU numbers come from the frame time display on the device.

import Foundation
import LiveSplatCore

public struct ViewerTiming: Sendable {
    public struct Row: Sendable {
        public var step: String
        public var milliseconds: Double
    }

    public var splats: Int
    public var shDegree: Int
    public var source: String
    public var rows: [Row]

    /// Deterministic random cloud in a 4 m box, typical splat sizes.
    public static func syntheticCloud(count: Int, shDegree: Int = 3, seed: UInt64 = 1) -> GaussianCloud {
        var state = seed
        func next() -> Float {
            state &+= 0x9E37_79B9_7F4A_7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            return Float((z ^ (z >> 31)) >> 40) / Float(1 << 24)
        }
        var cloud = GaussianCloud(count: count, shDegree: shDegree)
        for i in 0..<count {
            for a in 0..<3 {
                cloud.positions[i * 3 + a] = next() * 4 - 2
                cloud.logScales[i * 3 + a] = log(0.003 + next() * 0.03)
                cloud.shDC[i * 3 + a] = next() * 2 - 1
            }
            var q = SIMD4<Float>(next() - 0.5, next() - 0.5, next() - 0.5, next() - 0.5)
            q /= max(1e-6, (q * q).sum().squareRoot())
            for a in 0..<4 { cloud.rotations[i * 4 + a] = q[a] }
            cloud.logitOpacities[i] = next() * 6 - 3
        }
        for k in cloud.shRest.indices { cloud.shRest[k] = (next() - 0.5) * 0.2 }
        return cloud
    }

    static func time<T>(_ repeats: Int, _ body: () throws -> T) rethrows -> (Double, T) {
        var best = Double.infinity
        var result: T?
        for _ in 0..<max(1, repeats) {
            let start = ContinuousClock.now
            result = try body()
            let d = start.duration(to: .now)
            best = min(best, Double(d.components.seconds) * 1000 + Double(d.components.attoseconds) / 1e15)
        }
        return (best, result!)
    }

    /// Runs the steps; `file` replaces the synthetic cloud (load time is then
    /// measured on that file). Times are the best of `repeats` runs.
    public static func measure(splats: Int, file: URL? = nil, width: Int = 1920, height: Int = 1440, repeats: Int = 3) throws -> ViewerTiming {
        var rows: [Row] = []
        let cloud: GaussianCloud
        let source: String
        if let file {
            let (ms, loaded) = try time(repeats) { try SplatFile.load(contentsOf: file) }
            rows.append(Row(step: "Laden \(file.lastPathComponent)", milliseconds: ms))
            cloud = loaded
            source = file.lastPathComponent
        } else {
            cloud = syntheticCloud(count: splats)
            source = "synthetisch"
            let (writeMs, data) = time(repeats) { GaussianPLY.write(cloud) }
            rows.append(Row(step: "PLY schreiben (\(data.count / 1_048_576) MB)", milliseconds: writeMs))
            let (readMs, _) = try time(repeats) { try GaussianPLY.read(data) }
            rows.append(Row(step: "PLY lesen", milliseconds: readMs))
        }

        let camera = OrbitCamera.framing(cloud).renderCamera(width: width, height: height)
        let (projectMs, projected) = time(repeats) { CPURasterizer.project(cloud, camera: camera) }
        rows.append(Row(step: "Projektion + SH (CPU, \(width)×\(height))", milliseconds: projectMs))

        let depths = projected.map { $0?.depth ?? 0 }
        let keys = depths.map(RadixSort.backToFrontKey)
        let indices = (0..<UInt32(cloud.count)).map { $0 }
        let (radixMs, sorted) = time(repeats) { RadixSort.sort(keys: keys, values: indices) }
        rows.append(Row(step: "Radix-Sort Referenz (4 × 8 Bit, CPU)", milliseconds: radixMs))
        let (stdMs, _) = time(repeats) { indices.sorted { keys[Int($0)] < keys[Int($1)] } }
        rows.append(Row(step: "Swift sort zum Vergleich", milliseconds: stdMs))
        precondition(zip(sorted.0, sorted.0.dropFirst()).allSatisfy { $0 <= $1 })

        let (binMs, bins) = time(repeats) { TileBins.build(projected, width: width, height: height) }
        rows.append(Row(step: "Kachelzuordnung 16×16 (\(bins.splats.count) Paare)", milliseconds: binMs))
        return ViewerTiming(splats: cloud.count, shDegree: cloud.shDegree, source: source, rows: rows)
    }

    public func markdown(platform: String) -> String {
        var lines = [
            "Viewer-CPU-Referenz: \(splats) Splats (SH-Grad \(shDegree), \(source)), \(platform), bestes von 3",
            "",
            "| Schritt | ms |",
            "| --- | ---: |",
        ]
        for row in rows { lines.append("| \(row.step) | \(String(format: "%.1f", row.milliseconds)) |") }
        return lines.joined(separator: "\n")
    }
}
