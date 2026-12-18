import Foundation
import Testing
@testable import LiveSplatCore

/// Intermediate results of one GPU render (MetalSplatTrainer.stages), compared
/// with the CPU reference stage by stage; `compare` returns readable issues.
struct RenderStages {
    var records: [Float]      // 16 per splat
    var counts: [UInt32]      // tiles per splat inside the patch
    var offsets: [UInt32]     // exclusive scan of counts
    var splats: [UInt32]      // sorted by (tile, depth)
    var tileKeys: [UInt32]
    var ranges: [UInt32]      // start, end per tile
    var finalT: [Float]
    var image: [Float]

    /// The same stages computed on the CPU (the expected values).
    static func reference(cloud: GaussianCloud, camera: RenderCamera, patch: DifferentiableRasterizer.Patch) -> RenderStages {
        let projected = DifferentiableRasterizer.project(cloud, camera: camera)
        let forward = DifferentiableRasterizer.forward(projected, camera: camera, patch: patch)
        var records = [Float](repeating: 0, count: projected.count * 16)
        for (i, p) in projected.enumerated() where p.visible {
            let values: [Float] = [p.center.x, p.center.y, p.depth, p.radius, p.conic.x, p.conic.y, p.conic.z, p.opacity,
                                   p.color.x, p.color.y, p.color.z, p.colorActive.x, p.colorActive.y, p.colorActive.z, 1, 0]
            for k in 0..<16 { records[i * 16 + k] = values[k] }
        }
        let counts = tileCounts(projected, camera: camera, patch: patch)
        var offsets: [UInt32] = []
        var running: UInt32 = 0
        for c in counts { offsets.append(running); running += c }
        var tileKeys = [UInt32](repeating: 0, count: forward.splats.count)
        var ranges = [UInt32](repeating: 0, count: forward.ranges.count * 2)
        for (t, r) in forward.ranges.enumerated() where !r.isEmpty {
            for k in r { tileKeys[k] = UInt32(t) }
            ranges[t * 2] = UInt32(r.lowerBound)
            ranges[t * 2 + 1] = UInt32(r.upperBound)
        }
        return RenderStages(records: records, counts: counts, offsets: offsets, splats: forward.splats, tileKeys: tileKeys,
                            ranges: ranges, finalT: forward.finalT, image: forward.image)
    }

    static func tileCounts(_ projected: [DifferentiableRasterizer.Projected], camera: RenderCamera,
                           patch: DifferentiableRasterizer.Patch) -> [UInt32] {
        let s = Projection.tileSize, k = camera.intrinsics
        let tilesX = (k.width + s - 1) / s, tilesY = (k.height + s - 1) / s
        return projected.map { p in
            guard p.visible else { return 0 }
            let rect = Projection.tileRect(center: p.center, radius: p.radius, tilesX: tilesX, tilesY: tilesY)
            let x0 = max(rect.min.x, patch.x0 / s), x1 = min(rect.max.x, (patch.x1 + s - 1) / s)
            let y0 = max(rect.min.y, patch.y0 / s), y1 = min(rect.max.y, (patch.y1 + s - 1) / s)
            return x0 < x1 && y0 < y1 ? UInt32((x1 - x0) * (y1 - y0)) : 0
        }
    }

    static func compare(_ gpu: RenderStages, cloud: GaussianCloud, camera: RenderCamera,
                        patch: DifferentiableRasterizer.Patch) -> [String] {
        let cpu = reference(cloud: cloud, camera: camera, patch: patch)
        var issues: [String] = []
        let names = ["center x", "center y", "depth", "radius", "conic a", "conic b", "conic c", "opacity",
                     "red", "green", "blue", "red active", "green active", "blue active", "visible"]

        // 1. Projection.
        var projection: [String] = []
        for i in 0..<(cpu.records.count / 16) {
            for k in 0..<15 {
                let a = gpu.records[i * 16 + k], b = cpu.records[i * 16 + k]
                if abs(a - b) > 1e-3 * max(1, abs(b)) { projection.append("splat \(i) \(names[k]): gpu \(a) cpu \(b)") }
            }
        }
        if !projection.isEmpty { issues.append("1 projection: \(projection.count) values differ, first \(projection.prefix(6))") }

        // 2. Tile counts, exclusive scan.
        let counts = cpu.counts.indices.filter { gpu.counts[$0] != cpu.counts[$0] }
        if !counts.isEmpty {
            issues.append("2 tile counts differ for \(counts.count) splats, first " + counts.prefix(5).map { "\($0): gpu \(gpu.counts[$0]) cpu \(cpu.counts[$0])" }.joined(separator: ", "))
        }
        var running: UInt32 = 0
        var scan = 0
        for i in gpu.counts.indices {
            if gpu.offsets[i] != running { scan += 1 }
            running &+= gpu.counts[i]
        }
        if scan > 0 { issues.append("3 exclusive scan wrong at \(scan) of \(gpu.counts.count) entries; offsets \(gpu.offsets.prefix(8)) counts \(gpu.counts.prefix(8))") }

        // 3. Sorted pairs and ranges.
        if gpu.splats.count != cpu.splats.count { issues.append("4 pairs: gpu \(gpu.splats.count) cpu \(cpu.splats.count)") }
        if !zip(gpu.tileKeys, gpu.tileKeys.dropFirst()).allSatisfy({ $0 <= $1 }) {
            issues.append("5 tile keys not sorted, first 16: \(gpu.tileKeys.prefix(16))")
        }
        let order = zip(gpu.splats, cpu.splats).enumerated().filter { $0.element.0 != $0.element.1 }.map(\.offset)
        if let first = order.first {
            issues.append("6 splat order differs at \(order.count) of \(cpu.splats.count) pairs, first at \(first): gpu \(gpu.splats[max(0, first - 2)..<min(gpu.splats.count, first + 6)]) cpu \(cpu.splats[max(0, first - 2)..<min(cpu.splats.count, first + 6)])")
        }
        var ranges: [String] = []
        for t in 0..<(cpu.ranges.count / 2) where cpu.ranges[t * 2 + 1] > 0 || gpu.ranges[t * 2 + 1] > 0 {
            if gpu.ranges[t * 2] != cpu.ranges[t * 2] || gpu.ranges[t * 2 + 1] != cpu.ranges[t * 2 + 1] {
                ranges.append("tile \(t): gpu \(gpu.ranges[t * 2])..<\(gpu.ranges[t * 2 + 1]) cpu \(cpu.ranges[t * 2])..<\(cpu.ranges[t * 2 + 1])")
            }
        }
        if !ranges.isEmpty { issues.append("7 ranges: \(ranges.count) tiles differ, first \(ranges.prefix(4))") }

        // 4. Image and transmittance.
        let pixels = cpu.image.count / 3
        let transmittance = (0..<pixels).filter { abs(gpu.finalT[$0] - cpu.finalT[$0]) > 1e-4 }.count
        let wrong = (0..<pixels).filter { o in (0..<3).contains { abs(gpu.image[o * 3 + $0] - cpu.image[o * 3 + $0]) > 1e-3 } }
        if let o = wrong.first {
            issues.append("8 image differs at \(wrong.count) of \(pixels) pixels (transmittance at \(transmittance)); first pixel (\(o % patch.width + patch.x0), \(o / patch.width + patch.y0)): gpu \(Array(gpu.image[(o * 3)..<(o * 3 + 3)])) T \(gpu.finalT[o]), cpu \(Array(cpu.image[(o * 3)..<(o * 3 + 3)])) T \(cpu.finalT[o])")
        }
        return issues
    }
}

@Suite struct RenderStagesTests {
    /// The checker itself: the CPU reference against itself has no issues,
    /// and a swapped pair is reported.
    @Test func cpuAgainstItself() {
        var cloud = randomCloud(300, degree: 0, seed: 21)
        for i in 0..<cloud.count {
            cloud.positions[i * 3 + 2] *= 0.3
            cloud.logitOpacities[i] = min(cloud.logitOpacities[i], 2)
        }
        SplatTrainer.normalizeRotations(&cloud)
        let k = CameraIntrinsics(fx: 50, fy: 50, cx: 40, cy: 30, width: 80, height: 60)
        let camera = RenderCamera(pose: Pose.lookAt(eye: [0, 0.3, 9], target: .zero), intrinsics: k)
        let patch = DifferentiableRasterizer.Patch(x0: 5, y0: 9, x1: 70, y1: 47)
        var stages = RenderStages.reference(cloud: cloud, camera: camera, patch: patch)
        #expect(RenderStages.compare(stages, cloud: cloud, camera: camera, patch: patch).isEmpty)
        #expect(stages.splats.count > 10)
        stages.splats.swapAt(3, 7)
        let issues = RenderStages.compare(stages, cloud: cloud, camera: camera, patch: patch)
        #expect(issues.count == 1 && issues[0].hasPrefix("6 splat order"), "\(issues)")
    }
}
