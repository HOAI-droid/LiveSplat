// Checks whether the ARKit poses of a scan agree with its LiDAR depth: the
// depth of one keyframe is moved into another keyframe with both poses and
// compared with the depth measured there. Consecutive pairs reveal jumps
// (relocalization), revisits after a walk reveal drift that ARKit corrected
// later without updating the poses already stored.

import Foundation
import LiveSplatCore

public enum PoseConsistency {
    public struct Pair: Sendable {
        public var from: Int
        public var to: Int
        /// Median absolute depth difference in meters over the overlap.
        public var median: Float
        public var samples: Int
        public var revisit: Bool
    }

    public struct Report: Sendable {
        public var consecutive: [Pair]
        public var revisits: [Pair]

        public func markdown(worst: Int = 5) -> String {
            func cm(_ m: Float) -> String { String(format: "%.1f cm", m * 100) }
            func median(_ a: [Float]) -> Float { a.isEmpty ? 0 : a.sorted()[a.count / 2] }
            var text = "| Posen-Prüfung | Wert |\n| --- | ---: |\n"
            let c = consecutive.map(\.median), r = revisits.map(\.median)
            text += "| Nachbar-Keyframes: Median / Max | \(cm(median(c))) / \(cm(c.max() ?? 0)) |\n"
            text += "| Nachbarpaare über 3 cm | \(c.filter { $0 > 0.03 }.count) von \(c.count) |\n"
            text += "| Wiederbesuche (\(r.count) Paare): Median / Max | \(cm(median(r))) / \(cm(r.max() ?? 0)) |\n"
            text += "| Wiederbesuche über 3 cm | \(r.filter { $0 > 0.03 }.count) von \(r.count) |\n"
            let bad = (consecutive + revisits).sorted { $0.median > $1.median }.prefix(worst)
            if !bad.isEmpty {
                text += "\nGrößte Abweichungen (Keyframe → Keyframe):\n"
                for p in bad {
                    text += "- \(p.from) → \(p.to)\(p.revisit ? " (Wiederbesuch)" : ""): \(cm(p.median)), \(p.samples) Punkte\n"
                }
            }
            return text
        }
    }

    /// `revisitAfter`: least index gap for a revisit pair; pairs need camera
    /// centers within `revisitDistance` m and view directions within
    /// `revisitAngle` degrees. At most `maxRevisits` pairs, the closest ones.
    public static func check(_ frames: [InstantBench.Frame], revisitAfter: Int = 15, revisitDistance: Float = 0.5,
                             revisitAngle: Float = 25, maxRevisits: Int = 60) -> Report {
        var consecutive: [Pair] = []
        for i in frames.indices.dropFirst() {
            if let p = compare(frames, i, i - 1, revisit: false) { consecutive.append(p) }
        }
        var candidates: [(Int, Int, Float)] = []
        let cosLimit = cos(revisitAngle * .pi / 180)
        for i in frames.indices {
            for j in 0..<max(0, i - revisitAfter + 1) {
                let a = frames[i].pose, b = frames[j].pose
                let d = a.translation - b.translation
                let distance = (d * d).sum().squareRoot()
                let fa = -SIMD3(a.c2.x, a.c2.y, a.c2.z), fb = -SIMD3(b.c2.x, b.c2.y, b.c2.z)
                if distance < revisitDistance && (fa * fb).sum() > cosLimit { candidates.append((i, j, distance)) }
            }
        }
        candidates.sort { $0.2 < $1.2 }
        var revisits: [Pair] = []
        for (i, j, _) in candidates.prefix(maxRevisits) {
            if let p = compare(frames, i, j, revisit: true) { revisits.append(p) }
        }
        return Report(consecutive: consecutive, revisits: revisits)
    }

    /// Depth of frame `a` (high confidence only, every 4th pixel) seen from
    /// frame `b`; nil with fewer than 200 overlapping samples.
    static func compare(_ frames: [InstantBench.Frame], _ a: Int, _ b: Int, revisit: Bool) -> Pair? {
        let fa = frames[a], fb = frames[b]
        let da = fa.depth, db = fb.depth
        let ka = fa.intrinsics.scaled(toWidth: da.width, height: da.height)
        let kb = fb.intrinsics.scaled(toWidth: db.width, height: db.height)
        let toB = fb.pose.inverse * fa.pose
        func confident(_ c: ConfidenceMap?, _ i: Int) -> Bool { c.map { $0.values[i] >= 2 } ?? true }
        var residuals: [Float] = []
        for y in stride(from: 2, to: da.height, by: 4) {
            for x in stride(from: 2, to: da.width, by: 4) {
                let i = y * da.width + x
                let d = da.meters[i]
                guard d > 0.1, d < 5, confident(fa.confidence, i) else { continue }
                let p = toB.transform(ka.unproject(u: Float(x) + 0.5, v: Float(y) + 0.5, depth: d))
                guard let uv = kb.project(p) else { continue }
                let u = Int(uv.x), v = Int(uv.y)
                guard u >= 0, v >= 0, u < db.width, v < db.height else { continue }
                let j = v * db.width + u
                let measured = db.meters[j]
                guard measured > 0.1, confident(fb.confidence, j) else { continue }
                residuals.append(abs(-p.z - measured))
            }
        }
        guard residuals.count >= 200 else { return nil }
        residuals.sort()
        return Pair(from: a, to: b, median: residuals[residuals.count / 2], samples: residuals.count, revisit: revisit)
    }
}
