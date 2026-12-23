// How far lengths measured in a finished model are off, against a laser scan
// of the same room (E82). For every photo with laser depth: taps on random
// pixels, the same pixels in the laser depth, and the distances between pairs.

import Foundation
import LiveSplatCore

public enum ToleranceBench {
    public struct Tap: Sendable {
        public var frame: Int
        public var hit: SplatHit
        /// Point of the laser scan and of the model, camera space of the photo.
        public var truth: SIMD3<Float>
        public var found: SIMD3<Float>
        /// Laser depth hardly changes around the pixel: no edge.
        public var flat: Bool
    }

    /// Taps on `perFrame` pixels of every `every`-th photo that has a laser depth map in `laser`.
    public static func taps(_ cloud: GaussianCloud, frames: [ScanFrameInfo], laser: URL, every: Int, perFrame: Int) throws -> [Tap] {
        var picked: [(Int, ScanFrameInfo, StoredPNGReader.Gray16)] = []
        for (i, f) in frames.enumerated() where i % every == every / 2 {
            let name = ((f.imagePath as NSString).lastPathComponent as NSString).deletingPathExtension + ".png"
            guard let data = try? Data(contentsOf: laser.appendingPathComponent(name)) else { continue }
            picked.append((i, f, try StoredPNGReader.gray16(data)))
        }
        let work = picked, box = Results()
        DispatchQueue.concurrentPerform(iterations: work.count) { n in
            let (i, f, map) = work[n]
            var rng = SystemSeeded(seed: UInt64(i) &* 7919 &+ 1)
            let k = f.intrinsics.scaled(toWidth: map.width, height: map.height), camera = f.camera(width: map.width, height: map.height)
            var out: [Tap] = [], tries = 0
            while out.count < perFrame, tries < perFrame * 6 {
                tries += 1
                let x = 12 + Int(rng.next() % UInt64(map.width - 24)), y = 12 + Int(rng.next() % UInt64(map.height - 24))
                let mm = map.values[y * map.width + x]
                guard mm > 300, mm < 5000 else { continue }
                let z = Float(mm) / 1000, pixel = SIMD2(Float(x) + 0.5, Float(y) + 0.5)
                var flat = true
                for (dx, dy) in [(-6, 0), (6, 0), (0, -6), (0, 6)] {
                    let q = Float(map.values[(y + dy) * map.width + x + dx]) / 1000
                    if q == 0 || abs(q - z) > 0.04 * z { flat = false }
                }
                guard let hit = SplatPicker.pick(cloud, camera: camera, pixel: pixel) else { continue }
                let found = camera.view.transform(hit.point)
                out.append(Tap(frame: i, hit: hit, truth: k.unproject(u: pixel.x, v: pixel.y, depth: z), found: found, flat: flat))
            }
            box.add(out)
        }
        return box.all.sorted { ($0.frame, $0.hit.distance) < ($1.frame, $1.hit.distance) }
    }

    private final class Results: @unchecked Sendable {
        private let lock = NSLock()
        private(set) var all: [Tap] = []
        func add(_ t: [Tap]) { lock.withLock { all += t } }
    }

    struct SystemSeeded {
        var state: UInt64
        init(seed: UInt64) { state = seed }
        mutating func next() -> UInt64 {
            state &+= 0x9E37_79B9_7F4A_7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            return z ^ (z >> 31)
        }
    }
}
