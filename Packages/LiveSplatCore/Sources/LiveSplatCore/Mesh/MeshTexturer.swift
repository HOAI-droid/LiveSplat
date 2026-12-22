// Texture of a mesh from the photos of the scan (E75), after Waechter et al.
// 2014 ("Let There Be Color!"):
//
//   1. which photo shows a triangle how well (visibility, size, blur)
//   2. one photo per triangle, neighbors preferably the same
//   3. connected triangles of one photo form a patch; brightness and color of
//      neighboring patches are matched at their seams
//   4. the patches are cut out of the photos and packed into square pictures
//
// One photo per place keeps the texture as sharp as the photos. A mean of
// several would blur every small error of the shape.

import Foundation

public struct MeshTexturer: Sendable {
    public struct Parameters: Sendable {
        /// Largest side of a texture picture, a power of two.
        public var size = 8192
        public var pages = 1
        /// Width the photos are read at; nil = as stored.
        public var photoWidth: Int?
        /// Photos remembered per triangle.
        public var candidates = 10
        /// How much a neighbor with the same photo counts against the best photo.
        public var smoothness: Float = 0.8
        /// Motion blur (pixels at 960 px width) at which a photo counts half.
        public var blurHalf: Float = 2
        /// Match colors across seams.
        public var level = true
        /// Pixels around a patch that repeat its edge.
        public var margin = 4
        public init() {}
    }

    public struct Report: Sendable {
        public var patches = 0
        public var photos = 0
        /// Share of the surface no photo shows.
        public var unseen: Float = 0
        /// Size of a texture pixel on the surface (m), typical patch.
        public var pixel: Float = 0
    }

    public var parameters: Parameters
    public init(parameters: Parameters = .init()) { self.parameters = parameters }

    /// Photo of a triangle: score 0...1 within the triangle, color there.
    private struct Candidate: Sendable {
        var view: Int32
        var score: Float
        var color: SIMD3<Float>
    }

    /// Looks into the photo behind a triangle.
    private struct Eye: Sendable {
        let view: Pose, position: SIMD3<Float>, k: CameraIntrinsics
        init(_ f: ScanFrameInfo, width: Int, height: Int) {
            view = f.cameraToWorld.inverse
            position = f.cameraToWorld.translation
            k = f.intrinsics.scaled(toWidth: width, height: height)
        }
        /// Pixel position and depth.
        @inline(__always) func project(_ p: SIMD3<Float>) -> SIMD3<Float>? {
            let q = view.transform(p), d = -q.z
            return d > 0.05 ? SIMD3(k.fx * q.x / d + k.cx, k.cy - k.fy * q.y / d, d) : nil
        }
    }

    /// nil if stopped by `progress`.
    public func texture(_ mesh: TriangleMesh, views: [ScanMesher.View], scan: ScanReconstructor, voxel: Float,
                        progress: (Double) -> Bool = { _ in true }) throws -> (TexturedMesh, Report)? {
        var report = Report()
        // 1. and 2.
        guard let found = try candidates(mesh, views, scan, tolerance: 2 * voxel, progress: { progress(0.45 * $0) }) else { return nil }
        let near = Self.neighbors(mesh)
        let label = labels(mesh, found, near)
        // 3.
        var patches = Self.patches(mesh, label, near)
        report.patches = patches.count
        report.photos = Set(patches.map(\.view)).count
        var hidden: Float = 0, all: Float = 0
        for t in mesh.triangles.indices {
            let a = length(mesh.normal(t))
            all += a
            if label[t] < 0 { hidden += a }
        }
        report.unseen = hidden / max(all, 1e-9)
        guard progress(0.5) else { return nil }
        if parameters.level {
            guard try level(mesh, &patches, views, scan, progress: { progress(0.5 + 0.15 * $0) }) else { return nil }
        }
        // 4.
        guard let out = try bake(mesh, &patches, label, found, near, views, scan, &report, progress: { progress(0.65 + 0.35 * $0) }) else { return nil }
        return (out, report)
    }

    // MARK: 1. Photos per triangle

    private func candidates(_ mesh: TriangleMesh, _ views: [ScanMesher.View], _ scan: ScanReconstructor, tolerance: Float,
                            progress: (Double) -> Bool) throws -> [[Candidate]]? {
        let count = mesh.triangles.count, parts = chunks(count, parts: 64), limit = parameters.candidates, half = parameters.blurHalf
        let store = Slots<[[Candidate]]>(count: parts.count)
        for (i, r) in parts.enumerated() { store[i] = .init(repeating: [], count: r.count) }
        for (n, v) in views.enumerated() {
            guard progress(Double(n) / Double(views.count)) else { return nil }
            try drainingPool {
                let photo = try scan.image(v.frame, width: 480), w = photo.width, h = photo.height
                let mask = try scan.mask(v.frame), eye = Eye(v.frame, width: w, height: h), gain = v.gain
                let raster = MeshRaster(mesh, camera: v.frame.camera(width: w, height: h))
                let blur = v.frame.blurAt960 / half, sharp = 1 / (1 + blur * blur)
                let detail = Float(v.frame.intrinsics.width) / Float(w) // photo pixels per pixel here
                /// Color where the photo shows this point, nil if it is hidden.
                @Sendable func look(_ p: SIMD3<Float>) -> (SIMD2<Float>, SIMD3<Float>)? {
                    guard let q = eye.project(p) else { return nil }
                    guard q.x >= 4, q.y >= 4, q.x < Float(w - 4), q.y < Float(h - 4) else { return nil }
                    let x = Int(q.x), y = Int(q.y), front = raster.inverse[y * w + x]
                    if front > 0, 1 / front < q.z - tolerance - 0.01 * q.z { return nil }
                    if let mask, mask.hidden[y * mask.height / h * mask.width + x * mask.width / w] { return nil }
                    return (SIMD2(q.x, q.y), photo[x, y])
                }
                parallelFor(parts.count) { part in
                    var mine = store[part]!
                    store[part] = nil
                    for t in parts[part] {
                        let (a, b, c) = mesh.corners(t), normal = cross(b - a, c - a), size = length(normal), middle = (a + b + c) / 3
                        let toEye = eye.position - middle, facing = dot(normal, toEye) / max(1e-12, size * length(toEye))
                        guard facing > 0.15, let m = look(middle), let p = look(a), let q = look(b), let r = look(c) else { continue }
                        let e1 = q.0 - p.0, e2 = r.0 - p.0, pixels = abs(e1.x * e2.y - e1.y * e2.x)
                        // Photo pixels per meter; grazing views show the shape's errors most.
                        let score = (pixels / size).squareRoot() * detail * sharp * min(1, 2 * facing)
                        let i = t - parts[part].lowerBound
                        if mine[i].count == limit {
                            let worst = mine[i].indices.min { mine[i][$0].score < mine[i][$1].score }!
                            guard mine[i][worst].score < score else { continue }
                            mine[i].remove(at: worst)
                        }
                        mine[i].append(Candidate(view: Int32(n), score: score, color: (m.1 * 3 + p.1 + q.1 + r.1) / 6 / gain))
                    }
                    store[part] = mine
                }
            }
        }
        // A photo that shows something else there (moved, in the way) stands out by its color.
        let clean = parallelMap(parts.count) { part -> [[Candidate]] in
            store[part]!.map { list in
                var list = list
                if list.count >= 3 {
                    var usual = SIMD3<Float>.zero
                    for c in 0..<3 { usual[c] = list.map { $0.color[c] }.sorted()[list.count / 2] }
                    let off = list.map { length($0.color - usual) }, bound = max(0.12, 2.5 * off.sorted()[list.count / 2])
                    list = zip(list, off).filter { $1 <= bound }.map(\.0)
                }
                let best = list.map(\.score).max() ?? 1
                return list.map { Candidate(view: $0.view, score: $0.score / best, color: $0.color) }
            }
        }
        return clean.flatMap { $0 }
    }

    // MARK: 2. One photo each

    /// The up to three triangles across the edges, -1 = none.
    static func neighbors(_ mesh: TriangleMesh) -> [SIMD3<Int32>] {
        var out = [SIMD3<Int32>](repeating: SIMD3(repeating: -1), count: mesh.triangles.count)
        var open: [UInt64: Int32] = [:] // edge -> triangle * 3 + side
        open.reserveCapacity(mesh.triangles.count)
        for (t, f) in mesh.triangles.enumerated() {
            for k in 0..<3 {
                let a = UInt64(UInt32(f[k])), b = UInt64(UInt32(f[(k + 1) % 3])), key = min(a, b) << 32 | max(a, b)
                if let other = open.removeValue(forKey: key) {
                    out[t][k] = other / 3
                    out[Int(other / 3)][Int(other % 3)] = Int32(t)
                } else {
                    open[key] = Int32(t * 3 + k)
                }
            }
        }
        return out
    }

    private func labels(_ mesh: TriangleMesh, _ found: [[Candidate]], _ near: [SIMD3<Int32>]) -> [Int32] {
        var label = found.map { $0.max { $0.score < $1.score }?.view ?? -1 }
        for round in 0..<30 {
            var changed = 0
            for step in found.indices {
                let t = round % 2 == 0 ? step : found.count - 1 - step
                guard found[t].count > 1 else { continue }
                var best: Float = -1, choice = label[t]
                for c in found[t] {
                    var value = c.score
                    for k in 0..<3 where near[t][k] >= 0 && label[Int(near[t][k])] == c.view { value += parameters.smoothness }
                    if value > best {
                        best = value
                        choice = c.view
                    }
                }
                if choice != label[t] {
                    label[t] = choice
                    changed += 1
                }
            }
            if changed < found.count / 2000 { break }
        }
        return label
    }

    // MARK: 3. Patches

    struct Patch: Sendable {
        var view: Int32
        var triangles: [Int32]
        /// Vertices of the mesh in this patch, and the color to add there.
        var vertices: [Int32] = []
        var shift: [SIMD3<Float>] = []
        /// Place in the photo (pixels as read) and in the texture.
        var lo = SIMD2<Float>.zero, hi = SIMD2<Float>.zero
        var scale: Float = 1
        var page = 0, x = 0, y = 0, width = 0, height = 0
    }

    private static func patches(_ mesh: TriangleMesh, _ label: [Int32], _ near: [SIMD3<Int32>]) -> [Patch] {
        var out: [Patch] = [], done = [Bool](repeating: false, count: label.count), slot = [Int32](repeating: -1, count: mesh.positions.count)
        for start in label.indices where !done[start] && label[start] >= 0 {
            var patch = Patch(view: label[start], triangles: []), stack = [Int32(start)]
            done[start] = true
            while let t = stack.popLast() {
                patch.triangles.append(t)
                for k in 0..<3 {
                    let n = Int(near[Int(t)][k])
                    if n >= 0, !done[n], label[n] == patch.view {
                        done[n] = true
                        stack.append(Int32(n))
                    }
                    let v = mesh.triangles[Int(t)][k]
                    if slot[Int(v)] < 0 {
                        slot[Int(v)] = 0
                        patch.vertices.append(v)
                    }
                }
            }
            for v in patch.vertices { slot[Int(v)] = -1 }
            patch.shift = .init(repeating: .zero, count: patch.vertices.count)
            out.append(patch)
        }
        return out
    }

    /// Finds the smoothest correction that makes the patches agree at their seams.
    private func level(_ mesh: TriangleMesh, _ patches: inout [Patch], _ views: [ScanMesher.View], _ scan: ScanReconstructor,
                       progress: (Double) -> Bool) throws -> Bool {
        // Unknowns: one per vertex and patch.
        var first: [Int] = [], count = 0
        for p in patches {
            first.append(count)
            count += p.vertices.count
        }
        var owners = [[SIMD2<Int32>]](repeating: [], count: mesh.positions.count) // patch, unknown
        for (n, p) in patches.enumerated() {
            for (i, v) in p.vertices.enumerated() { owners[Int(v)].append(SIMD2(Int32(n), Int32(first[n] + i))) }
        }
        // Color at the seam: the mean around the vertex as its patch's photo shows it.
        var color = [SIMD3<Float>](repeating: .zero, count: count), known = [Bool](repeating: false, count: count)
        let byView = Dictionary(grouping: patches.indices, by: { patches[$0].view }).sorted { $0.key < $1.key }
        for (n, (view, list)) in byView.enumerated() {
            guard progress(0.7 * Double(n) / Double(byView.count)) else { return false }
            try drainingPool {
                let v = views[Int(view)], photo = try scan.image(v.frame, width: 480), eye = Eye(v.frame, width: photo.width, height: photo.height)
                for i in list {
                    for (j, vertex) in patches[i].vertices.enumerated() where owners[Int(vertex)].count > 1 {
                        guard let q = eye.project(mesh.positions[Int(vertex)]) else { continue }
                        var sum = SIMD3<Float>.zero, n: Float = 0
                        for y in (Int(q.y) - 1)...(Int(q.y) + 1) where y >= 0 && y < photo.height {
                            for x in (Int(q.x) - 1)...(Int(q.x) + 1) where x >= 0 && x < photo.width {
                                sum += photo[x, y]
                                n += 1
                            }
                        }
                        if n > 0 {
                            color[first[i] + j] = sum / n / v.gain
                            known[first[i] + j] = true
                        }
                    }
                }
            }
        }
        // Normal equations: seams want equal colors, patches a smooth correction.
        var links: [(Int32, Int32, Float)] = [], right = [SIMD3<Float>](repeating: .zero, count: count)
        for list in owners where list.count > 1 {
            for i in list.indices { for j in list.indices where j > i {
                let a = Int(list[i].y), b = Int(list[j].y)
                guard known[a], known[b] else { continue }
                let d = (color[b] - color[a]).clamped(lowerBound: SIMD3(repeating: -0.3), upperBound: SIMD3(repeating: 0.3))
                links.append((Int32(a), Int32(b), 1))
                right[a] += d
                right[b] -= d
            }}
        }
        var slot = [Int32](repeating: 0, count: mesh.positions.count)
        for (n, p) in patches.enumerated() {
            for (i, v) in p.vertices.enumerated() { slot[Int(v)] = Int32(first[n] + i) }
            for t in p.triangles {
                let f = mesh.triangles[Int(t)]
                for k in 0..<3 { links.append((slot[Int(f[k])], slot[Int(f[(k + 1) % 3])], 0.5)) }
            }
        }
        var diagonal = [Float](repeating: 0.002, count: count)
        for (a, b, w) in links {
            diagonal[Int(a)] += w
            diagonal[Int(b)] += w
        }
        func apply(_ x: [SIMD3<Float>]) -> [SIMD3<Float>] {
            var out = zip(x, diagonal).map { $0 * $1 }
            for (a, b, w) in links {
                out[Int(a)] -= w * x[Int(b)]
                out[Int(b)] -= w * x[Int(a)]
            }
            return out
        }
        func inner(_ a: [SIMD3<Float>], _ b: [SIMD3<Float>]) -> SIMD3<Double> { zip(a, b).reduce(.zero) { $0 + SIMD3<Double>($1.0 * $1.1) } }
        // Conjugate gradients, the three channels side by side.
        var x = [SIMD3<Float>](repeating: .zero, count: count), r = right
        var z = zip(r, diagonal).map { $0 / $1 }, p = z, rz = inner(r, z)
        let start = rz
        for step in 0..<200 {
            guard progress(0.7 + 0.3 * Double(step) / 200) else { return false }
            guard (0..<3).contains(where: { rz[$0] > 1e-6 * start[$0] && rz[$0] > 0 }) else { break }
            let q = apply(p), pq = inner(p, q)
            var alpha = SIMD3<Float>.zero, beta = SIMD3<Float>.zero
            for c in 0..<3 where pq[c] > 0 { alpha[c] = Float(rz[c] / pq[c]) }
            for i in 0..<count {
                x[i] += alpha * p[i]
                r[i] -= alpha * q[i]
                z[i] = r[i] / diagonal[i]
            }
            let next = inner(r, z)
            for c in 0..<3 where rz[c] > 0 { beta[c] = Float(next[c] / rz[c]) }
            for i in 0..<count { p[i] = z[i] + beta * p[i] }
            rz = next
        }
        for n in patches.indices { patches[n].shift = Array(x[first[n]..<(first[n] + patches[n].vertices.count)]) }
        return true
    }

    // MARK: 4. Texture

    /// Colors of places no photo shows, on a small palette in the first page.
    private static let paletteSide = 64, paletteCell = 4

    private func bake(_ mesh: TriangleMesh, _ patches: inout [Patch], _ label: [Int32], _ found: [[Candidate]], _ near: [SIMD3<Int32>],
                      _ views: [ScanMesher.View], _ scan: ScanReconstructor, _ report: inout Report, progress: (Double) -> Bool) throws -> TexturedMesh? {
        let width = views.map { min($0.frame.intrinsics.width, parameters.photoWidth ?? .max) }
        // Where the patches lie in their photos.
        for n in patches.indices {
            let v = Int(patches[n].view), f = views[v].frame, w = width[v], eye = Eye(f, width: w, height: w * f.intrinsics.height / f.intrinsics.width)
            var lo = SIMD2<Float>(repeating: .infinity), hi = -lo, flat: Float = 0, real: Float = 0
            for t in patches[n].triangles {
                let (a, b, c) = mesh.corners(Int(t))
                guard let p = eye.project(a), let q = eye.project(b), let r = eye.project(c) else { continue }
                for e in [p, q, r] {
                    lo = pointwiseMin(lo, SIMD2(e.x, e.y))
                    hi = pointwiseMax(hi, SIMD2(e.x, e.y))
                }
                flat += abs((q.x - p.x) * (r.y - p.y) - (q.y - p.y) * (r.x - p.x))
                real += length(cross(b - a, c - a))
            }
            patches[n].lo = lo
            patches[n].hi = hi
            patches[n].scale = (flat / max(real, 1e-12)).squareRoot() // photo pixels per meter, for now
        }
        let density = patches.map(\.scale)
        // Finest texture pixel for which everything fits; no finer than the photos.
        var size = 512, fine: Float = 1e6
        while size < parameters.size, !Self.pack(&patches, density, limit: fine, size: size, pages: 1, margin: parameters.margin) { size *= 2 }
        if !Self.pack(&patches, density, limit: fine, size: size, pages: parameters.pages, margin: parameters.margin) {
            var low: Float = 10
            fine = density.max() ?? 1000
            for _ in 0..<14 {
                let middle = (low * fine).squareRoot()
                if Self.pack(&patches, density, limit: middle, size: size, pages: parameters.pages, margin: parameters.margin) { low = middle } else { fine = middle }
            }
            _ = Self.pack(&patches, density, limit: low, size: size, pages: parameters.pages, margin: parameters.margin)
        }
        let sizes = zip(patches, density).map { ($1 * $0.scale, $0.triangles.count) }.sorted { $0.0 < $1.0 }
        var rest = mesh.triangles.count / 2
        report.pixel = 1 / max(1, sizes.first { rest -= $0.1; return rest <= 0 }?.0 ?? sizes.last?.0 ?? 1)

        let pageCount = max(1, (patches.map(\.page).max() ?? 0) + 1)
        var pages = [TexturedMesh.Page](repeating: .init(), count: pageCount)
        for i in pages.indices {
            pages[i].size = size
            pages[i].pixels = .init(repeating: 128, count: size * size * 3)
        }
        // Cut out photo by photo.
        let byView = Dictionary(grouping: patches.indices, by: { patches[$0].view }).sorted { $0.key < $1.key }
        for (n, (view, list)) in byView.enumerated() {
            guard progress(Double(n) / Double(byView.count)) else { return nil }
            try drainingPool {
                let v = views[Int(view)], photo = try scan.image(v.frame, width: width[Int(view)]), eye = Eye(v.frame, width: photo.width, height: photo.height)
                // The decoder may give another size than asked for.
                let zoom = Float(photo.width) / Float(width[Int(view)]), all = patches, margin = parameters.margin, side = size
                for page in pages.indices {
                    let mine = list.filter { all[$0].page == page }
                    pages[page].pixels.withUnsafeMutableBufferPointer { buffer in
                        let target = SendablePointer(buffer.baseAddress!) // patches do not overlap
                        parallelFor(mine.count) { i in
                            Self.cut(all[mine[i]], photo: photo, eye: eye, zoom: zoom, gain: v.gain, mesh: mesh, margin: margin, into: target.pointer, size: side)
                        }
                    }
                }
            }
        }
        // Triangles with their place in the texture.
        let normals = mesh.vertexNormals
        for p in patches {
            let v = views[Int(p.view)], w = width[Int(p.view)], eye = Eye(v.frame, width: w, height: w * v.frame.intrinsics.height / v.frame.intrinsics.width)
            var index: [Int32: Int32] = [:]
            for i in p.vertices {
                index[i] = Int32(pages[p.page].positions.count)
                let q = eye.project(mesh.positions[Int(i)]) ?? .zero
                pages[p.page].positions.append(mesh.positions[Int(i)])
                pages[p.page].normals.append(normals[Int(i)])
                pages[p.page].uvs.append((Self.place(p, SIMD2(q.x, q.y), margin: parameters.margin)) / Float(size))
            }
            for t in p.triangles {
                let f = mesh.triangles[Int(t)]
                pages[p.page].triangles.append(SIMD3(index[f.x]!, index[f.y]!, index[f.z]!))
            }
        }
        fillUnseen(mesh, label, found, near, normals, &pages[0])
        return TexturedMesh(pages: pages)
    }

    /// Position in the texture (pixels) of a position in the photo.
    private static func place(_ p: Patch, _ q: SIMD2<Float>, margin: Int) -> SIMD2<Float> {
        (q - p.lo) * p.scale + SIMD2(Float(p.x + margin), Float(p.y + margin))
    }

    /// Rows of patches, tallest first. `limit`: texture pixels per meter at most. False if they do not fit.
    private static func pack(_ patches: inout [Patch], _ density: [Float], limit: Float, size: Int, pages: Int, margin: Int) -> Bool {
        for i in patches.indices {
            let s = min(1, limit / max(density[i], 1e-6)), extent = patches[i].hi - patches[i].lo
            patches[i].scale = s
            patches[i].width = Int((extent.x * s).rounded(.up)) + 2 * margin + 1
            patches[i].height = Int((extent.y * s).rounded(.up)) + 2 * margin + 1
        }
        let palette = paletteSide * paletteCell
        // Lowest free place along the skyline.
        struct Step { var x: Int, y: Int, width: Int }
        var skylines = (0..<pages).map { $0 == 0 ? [Step(x: 0, y: palette, width: palette), Step(x: palette, y: 0, width: size - palette)] : [Step(x: 0, y: 0, width: size)] }
        for i in patches.indices.sorted(by: { (patches[$0].height, patches[$0].width, $0) > (patches[$1].height, patches[$1].width, $1) }) {
            let w = patches[i].width, h = patches[i].height
            var placed = false
            for page in 0..<pages where !placed {
                var best = (y: Int.max, at: -1)
                let line = skylines[page]
                for s in line.indices where line[s].x + w <= size {
                    var y = 0, k = s, left = w
                    while left > 0, k < line.count {
                        y = max(y, line[k].y)
                        left -= line[k].width
                        k += 1
                    }
                    if y + h <= size, y < best.y { best = (y, s) }
                }
                guard best.at >= 0 else { continue }
                let x = line[best.at].x
                patches[i].page = page
                patches[i].x = x
                patches[i].y = best.y
                var next = Array(line[..<best.at]) + [Step(x: x, y: best.y + h, width: w)]
                for var s in line[best.at...] where s.x + s.width > x + w {
                    let cut = max(0, x + w - s.x)
                    s.x += cut
                    s.width -= cut
                    next.append(s)
                }
                skylines[page] = next.reduce(into: []) { out, s in
                    if let last = out.last, last.y == s.y { out[out.count - 1].width += s.width } else { out.append(s) }
                }
                placed = true
            }
            if !placed { return false }
        }
        return true
    }

    /// Copies one patch out of its photo, with exposure and seams evened out.
    private static func cut(_ p: Patch, photo: ColorImage, eye: Eye, zoom: Float, gain: SIMD3<Float>, mesh: TriangleMesh, margin: Int,
                            into target: UnsafeMutablePointer<UInt8>, size: Int) {
        let w = p.width, h = p.height
        var shift = [SIMD3<Float>](repeating: .zero, count: w * h), used = [UInt8](repeating: 0, count: w * h)
        var slot: [Int32: Int] = [:]
        for (i, v) in p.vertices.enumerated() { slot[v] = i }
        let corner = SIMD2(Float(p.x), Float(p.y))
        for t in p.triangles {
            let f = mesh.triangles[Int(t)]
            var q = [SIMD2<Float>](), g = [SIMD3<Float>]()
            for k in 0..<3 {
                guard let e = eye.project(mesh.positions[Int(f[k])]) else { break }
                q.append(place(p, SIMD2(e.x, e.y) / zoom, margin: margin) - corner)
                g.append(p.shift[slot[f[k]]!])
            }
            guard q.count == 3 else { continue }
            let lo = pointwiseMin(q[0], pointwiseMin(q[1], q[2])), hi = pointwiseMax(q[0], pointwiseMax(q[1], q[2]))
            let e1 = q[1] - q[0], e2 = q[2] - q[0], area = e1.x * e2.y - e1.y * e2.x
            let x0 = max(0, Int(lo.x - 0.5)), x1 = min(w - 1, Int(hi.x + 0.5)), y0 = max(0, Int(lo.y - 0.5)), y1 = min(h - 1, Int(hi.y + 0.5))
            guard x0 <= x1, y0 <= y1 else { continue }
            // Pixels that touch the triangle count as well.
            let slack = abs(area) > 1e-6 ? 0.8 * max(1, (hi - lo).max()) / abs(area) : 0
            for y in y0...y1 { for x in x0...x1 {
                var u: Float = 1 / 3, v: Float = 1 / 3
                if abs(area) > 1e-6 {
                    let d = SIMD2(Float(x) + 0.5, Float(y) + 0.5) - q[0]
                    u = (d.x * e2.y - d.y * e2.x) / area
                    v = (e1.x * d.y - e1.y * d.x) / area
                    guard u >= -slack, v >= -slack, u + v <= 1 + slack else { continue }
                }
                let inside = u >= 0 && v >= 0 && u + v <= 1
                if inside || used[y * w + x] == 0 {
                    u = min(max(u, 0), 1)
                    v = min(max(v, 0), 1 - u)
                    shift[y * w + x] = g[0] * (1 - u - v) + g[1] * u + g[2] * v
                    used[y * w + x] = inside ? 2 : 1
                }
            }}
        }
        for _ in 0..<margin {
            var next = used
            for y in 0..<h { for x in 0..<w where used[y * w + x] == 0 {
                for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
                    let nx = x + dx, ny = y + dy
                    if nx >= 0, ny >= 0, nx < w, ny < h, used[ny * w + nx] > 0 {
                        shift[y * w + x] = shift[ny * w + nx]
                        next[y * w + x] = 1
                        break
                    }
                }
            }}
            used = next
        }
        // Photo pixels per texture pixel; several samples when the texture is coarser.
        let step = zoom / p.scale, samples = max(1, Int((step - 0.05).rounded(.up))), part = 1 / Float(samples)
        var mean = SIMD3<Float>.zero, count: Float = 0
        var out = [SIMD3<Float>](repeating: .zero, count: w * h)
        for y in 0..<h { for x in 0..<w where used[y * w + x] > 0 {
            var sum = SIMD3<Float>.zero
            for sy in 0..<samples { for sx in 0..<samples {
                let at = SIMD2(Float(x) + (Float(sx) + 0.5) * part - Float(margin), Float(y) + (Float(sy) + 0.5) * part - Float(margin))
                sum += sample(photo, (at / p.scale + p.lo) * zoom)
            }}
            let c = sum * part * part / gain + shift[y * w + x]
            out[y * w + x] = c
            mean += c
            count += 1
        }}
        mean /= max(1, count)
        for y in 0..<h { for x in 0..<w {
            let c = used[y * w + x] > 0 ? out[y * w + x] : mean, o = ((p.y + y) * size + p.x + x) * 3
            for a in 0..<3 { target[o + a] = UInt8(min(max(c[a], 0), 1) * 255 + 0.5) }
        }}
    }

    /// Bilinear lookup; positions count pixel centers at .5.
    @inline(__always) private static func sample(_ image: ColorImage, _ at: SIMD2<Float>) -> SIMD3<Float> {
        let x = min(max(at.x - 0.5, 0), Float(image.width - 1)), y = min(max(at.y - 0.5, 0), Float(image.height - 1))
        let x0 = Int(x), y0 = Int(y), x1 = min(image.width - 1, x0 + 1), y1 = min(image.height - 1, y0 + 1), fx = x - Float(x0), fy = y - Float(y0)
        let top = image[x0, y0] * (1 - fx) + image[x1, y0] * fx, bottom = image[x0, y1] * (1 - fx) + image[x1, y1] * fx
        return top * (1 - fy) + bottom * fy
    }

    /// Triangles without a photo take the color of their surroundings.
    private func fillUnseen(_ mesh: TriangleMesh, _ label: [Int32], _ found: [[Candidate]], _ near: [SIMD3<Int32>], _ normals: [SIMD3<Float>],
                            _ page: inout TexturedMesh.Page) {
        var color = [SIMD3<Float>?](repeating: nil, count: label.count), open: [Int] = []
        for t in label.indices {
            if label[t] >= 0 { color[t] = found[t].first { $0.view == label[t] }?.color } else { open.append(t) }
        }
        guard !open.isEmpty else { return }
        let unseen = open
        while !open.isEmpty {
            var next: [(Int, SIMD3<Float>)] = [], left: [Int] = []
            for t in open {
                let around = (0..<3).compactMap { near[t][$0] >= 0 ? color[Int(near[t][$0])] : nil }
                if around.isEmpty { left.append(t) } else { next.append((t, around.reduce(.zero, +) / Float(around.count))) }
            }
            for (t, c) in next { color[t] = c }
            if next.isEmpty { break }
            open = left
        }
        // 16 steps per channel.
        let side = Self.paletteSide, cell = Self.paletteCell, size = page.size
        for i in 0..<(side * side) {
            for y in 0..<cell { for x in 0..<cell {
                let o = ((i / side * cell + y) * size + i % side * cell + x) * 3
                for a in 0..<3 { page.pixels[o + a] = UInt8((i >> (4 * a)) & 15) * 17 }
            }}
        }
        var index: [SIMD2<Int32>: Int32] = [:]
        for t in unseen {
            let c = ((color[t] ?? SIMD3(repeating: 0.5)).clamped(lowerBound: .zero, upperBound: .one) * 15).rounded(.toNearestOrAwayFromZero)
            let entry = Int(c.x) | Int(c.y) << 4 | Int(c.z) << 8, f = mesh.triangles[t]
            let uv = SIMD2(Float(entry % side * cell) + Float(cell) / 2, Float(entry / side * cell) + Float(cell) / 2) / Float(size)
            var g = f
            for k in 0..<3 {
                let key = SIMD2(f[k], Int32(entry))
                if let known = index[key] { g[k] = known } else {
                    g[k] = Int32(page.positions.count)
                    index[key] = g[k]
                    page.positions.append(mesh.positions[Int(f[k])])
                    page.normals.append(normals[Int(f[k])])
                    page.uvs.append(uv)
                }
            }
            page.triangles.append(g)
        }
    }
}
