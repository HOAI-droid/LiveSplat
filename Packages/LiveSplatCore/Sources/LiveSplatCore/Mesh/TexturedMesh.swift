// Mesh with one or more texture pages (E75).

import Foundation

public struct TexturedMesh: Sendable {
    /// The triangles that use one texture. Vertices repeat where the texture has a seam.
    public struct Page: Sendable {
        public var positions: [SIMD3<Float>] = []
        public var normals: [SIMD3<Float>] = []
        /// 0...1, origin at the top left of the picture (as in glTF).
        public var uvs: [SIMD2<Float>] = []
        public var triangles: [SIMD3<Int32>] = []
        /// Square picture, RGB, 8 bit.
        public var size = 0
        public var pixels: [UInt8] = []
        public init() {}
    }

    public var pages: [Page]
    public init(pages: [Page]) { self.pages = pages }

    public var triangleCount: Int { pages.reduce(0) { $0 + $1.triangles.count } }

    /// Every position moved by `move`, normals turned by `turn`.
    public func moved(_ move: (SIMD3<Float>) -> SIMD3<Float>, turn: (SIMD3<Float>) -> SIMD3<Float>) -> TexturedMesh {
        var out = self
        for p in out.pages.indices {
            out.pages[p].positions = pages[p].positions.map(move)
            out.pages[p].normals = pages[p].normals.map(turn)
        }
        return out
    }

    /// Shape only, in one piece per page.
    public var shape: TriangleMesh {
        var out = TriangleMesh()
        for p in pages {
            let base = Int32(out.positions.count)
            out.positions += p.positions
            out.triangles += p.triangles.map { $0 &+ base }
        }
        return out
    }

    /// The mesh with its texture as a camera sees it, and where there is any (previews, measurements).
    public func render(_ camera: RenderCamera, background: SIMD3<Float> = SIMD3(0.1, 0.1, 0.14)) -> (image: ColorImage, covered: [Bool]) {
        let k = camera.intrinsics, w = k.width, h = k.height, shape = shape, raster = MeshRaster(shape, camera: camera)
        var first: [Int] = [], n = 0
        for p in pages {
            first.append(n)
            n += p.triangles.count
        }
        let starts = first, eye = camera.position
        let rows = parallelMap(h) { y -> ([Float], [Bool]) in
            var rgb = [Float](), covered = [Bool]()
            for x in 0..<w {
                let t = Int(raster.triangle[y * w + x])
                covered.append(t >= 0)
                var c = background
                if t >= 0 {
                    let page = starts.lastIndex { $0 <= t }!, p = pages[page], f = p.triangles[t - starts[page]]
                    let a = p.positions[Int(f.x)], b = p.positions[Int(f.y)], d = p.positions[Int(f.z)]
                    let ray = camera.pose.rotate(k.unproject(u: Float(x) + 0.5, v: Float(y) + 0.5, depth: 1))
                    let e1 = b - a, e2 = d - a, q = cross(ray, e2), det = dot(e1, q), s = eye - a
                    let u = dot(s, q) / det, v = dot(ray, cross(s, e1)) / det
                    c = p.color(at: p.uvs[Int(f.x)] * (1 - u - v) + p.uvs[Int(f.y)] * u + p.uvs[Int(f.z)] * v)
                }
                rgb.append(c.x)
                rgb.append(c.y)
                rgb.append(c.z)
            }
            return (rgb, covered)
        }
        return (ColorImage(width: w, height: h, rgb: rows.flatMap(\.0)), rows.flatMap(\.1))
    }
}

extension TexturedMesh.Page {
    /// Bilinear texture lookup.
    func color(at uv: SIMD2<Float>) -> SIMD3<Float> {
        let x = min(max(uv.x * Float(size) - 0.5, 0), Float(size - 1)), y = min(max(uv.y * Float(size) - 0.5, 0), Float(size - 1))
        guard x.isFinite, y.isFinite else { return .zero }
        let x0 = Int(x), y0 = Int(y), x1 = min(size - 1, x0 + 1), y1 = min(size - 1, y0 + 1), fx = x - Float(x0), fy = y - Float(y0)
        func at(_ x: Int, _ y: Int) -> SIMD3<Float> {
            let o = (y * size + x) * 3
            return SIMD3(Float(pixels[o]), Float(pixels[o + 1]), Float(pixels[o + 2])) / 255
        }
        let top = at(x0, y0) * (1 - fx) + at(x1, y0) * fx, bottom = at(x0, y1) * (1 - fx) + at(x1, y1) * fx
        return top * (1 - fy) + bottom * fy
    }
}
