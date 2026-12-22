// File formats for textured meshes (E75). Input in meters, Y up.
//
//   .glb   binary glTF 2.0, everything in one file: Blender, engines, the web
//   .usdz  Quick Look and AR on Apple devices, Reality Composer, Cinema 4D
//   .obj   with .mtl and textures, as .zip: read by nearly every 3D program
//   .stl   shape only, millimeters and Z up: CAD and 3D printing

import Foundation

public enum MeshFormat: String, CaseIterable, Codable, Sendable {
    case glb, usdz, obj, stl

    /// .obj comes with its textures in a .zip.
    public var fileExtension: String { self == .obj ? "zip" : rawValue }
    public var hasTexture: Bool { self != .stl }
}

public enum MeshFile {
    /// Quality of the JPEG textures.
    static let quality = 92

    static func jpeg(_ page: TexturedMesh.Page) -> Data {
        JPEGEncoder.rgb8(width: page.size, height: page.size, pixels: page.pixels, quality: quality)
    }

    // MARK: glTF

    /// The photos already hold the light of the room, so the material is unlit;
    /// programs without that extension show a rough surface.
    public static func glb(_ mesh: TexturedMesh, textures: [Data]? = nil) -> Data {
        let textures = textures ?? mesh.pages.map(jpeg)
        var bin = Data(), views: [[String: Any]] = [], accessors: [[String: Any]] = []
        func view(_ target: Int?, _ write: (inout Data) -> Void) -> Int {
            while bin.count % 4 != 0 { bin.append(0) }
            let start = bin.count
            write(&bin)
            var entry: [String: Any] = ["buffer": 0, "byteOffset": start, "byteLength": bin.count - start]
            if let target { entry["target"] = target }
            views.append(entry)
            return views.count - 1
        }
        func accessor(_ view: Int, _ component: Int, _ count: Int, _ type: String, _ extra: [String: Any] = [:]) -> Int {
            accessors.append(["bufferView": view, "componentType": component, "count": count, "type": type].merging(extra) { a, _ in a })
            return accessors.count - 1
        }
        var primitives: [[String: Any]] = [], materials: [[String: Any]] = [], images: [[String: Any]] = [], samples: [[String: Any]] = []
        for (n, page) in mesh.pages.enumerated() where !page.triangles.isEmpty {
            let box = bounds(page.positions)
            let positions = accessor(view(34962) { append(page.positions, to: &$0) }, 5126, page.positions.count, "VEC3",
                                     ["min": numbers(box.min), "max": numbers(box.max)])
            let normals = accessor(view(34962) { append(page.normals, to: &$0) }, 5126, page.normals.count, "VEC3")
            let uvs = accessor(view(34962) { append(page.uvs.flatMap { [$0.x, $0.y] }, to: &$0) }, 5126, page.uvs.count, "VEC2")
            let corners = accessor(view(34963) { append(page.triangles.flatMap { [UInt32($0.x), UInt32($0.y), UInt32($0.z)] }, to: &$0) },
                                   5125, page.triangles.count * 3, "SCALAR")
            images.append(["bufferView": view(nil) { $0.append(textures[n]) }, "mimeType": "image/jpeg"])
            samples.append(["source": images.count - 1, "sampler": 0])
            materials.append(["name": "Textur \(n + 1)", "extensions": ["KHR_materials_unlit": [String: Any]()],
                              "pbrMetallicRoughness": ["baseColorTexture": ["index": samples.count - 1], "metallicFactor": 0, "roughnessFactor": 1] as [String: Any]])
            primitives.append(["attributes": ["POSITION": positions, "NORMAL": normals, "TEXCOORD_0": uvs], "indices": corners, "material": materials.count - 1])
        }
        while bin.count % 4 != 0 { bin.append(0) }
        let json: [String: Any] = [
            "asset": ["version": "2.0", "generator": "LiveSplat"], "extensionsUsed": ["KHR_materials_unlit"],
            "scene": 0, "scenes": [["nodes": [0]]], "nodes": [["mesh": 0, "name": "Scan"]], "meshes": [["name": "Scan", "primitives": primitives]],
            "materials": materials, "images": images, "textures": samples,
            "samplers": [["magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071]],
            "buffers": [["byteLength": bin.count]], "bufferViews": views, "accessors": accessors,
        ]
        var head = (try? JSONSerialization.data(withJSONObject: json, options: [.sortedKeys])) ?? Data()
        while head.count % 4 != 0 { head.append(0x20) }
        var out = Data(capacity: head.count + bin.count + 28)
        for v in [0x4654_6C67, 2, 28 + head.count + bin.count, head.count, 0x4E4F_534A] { out.u32(UInt32(v)) }
        out.append(head)
        for v in [bin.count, 0x004E_4942] { out.u32(UInt32(v)) }
        out.append(bin)
        return out
    }

    // MARK: USD

    /// Text layer of the .usdz; USD's texture origin is at the bottom left.
    static func usda(_ mesh: TexturedMesh, textures: [String]) -> Data {
        var t = Text()
        t.add("#usda 1.0\n(\n    defaultPrim = \"Scan\"\n    metersPerUnit = 1\n    upAxis = \"Y\"\n)\n\ndef Xform \"Scan\" (\n    kind = \"component\"\n)\n{\n")
        for (n, page) in mesh.pages.enumerated() where !page.triangles.isEmpty {
            let box = bounds(page.positions)
            t.add("    def Mesh \"Netz_\(n)\" (\n        prepend apiSchemas = [\"MaterialBindingAPI\"]\n    )\n    {\n        uniform token subdivisionScheme = \"none\"\n        float3[] extent = [")
            t.tuple([box.min.x, box.min.y, box.min.z], 5)
            t.add(", ")
            t.tuple([box.max.x, box.max.y, box.max.z], 5)
            t.add("]\n        int[] faceVertexCounts = [")
            t.list(page.triangles.count) { t, _ in t.add("3") }
            t.add("]\n        int[] faceVertexIndices = [")
            t.list(page.triangles.count) { t, i in
                let f = page.triangles[i]
                for a in 0..<3 {
                    if a > 0 { t.add(", ") }
                    t.int(Int(f[a]))
                }
            }
            t.add("]\n        point3f[] points = [")
            t.list(page.positions.count) { t, i in t.tuple([page.positions[i].x, page.positions[i].y, page.positions[i].z], 5) }
            t.add("]\n        normal3f[] normals = [")
            t.list(page.normals.count) { t, i in t.tuple([page.normals[i].x, page.normals[i].y, page.normals[i].z], 3) }
            t.add("] (\n            interpolation = \"vertex\"\n        )\n        texCoord2f[] primvars:st = [")
            t.list(page.uvs.count) { t, i in t.tuple([page.uvs[i].x, 1 - page.uvs[i].y], 6) }
            t.add("] (\n            interpolation = \"vertex\"\n        )\n        rel material:binding = </Scan/Material_\(n)>\n    }\n\n")
            t.add("""
                def Material "Material_\(n)"
                {
                    token outputs:surface.connect = </Scan/Material_\(n)/Surface.outputs:surface>

                    def Shader "Surface"
                    {
                        uniform token info:id = "UsdPreviewSurface"
                        color3f inputs:diffuseColor.connect = </Scan/Material_\(n)/Texture.outputs:rgb>
                        float inputs:metallic = 0
                        float inputs:roughness = 1
                        token outputs:surface
                    }

                    def Shader "Texture"
                    {
                        uniform token info:id = "UsdUVTexture"
                        asset inputs:file = @\(textures[n])@
                        token inputs:sourceColorSpace = "sRGB"
                        float2 inputs:st.connect = </Scan/Material_\(n)/Coordinates.outputs:result>
                        token inputs:wrapS = "clamp"
                        token inputs:wrapT = "clamp"
                        float3 outputs:rgb
                    }

                    def Shader "Coordinates"
                    {
                        uniform token info:id = "UsdPrimvarReader_float2"
                        string inputs:varname = "st"
                        float2 outputs:result
                    }
                }

            """)
        }
        t.add("}\n")
        return Data(t.bytes)
    }

    // MARK: OBJ

    /// Texture origin at the bottom left, Y up, meters.
    static func obj(_ mesh: TexturedMesh, library: String) -> Data {
        var t = Text(), base = 1
        t.add("# LiveSplat, Meter, Y oben\nmtllib \(library)\no Scan\n")
        for (n, page) in mesh.pages.enumerated() where !page.triangles.isEmpty {
            for p in page.positions { t.line("v", [p.x, p.y, p.z], 5) }
            for u in page.uvs { t.line("vt", [u.x, 1 - u.y], 6) }
            for p in page.normals { t.line("vn", [p.x, p.y, p.z], 3) }
            t.add("usemtl textur_\(n + 1)\n")
            for f in page.triangles {
                t.add("f")
                for a in 0..<3 {
                    let i = Int(f[a]) + base
                    t.add(" ")
                    t.int(i)
                    t.add("/")
                    t.int(i)
                    t.add("/")
                    t.int(i)
                }
                t.add("\n")
            }
            base += page.positions.count
        }
        return Data(t.bytes)
    }

    static func mtl(_ textures: [String]) -> Data {
        Data(textures.enumerated().map { n, file in
            "newmtl textur_\(n + 1)\nKa 1 1 1\nKd 1 1 1\nKs 0 0 0\nd 1\nillum 1\nmap_Kd \(file)\n"
        }.joined(separator: "\n").utf8)
    }

    // MARK: STL

    /// Binary, in millimeters with Z up, as CAD programs and slicers expect.
    public static func stl(_ mesh: TriangleMesh) -> Data {
        func turned(_ p: SIMD3<Float>) -> SIMD3<Float> { SIMD3(p.x, -p.z, p.y) }
        var out = Data(capacity: 84 + mesh.triangles.count * 50)
        let head = Array("LiveSplat, Millimeter, Z oben".utf8)
        out.append(contentsOf: head + [UInt8](repeating: 0x20, count: 80 - head.count))
        out.u32(UInt32(mesh.triangles.count))
        for f in mesh.triangles {
            let a = turned(mesh.positions[Int(f.x)]), b = turned(mesh.positions[Int(f.y)]), c = turned(mesh.positions[Int(f.z)])
            let n = cross(b - a, c - a), length = dot(n, n).squareRoot()
            for v in [length > 0 ? n / length : .zero, a * 1000, b * 1000, c * 1000] {
                for k in 0..<3 { out.appendLittleEndian(v[k]) }
            }
            out.u16(0)
        }
        return out
    }

    // MARK: Files

    /// Writes one file; `textured` for all formats but .stl, which needs `shape`.
    public static func write(_ textured: TexturedMesh?, shape: TriangleMesh, format: MeshFormat, to url: URL) throws {
        guard format.hasTexture, let textured else { return try stl(shape).write(to: url, options: .atomic) }
        let textures = textured.pages.map(jpeg)
        switch format {
        case .glb: try glb(textured, textures: textures).write(to: url, options: .atomic)
        case .usdz:
            let names = textures.indices.map { "textures/textur_\($0 + 1).jpg" }
            var files = [ZipWriter.Entry(path: "scan.usda", source: .data(usda(textured, textures: names)))]
            files += zip(names, textures).map { ZipWriter.Entry(path: $0, source: .data($1)) }
            try ZipWriter.zip(files, to: url, usdz: true)
        case .obj, .stl:
            // Fixed names without spaces: some programs stumble over them in .mtl files.
            let folder = url.deletingPathExtension().lastPathComponent, names = textures.indices.map { "textur_\($0 + 1).jpg" }
            var files = [ZipWriter.Entry(path: "\(folder)/modell.obj", source: .data(obj(textured, library: "modell.mtl"))),
                         ZipWriter.Entry(path: "\(folder)/modell.mtl", source: .data(mtl(names)))]
            files += zip(names, textures).map { ZipWriter.Entry(path: "\(folder)/\($0)", source: .data($1)) }
            try ZipWriter.zip(files, to: url)
        }
    }

    // MARK: Helpers

    static func bounds(_ points: [SIMD3<Float>]) -> (min: SIMD3<Float>, max: SIMD3<Float>) {
        var lo = SIMD3<Float>(repeating: .infinity), hi = -lo
        for p in points {
            lo = SIMD3(min(lo.x, p.x), min(lo.y, p.y), min(lo.z, p.z))
            hi = SIMD3(max(hi.x, p.x), max(hi.y, p.y), max(hi.z, p.z))
        }
        return (lo, hi)
    }

    private static func numbers(_ v: SIMD3<Float>) -> [Double] { [Double(v.x), Double(v.y), Double(v.z)] }

    private static func append(_ values: [SIMD3<Float>], to data: inout Data) { append(values.flatMap { [$0.x, $0.y, $0.z] }, to: &data) }

    // All platforms of this package are little endian.
    private static func append<T>(_ values: [T], to data: inout Data) { values.withUnsafeBytes { data.append(contentsOf: $0) } }

    /// Builds large text files; `String(format:)` is far too slow for millions of numbers.
    struct Text {
        var bytes: [UInt8] = []

        mutating func add(_ s: String) { bytes.append(contentsOf: s.utf8) }

        mutating func int(_ value: Int) {
            var v = value.magnitude, digits: [UInt8] = []
            repeat {
                digits.append(48 + UInt8(v % 10))
                v /= 10
            } while v > 0
            if value < 0 { bytes.append(45) }
            bytes.append(contentsOf: digits.reversed())
        }

        /// Fixed number of decimals, without trailing zeros.
        mutating func number(_ value: Float, _ decimals: Int) {
            var scale = 1
            for _ in 0..<decimals { scale *= 10 }
            guard value.isFinite else { return bytes.append(48) }
            let scaled = Int((Double(value) * Double(scale)).rounded()), whole = Int(scaled.magnitude)
            if scaled < 0 { bytes.append(45) }
            int(whole / scale)
            var rest = whole % scale
            guard rest > 0 else { return }
            bytes.append(46)
            while rest > 0 {
                scale /= 10
                bytes.append(48 + UInt8(rest / scale))
                rest %= scale
            }
        }

        mutating func tuple(_ values: [Float], _ decimals: Int) {
            bytes.append(40)
            for (i, v) in values.enumerated() {
                if i > 0 { bytes.append(contentsOf: [44, 32]) }
                number(v, decimals)
            }
            bytes.append(41)
        }

        mutating func line(_ key: String, _ values: [Float], _ decimals: Int) {
            add(key)
            for v in values {
                bytes.append(32)
                number(v, decimals)
            }
            bytes.append(10)
        }

        mutating func list(_ count: Int, _ item: (inout Text, Int) -> Void) {
            for i in 0..<count {
                if i > 0 { bytes.append(contentsOf: [44, 32]) }
                item(&self, i)
            }
        }
    }
}
