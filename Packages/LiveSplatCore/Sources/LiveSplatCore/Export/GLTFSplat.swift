// Binary glTF (.glb) with KHR_gaussian_splatting, written against the
// ratified extension text (KhronosGroup/glTF, Dec 2026):
// - one POINTS primitive, attributes POSITION, KHR_gaussian_splatting:ROTATION
//   (unit quaternion x, y, z, w), :SCALE (linear), :OPACITY (linear 0...1),
//   :SH_DEGREE_0_COEF_0 and the higher bands per coefficient, all float32;
// - kernel "ellipse", colorSpace "srgb_rec709_display" (our colors are
//   trained against sRGB camera images);
// - COLOR_0 as fallback for point-cloud viewers, linear RGB plus opacity.
// glTF is Y up and right-handed like LiveSplat (RUB), so nothing is converted.
// The SH basis and sign convention match 3DGS, coefficients are copied.

import Foundation

public enum GLTFSplat {
    public static let extensionName = "KHR_gaussian_splatting"

    public static func writeGLB(_ input: GaussianCloud, generator: String = "LiveSplat") -> Data {
        let cloud = input.truncatingSH(to: 3)
        let n = cloud.count
        var bin = Data()
        var bufferViews: [[String: Any]] = []
        var accessors: [[String: Any]] = []

        /// Appends one tightly packed float attribute and returns its accessor index.
        func attribute(_ type: String, _ components: Int, minMax: Bool = false, _ value: (Int, Int) -> Float) -> Int {
            while bin.count % 4 != 0 { bin.append(0) }
            let offset = bin.count
            var floats = [Float](repeating: 0, count: n * components)
            for i in 0..<n {
                for c in 0..<components { floats[i * components + c] = value(i, c) }
            }
            floats.withUnsafeBytes { raw in
                // glTF is little endian, as are all Apple and Linux targets.
                bin.append(contentsOf: raw.bindMemory(to: UInt8.self))
            }
            bufferViews.append(["buffer": 0, "byteOffset": offset, "byteLength": n * components * 4, "target": 34962])
            var accessor: [String: Any] = ["bufferView": bufferViews.count - 1, "componentType": 5126, "count": n, "type": type]
            if minMax {
                var lo = [Float](repeating: .infinity, count: components), hi = [Float](repeating: -.infinity, count: components)
                for i in 0..<n {
                    for c in 0..<components {
                        lo[c] = min(lo[c], floats[i * components + c])
                        hi[c] = max(hi[c], floats[i * components + c])
                    }
                }
                if n == 0 { lo = .init(repeating: 0, count: components); hi = lo }
                accessor["min"] = lo.map(Double.init)
                accessor["max"] = hi.map(Double.init)
            }
            accessors.append(accessor)
            return accessors.count - 1
        }

        var attributes: [String: Int] = [:]
        attributes["POSITION"] = attribute("VEC3", 3, minMax: true) { i, c in cloud.positions[i * 3 + c] }
        attributes["COLOR_0"] = attribute("VEC4", 4) { i, c in
            if c == 3 { return cloud.opacity(i) }
            let srgb = min(1, max(0, cloud.shDC[i * 3 + c] * GaussianCloud.shC0 + 0.5))
            return linear(fromSRGB: srgb)
        }
        attributes["\(extensionName):ROTATION"] = attribute("VEC4", 4) { i, c in
            let q = cloud.rotation(i)
            let length = (q * q).sum().squareRoot()
            return length > 0 ? q[c] / length : (c == 3 ? 1 : 0)
        }
        attributes["\(extensionName):SCALE"] = attribute("VEC3", 3) { i, c in exp(cloud.logScales[i * 3 + c]) }
        attributes["\(extensionName):OPACITY"] = attribute("SCALAR", 1) { i, _ in cloud.opacity(i) }
        attributes["\(extensionName):SH_DEGREE_0_COEF_0"] = attribute("VEC3", 3) { i, c in cloud.shDC[i * 3 + c] }
        let rest = cloud.restCoefficients
        var k = 0
        for degree in 1...max(1, cloud.shDegree) where degree <= cloud.shDegree {
            for coefficient in 0..<(2 * degree + 1) {
                let index = k
                attributes["\(extensionName):SH_DEGREE_\(degree)_COEF_\(coefficient)"] = attribute("VEC3", 3) { i, c in
                    cloud.shRest[(i * rest + index) * 3 + c]
                }
                k += 1
            }
        }

        let json: [String: Any] = [
            "asset": ["version": "2.0", "generator": generator],
            "extensionsUsed": [extensionName],
            "scene": 0,
            "scenes": [["nodes": [0]]],
            "nodes": [["mesh": 0, "name": "splats"]],
            "meshes": [["primitives": [[
                "attributes": attributes,
                "mode": 0,
                "extensions": [extensionName: [
                    "kernel": "ellipse",
                    "colorSpace": "srgb_rec709_display",
                    "projection": "perspective",
                    "sortingMethod": "cameraDistance",
                ]],
            ]]]],
            "buffers": [["byteLength": bin.count]],
            "bufferViews": bufferViews,
            "accessors": accessors,
        ]
        var jsonData = (try? JSONSerialization.data(withJSONObject: json, options: [.sortedKeys])) ?? Data()
        while jsonData.count % 4 != 0 { jsonData.append(0x20) }
        while bin.count % 4 != 0 { bin.append(0) }

        var glb = Data()
        func u32(_ v: Int) { withUnsafeBytes(of: UInt32(v).littleEndian) { glb.append(contentsOf: $0) } }
        u32(0x4654_6C67) // "glTF"
        u32(2)
        u32(12 + 8 + jsonData.count + 8 + bin.count)
        u32(jsonData.count)
        u32(0x4E4F_534A) // "JSON"
        glb.append(jsonData)
        u32(bin.count)
        u32(0x004E_4942) // "BIN\0"
        glb.append(bin)
        return glb
    }

    static func linear(fromSRGB c: Float) -> Float {
        c <= 0.040_45 ? c / 12.92 : pow((c + 0.055) / 1.055, 2.4)
    }

    /// Reads a .glb written by `writeGLB` (float attributes only), for tests
    /// and for opening exported files in the viewer.
    public static func readGLB(_ data: Data) throws -> GaussianCloud {
        let bytes = [UInt8](data)
        func u32(_ o: Int) -> Int { Int(UInt32(bytes[o]) | UInt32(bytes[o + 1]) << 8 | UInt32(bytes[o + 2]) << 16 | UInt32(bytes[o + 3]) << 24) }
        guard bytes.count >= 20, u32(0) == 0x4654_6C67 else { throw GLTFError.invalid("not a .glb file") }
        let jsonLength = u32(12)
        guard u32(16) == 0x4E4F_534A, 20 + jsonLength + 8 <= bytes.count else { throw GLTFError.invalid("missing JSON chunk") }
        let binStart = 20 + jsonLength + 8
        guard let json = try JSONSerialization.jsonObject(with: Data(bytes[20..<(20 + jsonLength)])) as? [String: Any],
              let meshes = json["meshes"] as? [[String: Any]],
              let primitive = (meshes.first?["primitives"] as? [[String: Any]])?.first,
              let attributes = primitive["attributes"] as? [String: Int],
              let accessors = json["accessors"] as? [[String: Any]],
              let views = json["bufferViews"] as? [[String: Any]] else {
            throw GLTFError.invalid("no splat primitive")
        }
        guard (primitive["extensions"] as? [String: Any])?[extensionName] != nil else {
            throw GLTFError.invalid("no \(extensionName) primitive")
        }
        func floats(_ semantic: String, _ components: Int) throws -> [Float] {
            guard let index = attributes[semantic], index < accessors.count,
                  let viewIndex = accessors[index]["bufferView"] as? Int, viewIndex < views.count,
                  accessors[index]["componentType"] as? Int == 5126,
                  let count = accessors[index]["count"] as? Int else {
                throw GLTFError.invalid("attribute \(semantic) missing or not float")
            }
            let start = binStart + (views[viewIndex]["byteOffset"] as? Int ?? 0) + (accessors[index]["byteOffset"] as? Int ?? 0)
            let length = count * components * 4
            guard start + length <= bytes.count else { throw GLTFError.invalid("attribute \(semantic) out of range") }
            return bytes[start..<(start + length)].withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        }
        let positions = try floats("POSITION", 3)
        let n = positions.count / 3
        var degree = 0
        while degree < 3, attributes["\(extensionName):SH_DEGREE_\(degree + 1)_COEF_0"] != nil { degree += 1 }
        var cloud = GaussianCloud(count: n, shDegree: degree)
        cloud.positions = positions
        cloud.rotations = try floats("\(extensionName):ROTATION", 4)
        cloud.logScales = try floats("\(extensionName):SCALE", 3).map { log(max($0, 1e-12)) }
        cloud.logitOpacities = try floats("\(extensionName):OPACITY", 1).map { GaussianCloud.logit(min(max($0, 1e-6), 1 - 1e-6)) }
        cloud.shDC = try floats("\(extensionName):SH_DEGREE_0_COEF_0", 3)
        let rest = cloud.restCoefficients
        var k = 0
        for d in 0..<degree {
            for coefficient in 0..<(2 * (d + 1) + 1) {
                let values = try floats("\(extensionName):SH_DEGREE_\(d + 1)_COEF_\(coefficient)", 3)
                for i in 0..<n {
                    for c in 0..<3 { cloud.shRest[(i * rest + k) * 3 + c] = values[i * 3 + c] }
                }
                k += 1
            }
        }
        return cloud
    }
}

public enum GLTFError: Error, CustomStringConvertible {
    case invalid(String)
    public var description: String {
        switch self { case .invalid(let why): return "invalid glTF: \(why)" }
    }
}
