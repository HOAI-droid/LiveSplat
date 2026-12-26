// Reads and writes 3DGS .ply files (the "Inria" layout used by the original
// implementation, gsplat, Nerfstudio, SuperSplat, Brush).
//
// Layout: binary little endian, one `vertex` element with float properties
//   x y z [nx ny nz] f_dc_0..2 f_rest_0..(3K-1) opacity scale_0..2 rot_0..3
// f_rest is channel-major (all red coefficients, then green, then blue);
// rot_0 is w. Property order is free when reading.
//
// Axes: 3DGS files use the COLMAP convention (RDF). Reading converts into
// LiveSplat's RUB, writing converts back, unless told otherwise.
//
// Plain colored point clouds (x y z red green blue) are read too and turned
// into small Gaussians, so scan start points can be shown in the viewer.

import Foundation

public enum PLYError: Error, CustomStringConvertible, Equatable {
    case notPLY
    case unsupportedFormat(String)
    case missingProperty(String)
    case truncated

    public var description: String {
        switch self {
        case .notPLY: return "not a PLY file"
        case .unsupportedFormat(let what): return "unsupported PLY: \(what)"
        case .missingProperty(let name): return "PLY vertex property '\(name)' missing"
        case .truncated: return "PLY file is truncated"
        }
    }
}

struct PLYHeader {
    enum ScalarType: String {
        case int8, uint8, int16, uint16, int32, uint32, float32, float64

        init?(plyName: String) {
            switch plyName {
            case "char", "int8": self = .int8
            case "uchar", "uint8": self = .uint8
            case "short", "int16": self = .int16
            case "ushort", "uint16": self = .uint16
            case "int", "int32": self = .int32
            case "uint", "uint32": self = .uint32
            case "float", "float32": self = .float32
            case "double", "float64": self = .float64
            default: return nil
            }
        }

        var size: Int {
            switch self {
            case .int8, .uint8: return 1
            case .int16, .uint16: return 2
            case .int32, .uint32, .float32: return 4
            case .float64: return 8
            }
        }
    }

    struct Property {
        var name: String
        var type: ScalarType
        var offset: Int
    }

    struct Element {
        var name: String
        var count: Int
        var properties: [Property] = []
        var stride: Int { properties.reduce(0) { $0 + $1.type.size } }
    }

    var elements: [Element]
    var dataOffset: Int
    var comments: [String] = []

    static func parse(_ data: Data) throws -> PLYHeader {
        let marker = Data("end_header".utf8)
        guard data.prefix(4) == Data("ply\n".utf8) || data.prefix(5) == Data("ply\r\n".utf8) else { throw PLYError.notPLY }
        guard let range = data.range(of: marker, in: 0..<min(data.count, 1 << 20)) else { throw PLYError.notPLY }
        var end = range.upperBound
        if end < data.count, data[end] == 0x0D { end += 1 }
        guard end < data.count, data[end] == 0x0A else { throw PLYError.truncated }
        end += 1
        let text = String(decoding: data[0..<range.lowerBound], as: UTF8.self)

        var elements: [Element] = []
        var comments: [String] = []
        var sawFormat = false
        for rawLine in text.split(whereSeparator: \.isNewline) {
            let parts = rawLine.split(separator: " ").map(String.init)
            guard let keyword = parts.first else { continue }
            switch keyword {
            case "format":
                guard parts.count >= 2, parts[1] == "binary_little_endian" else {
                    throw PLYError.unsupportedFormat("format \(parts.dropFirst().joined(separator: " "))")
                }
                sawFormat = true
            case "element":
                guard parts.count == 3, let count = Int(parts[2]), count >= 0 else { throw PLYError.unsupportedFormat(String(rawLine)) }
                elements.append(Element(name: parts[1], count: count))
            case "property":
                guard !elements.isEmpty else { throw PLYError.unsupportedFormat("property before element") }
                if parts.count >= 2, parts[1] == "list" {
                    throw PLYError.unsupportedFormat("list property in element '\(elements[elements.count - 1].name)'")
                }
                guard parts.count == 3, let type = ScalarType(plyName: parts[1]) else { throw PLYError.unsupportedFormat(String(rawLine)) }
                let offset = elements[elements.count - 1].stride
                elements[elements.count - 1].properties.append(Property(name: parts[2], type: type, offset: offset))
            case "comment":
                comments.append(parts.dropFirst().joined(separator: " "))
            default:
                continue // ply, obj_info
            }
        }
        guard sawFormat else { throw PLYError.unsupportedFormat("no format line") }
        return PLYHeader(elements: elements, dataOffset: end, comments: comments)
    }
}

public enum GaussianPLY {
    /// Reads a 3DGS .ply or a colored point cloud .ply.
    public static func read(_ input: Data, axes: AxisConvention = .rdf) throws -> GaussianCloud {
        let data = input.startIndex == 0 ? input : Data(input)
        let header = try PLYHeader.parse(data)
        guard let vertexIndex = header.elements.firstIndex(where: { $0.name == "vertex" }) else {
            throw PLYError.missingProperty("vertex element")
        }
        var offset = header.dataOffset
        for element in header.elements[..<vertexIndex] { offset += element.count * element.stride }
        let vertex = header.elements[vertexIndex]
        guard data.count >= offset + vertex.count * vertex.stride else { throw PLYError.truncated }

        let props = Dictionary(vertex.properties.map { ($0.name, $0) }, uniquingKeysWith: { a, _ in a })
        let n = vertex.count
        let stride = vertex.stride

        return try data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) -> GaussianCloud in
            let base = offset
            func column(_ name: String) throws -> [Float] {
                guard let p = props[name] else { throw PLYError.missingProperty(name) }
                return readColumn(raw, base: base, stride: stride, count: n, property: p)
            }

            if props["f_dc_0"] == nil {
                // Colored point cloud.
                let x = try column("x"), y = try column("y"), z = try column("z")
                let r = (try? column("red")) ?? .init(repeating: 200, count: n)
                let g = (try? column("green")) ?? .init(repeating: 200, count: n)
                let b = (try? column("blue")) ?? .init(repeating: 200, count: n)
                let isByte = props["red"].map { $0.type == .uint8 } ?? true
                let toByte: (Float) -> UInt8 = { v in UInt8(min(max(isByte ? v : v * 255, 0), 255)) }
                var points: [ColoredPoint] = []
                points.reserveCapacity(n)
                for i in 0..<n {
                    points.append(ColoredPoint(position: [x[i], y[i], z[i]], color: [toByte(r[i]), toByte(g[i]), toByte(b[i])]))
                }
                // Point clouds written by LiveSplat are already RUB; others follow `axes`.
                var cloud = GaussianCloud.fromPoints(points)
                let ownFile = header.comments.contains { $0.hasPrefix("LiveSplat") }
                cloud.convert(from: ownFile ? .rub : axes)
                return cloud
            }

            var restCount = 0
            while props["f_rest_\(restCount)"] != nil { restCount += 1 }
            guard restCount % 3 == 0 else { throw PLYError.unsupportedFormat("\(restCount) f_rest properties") }
            let perChannel = restCount / 3
            guard let degree = (0...4).first(where: { GaussianCloud.restCoefficients(forDegree: $0) == perChannel }) else {
                throw PLYError.unsupportedFormat("\(perChannel) SH coefficients per channel")
            }

            // Row by row: one pass over the file (column reads would stream
            // the whole file once per property).
            var names = ["x", "y", "z", "scale_0", "scale_1", "scale_2", "f_dc_0", "f_dc_1", "f_dc_2",
                         "rot_0", "rot_1", "rot_2", "rot_3", "opacity"]
            names += (0..<restCount).map { "f_rest_\($0)" }
            let fields = try names.map { name -> PLYHeader.Property in
                guard let p = props[name] else { throw PLYError.missingProperty(name) }
                return p
            }
            var cloud = GaussianCloud(count: n, shDegree: degree)
            var row = [Float](repeating: 0, count: fields.count)
            cloud.positions.withUnsafeMutableBufferPointer { pos in
            cloud.logScales.withUnsafeMutableBufferPointer { scl in
            cloud.shDC.withUnsafeMutableBufferPointer { dc in
            cloud.rotations.withUnsafeMutableBufferPointer { rot in
            cloud.logitOpacities.withUnsafeMutableBufferPointer { op in
            cloud.shRest.withUnsafeMutableBufferPointer { rest in
                for i in 0..<n {
                    let rowStart = base + i * stride
                    for (f, p) in fields.enumerated() { row[f] = readValue(raw, at: rowStart + p.offset, type: p.type) }
                    for a in 0..<3 {
                        pos[i * 3 + a] = row[a]
                        scl[i * 3 + a] = row[3 + a]
                        dc[i * 3 + a] = row[6 + a]
                    }
                    // rot_0 is w; internal order is (x, y, z, w). Normalized here.
                    var q = SIMD4<Float>(row[10], row[11], row[12], row[9])
                    let length = (q * q).sum().squareRoot()
                    q = length > 0 ? q / length : SIMD4(0, 0, 0, 1)
                    for k in 0..<4 { rot[i * 4 + k] = q[k] }
                    op[i] = row[13]
                    // File: channel-major f_rest; internal: coefficient-major, color inner.
                    for c in 0..<3 {
                        for k in 0..<perChannel { rest[(i * perChannel + k) * 3 + c] = row[14 + c * perChannel + k] }
                    }
                }
            }}}}}}
            cloud.convert(from: axes)
            return cloud
        }
    }

    public static func read(contentsOf url: URL, axes: AxisConvention = .rdf) throws -> GaussianCloud {
        try read(Data(contentsOf: url, options: .mappedIfSafe), axes: axes)
    }

    /// The standard 3DGS layout (with zero normals, as the reference does).
    public static func write(_ cloud: GaussianCloud, axes: AxisConvention = .rdf) -> Data {
        var data = Data()
        data.reserveCapacity(4096 + cloud.count * (17 + cloud.restCoefficients * 3) * 4)
        parts(cloud, axes: axes) { data.append($0) }
        return data
    }

    /// The same straight into a file: needs no memory for a second copy.
    /// An existing file is replaced once the new one is complete.
    public static func write(_ cloud: GaussianCloud, to url: URL, axes: AxisConvention = .rdf) throws {
        let part = url.appendingPathExtension("part")
        guard FileManager.default.createFile(atPath: part.path, contents: nil) else { throw CocoaError(.fileWriteUnknown) }
        do {
            let file = try FileHandle(forWritingTo: part)
            defer { try? file.close() }
            try parts(cloud, axes: axes) { try file.write(contentsOf: $0) }
            try file.synchronize()
        } catch {
            try? FileManager.default.removeItem(at: part)
            throw error
        }
        guard rename(part.path, url.path) == 0 else {
            try? FileManager.default.removeItem(at: part)
            throw CocoaError(.fileWriteUnknown)
        }
    }

    /// Header, then the splats in pieces.
    private static func parts(_ cloud: GaussianCloud, axes: AxisConvention, _ add: (Data) throws -> Void) rethrows {
        let n = cloud.count, rest = cloud.restCoefficients
        var names = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"]
        names += (0..<(rest * 3)).map { "f_rest_\($0)" }
        names += ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
        var header = "ply\nformat binary_little_endian 1.0\nelement vertex \(n)\n"
        for name in names { header += "property float \(name)\n" }
        header += "end_header\n"
        try add(Data(header.utf8))

        let width = names.count, piece = 32_768
        for from in stride(from: 0, to: n, by: piece) {
            let m = min(piece, n - from)
            var c = GaussianCloud(count: m, shDegree: cloud.shDegree)
            c.positions = Array(cloud.positions[(from * 3)..<((from + m) * 3)])
            c.logScales = Array(cloud.logScales[(from * 3)..<((from + m) * 3)])
            c.rotations = Array(cloud.rotations[(from * 4)..<((from + m) * 4)])
            c.logitOpacities = Array(cloud.logitOpacities[from..<(from + m)])
            c.shDC = Array(cloud.shDC[(from * 3)..<((from + m) * 3)])
            c.shRest = Array(cloud.shRest[(from * rest * 3)..<((from + m) * rest * 3)])
            c.convert(from: axes) // the YZ flip is its own inverse
            var floats = [Float](repeating: 0, count: m * width)
            for i in 0..<m {
                var o = i * width
                for a in 0..<3 { floats[o + a] = c.positions[i * 3 + a] }
                o += 6
                for a in 0..<3 { floats[o + a] = c.shDC[i * 3 + a] }
                o += 3
                for channel in 0..<3 {
                    for k in 0..<rest { floats[o + channel * rest + k] = c.shRest[(i * rest + k) * 3 + channel] }
                }
                o += rest * 3
                floats[o] = c.logitOpacities[i]
                for a in 0..<3 { floats[o + 1 + a] = c.logScales[i * 3 + a] }
                floats[o + 4] = c.rotations[i * 4 + 3]
                for a in 0..<3 { floats[o + 5 + a] = c.rotations[i * 4 + a] }
            }
            // All Apple and Linux targets are little endian.
            try add(floats.withUnsafeBytes { Data($0) })
        }
    }

    @inline(__always)
    private static func readValue(_ raw: UnsafeRawBufferPointer, at: Int, type: PLYHeader.ScalarType) -> Float {
        switch type {
        case .float32: return Float(bitPattern: UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: at, as: UInt32.self)))
        case .float64: return Float(Double(bitPattern: UInt64(littleEndian: raw.loadUnaligned(fromByteOffset: at, as: UInt64.self))))
        case .uint8: return Float(raw[at])
        case .int8: return Float(Int8(bitPattern: raw[at]))
        case .uint16: return Float(UInt16(littleEndian: raw.loadUnaligned(fromByteOffset: at, as: UInt16.self)))
        case .int16: return Float(Int16(littleEndian: raw.loadUnaligned(fromByteOffset: at, as: Int16.self)))
        case .uint32: return Float(UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: at, as: UInt32.self)))
        case .int32: return Float(Int32(littleEndian: raw.loadUnaligned(fromByteOffset: at, as: Int32.self)))
        }
    }

    private static func readColumn(_ raw: UnsafeRawBufferPointer, base: Int, stride: Int, count: Int, property p: PLYHeader.Property) -> [Float] {
        var out = [Float](repeating: 0, count: count)
        var at = base + p.offset
        for i in 0..<count {
            out[i] = readValue(raw, at: at, type: p.type)
            at += stride
        }
        return out
    }
}
