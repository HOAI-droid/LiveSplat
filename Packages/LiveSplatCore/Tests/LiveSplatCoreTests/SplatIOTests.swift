import Foundation
import Testing
@testable import LiveSplatCore

func fixture(_ name: String) throws -> Data {
    let url = try #require(Bundle.module.url(forResource: "Fixtures/\(name)", withExtension: nil))
    return try Data(contentsOf: url)
}

func randomCloud(_ n: Int, degree: Int, seed: UInt64 = 1) -> GaussianCloud {
    var rng = SplitMix(seed: seed)
    var c = GaussianCloud(count: n, shDegree: degree)
    for i in 0..<n {
        for a in 0..<3 {
            c.positions[i * 3 + a] = rng.uniform(-5, 5)
            c.logScales[i * 3 + a] = rng.uniform(-6, -1)
            c.shDC[i * 3 + a] = rng.uniform(-2, 2)
        }
        var q = SIMD4<Float>(rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1))
        q /= (q * q).sum().squareRoot()
        for k in 0..<4 { c.rotations[i * 4 + k] = q[k] }
        c.logitOpacities[i] = rng.uniform(-4, 4)
    }
    for k in c.shRest.indices { c.shRest[k] = rng.uniform(-1, 1) }
    return c
}

struct SplitMix {
    var state: UInt64
    init(seed: UInt64) { state = seed }
    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
    mutating func uniform(_ lo: Float, _ hi: Float) -> Float {
        lo + (hi - lo) * Float(next() >> 40) / Float(1 << 24)
    }
}

@Suite struct GaussianCloudTests {
    @Test func flipIsInvolution() {
        let c = randomCloud(20, degree: 3)
        var f = c
        f.flipYZ()
        #expect(f != c)
        f.flipYZ()
        #expect(f == c)
    }

    @Test func flipKeepsCovarianceConsistent() {
        // Rotating the world by 180° about X must map each Gaussian's covariance
        // to M Σ M (M = diag(1, -1, -1)).
        var c = randomCloud(5, degree: 0)
        let before = (0..<5).map { Projection.covariance3D(scale: c.scale($0), rotation: c.rotation($0)) }
        c.flipYZ()
        for i in 0..<5 {
            let after = Projection.covariance3D(scale: c.scale(i), rotation: c.rotation(i))
            let m: [Float] = [1, -1, -1]
            for r in 0..<3 {
                for k in 0..<3 {
                    #expect(abs(after[r][k] - m[r] * m[k] * before[i][r][k]) < 1e-5)
                }
            }
        }
    }

    @Test func truncateSH() {
        let c = randomCloud(4, degree: 3)
        let t = c.truncatingSH(to: 1)
        #expect(t.isConsistent && t.shDegree == 1)
        #expect(t.shRest[0..<9] == c.shRest[0..<9])
        #expect(t.shRest[9..<18] == c.shRest[45..<54])
    }

    @Test func pointsBecomeGaussians() {
        let c = GaussianCloud.fromPoints([ColoredPoint(position: [1, 2, 3], color: [255, 0, 128])])
        #expect(c.isConsistent)
        let rgb = c.baseColor(0)
        #expect(abs(rgb.x - 1) < 1e-5 && abs(rgb.y) < 1e-5 && abs(rgb.z - 128.0 / 255) < 1e-5)
        #expect(abs(c.opacity(0) - 0.95) < 1e-5)
    }
}

@Suite struct GaussianPLYTests {
    @Test func roundTripAllDegrees() throws {
        for degree in 0...3 {
            let c = randomCloud(30, degree: degree, seed: UInt64(degree + 10))
            let back = try GaussianPLY.read(GaussianPLY.write(c))
            #expect(back.shDegree == degree)
            #expect(back.positions == c.positions && back.shRest == c.shRest && back.logitOpacities == c.logitOpacities)
            for k in c.rotations.indices { #expect(abs(back.rotations[k] - c.rotations[k]) < 1e-6) }
        }
    }

    @Test func writesInriaLayoutAndAxes() throws {
        var c = GaussianCloud(count: 1, shDegree: 1)
        c.positions = [1, 2, 3]
        c.shRest = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9] // coeff-major, color inner
        let data = GaussianPLY.write(c)
        let header = String(decoding: data.prefix(1000), as: UTF8.self)
        #expect(header.contains("property float f_rest_8\nproperty float opacity"))
        let body = data.suffix(26 * 4)
        let floats = body.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        #expect(Array(floats[0..<3]) == [1, -2, -3]) // RDF on disk
        // f_rest channel-major: red coeffs 0.1 0.4 0.7, then green, then blue.
        #expect(Array(floats[9..<18]).map { abs($0) } == [0.1, 0.4, 0.7, 0.2, 0.5, 0.8, 0.3, 0.6, 0.9])
        #expect(floats[22] == 1) // rot_0 = w
    }

    @Test func anyPropertyOrderAndDoubles() throws {
        var text = "ply\nformat binary_little_endian 1.0\ncomment test\nelement vertex 1\n"
        let names = ["rot_1", "opacity", "z", "scale_2", "f_dc_1", "x", "rot_3", "y", "f_dc_0", "scale_0", "rot_0", "f_dc_2", "scale_1", "rot_2"]
        for n in names { text += n == "x" ? "property double x\n" : "property float \(n)\n" }
        text += "end_header\n"
        var data = Data(text.utf8)
        let values: [String: Double] = ["x": 0.5, "y": 1, "z": 2, "rot_0": 2, "rot_1": 0, "rot_2": 0, "rot_3": 0, "opacity": 3, "f_dc_0": 0.1, "f_dc_1": 0.2, "f_dc_2": 0.3, "scale_0": -1, "scale_1": -2, "scale_2": -3]
        for n in names {
            if n == "x" { withUnsafeBytes(of: values[n]!) { data.append(contentsOf: $0) } } else { withUnsafeBytes(of: Float(values[n]!)) { data.append(contentsOf: $0) } }
        }
        let c = try GaussianPLY.read(data, axes: .rub)
        #expect(c.position(0) == [0.5, 1, 2])
        #expect(c.rotation(0) == [0, 0, 0, 1]) // normalized from w = 2
        #expect(c.logScales == [-1, -2, -3] && c.logitOpacities == [3])
    }

    @Test func readsLiveSplatPointCloudWithoutFlip() throws {
        let data = PLYWriter.pointCloud([ColoredPoint(position: [1, 2, 3], color: [10, 20, 30])])
        let c = try GaussianPLY.read(data)
        #expect(c.position(0) == [1, 2, 3])
    }

    @Test func rejectsAscii() {
        let data = Data("ply\nformat ascii 1.0\nelement vertex 0\nend_header\n".utf8)
        #expect(throws: PLYError.self) { try GaussianPLY.read(data) }
    }

    @Test func rejectsTruncated() {
        var data = GaussianPLY.write(randomCloud(3, degree: 0))
        data.removeLast(10)
        #expect(throws: PLYError.truncated) { try GaussianPLY.read(data) }
    }
}

@Suite struct InflateTests {
    @Test(arguments: ["text_l9", "text_l1", "empty", "multi", "fields"])
    func matchesPythonZlib(_ name: String) throws {
        let out = try Inflate.gunzip(fixture("inflate_\(name).gz"))
        #expect(out == [UInt8](try fixture("inflate_\(name).raw")))
    }

    @Test(arguments: ["random_l0", "random_l6"])
    func storedAndIncompressibleBlocks(_ name: String) throws {
        // gunzip verifies CRC32 and length against the gzip trailer.
        #expect(try Inflate.gunzip(fixture("inflate_\(name).gz")).count == 70000)
    }

    @Test func corruptionIsDetected() throws {
        var bytes = [UInt8](try fixture("inflate_text_l9.gz"))
        bytes[bytes.count - 9] ^= 0x55 // inside the deflate data or the CRC
        #expect(throws: (any Error).self) { try Inflate.gunzip(Data(bytes)) }
        #expect(throws: InflateError.notGzip) { try Inflate.gunzip(Data([1, 2, 3])) }
    }
}

@Suite struct SPZTests {
    struct Expected: Decodable {
        struct Point: Decodable {
            var position: [Float]
            var log_scale: [Float]
            var rotation_abs_dot_target: [Float]
            var opacity: Float
            var dc: [Float]
            var rest: [Float]
        }
        var version: Int
        var degree: Int
        var count: Int
        var points: [Point]
    }

    @Test(arguments: ["v3_sh1", "v2_sh0", "v3_sh3", "v4_sh1", "v4_sh3"])
    func decodesReferenceFixtures(_ name: String) throws {
        let all = try JSONDecoder().decode([String: Expected].self, from: fixture("spz_expected.json"))
        // The version 4 fixtures repackage the version 3 ones (make_zstd_fixtures.py).
        let expected = try #require(all[name.replacingOccurrences(of: "v4_", with: "v3_")])
        let cloud = try SPZ.read(fixture("\(name).spz"))
        #expect(cloud.count == expected.count && cloud.shDegree == expected.degree && cloud.isConsistent)
        for (i, p) in expected.points.enumerated() {
            for a in 0..<3 {
                #expect(abs(cloud.positions[i * 3 + a] - p.position[a]) < 1e-6)
                #expect(abs(cloud.logScales[i * 3 + a] - p.log_scale[a]) < 1e-5)
                #expect(abs(cloud.shDC[i * 3 + a] - p.dc[a]) < 1e-4)
            }
            #expect(abs(cloud.opacity(i) - p.opacity) < 1e-5)
            // Quaternions: same rotation up to sign, within the quantization.
            let q = cloud.rotation(i)
            let t = SIMD4<Float>(p.rotation_abs_dot_target[0], p.rotation_abs_dot_target[1], p.rotation_abs_dot_target[2], p.rotation_abs_dot_target[3])
            let tolerance: Float = expected.version >= 3 ? 2e-3 : 2e-2
            #expect(abs(abs((q * t).sum()) - 1) < tolerance, "\(name) #\(i): \(q) vs \(t)")
            #expect(abs((q * q).sum() - 1) < 1e-3)
            let n = cloud.restCoefficients * 3
            for k in 0..<n { #expect(abs(cloud.shRest[i * n + k] - p.rest[k]) < 1e-6) }
        }
    }

    @Test func version4RejectsBrokenFiles() {
        var header = Data([0x4E, 0x47, 0x53, 0x50, 4, 0, 0, 0])
        header.append(Data(count: 24))
        #expect(throws: SPZError.invalid("0 streams for SH degree 0")) { try SPZ.read(header) }
        #expect(throws: SPZError.notSPZ) { try SPZ.read(Data("hello".utf8)) }
    }

    @Test func smallestThreeKnownValue() {
        // Largest = w (index 3), x = +1/sqrt(2) magnitude 511, y, z = 0.
        let comp: UInt32 = (3 << 30) | (511 << 20)
        let bytes = withUnsafeBytes(of: comp.littleEndian) { Array($0) }
        let q = SPZ.unpackSmallestThree(bytes, 0)
        #expect(abs(q.x - 0.70710678) < 1e-6 && q.y == 0 && q.z == 0 && abs(q.w - 0.70710678) < 1e-6)
    }
}


@Suite struct ZstdTests {
    @Test(arguments: ["text", "random", "runs", "mixed", "empty"])
    func decodesReferenceFrames(_ name: String) throws {
        let raw = [UInt8](try fixture("zstd_\(name).raw"))
        for level in [1, 3, 19] {
            let decoded = try Zstd.decompress(fixture("zstd_\(name)_l\(level).zst"))
            #expect(decoded == raw, "\(name) level \(level): \(decoded.count) of \(raw.count) bytes")
        }
    }

    @Test func framesWithoutSizeAndSkippableFrames() throws {
        #expect(try Zstd.decompress(fixture("zstd_text_nosize.zst")) == [UInt8](fixture("zstd_text.raw")))
        #expect(try Zstd.decompress(fixture("zstd_two_frames.zst")) == [UInt8](fixture("zstd_two_frames.raw")))
    }

    @Test func rejectsGarbage() {
        #expect(throws: ZstdError.self) { try Zstd.decompress([0x28, 0xB5, 0x2F, 0xFD, 0x00]) }
        #expect(throws: ZstdError.self) { try Zstd.decompress([1, 2, 3, 4, 5]) }
    }

    @Test func spzVersion4MatchesVersion3() throws {
        for degree in ["sh1", "sh3"] {
            let v3 = try SPZ.read(fixture("v3_\(degree).spz"))
            let v4 = try SPZ.read(fixture("v4_\(degree).spz"))
            #expect(v3 == v4)
        }
    }
}
