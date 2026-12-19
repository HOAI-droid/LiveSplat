import Foundation
import Testing
@testable import LiveSplatCore

@Suite struct SplatExportTests {
    // MARK: gzip

    @Test func gzipRoundTrips() throws {
        var rng = SplitMix(seed: 3)
        let random = (0..<70_000).map { _ in UInt8(truncatingIfNeeded: rng.next()) }
        let repetitive = (0..<100_000).map { UInt8(($0 / 7) % 13) }
        let mixed = Array(random.prefix(5000)) + repetitive + Array(random.prefix(40000)) + [1, 2, 3]
        for input in [[], [42], random, repetitive, mixed] {
            let packed = Deflate.gzip(input)
            #expect(try Inflate.gunzip(Data(packed)) == input)
        }
        #expect(Deflate.gzip(repetitive).count < repetitive.count / 20)
        #expect(Deflate.gzip(random).count < random.count + random.count / 8 + 64)
    }

    // MARK: spz

    @Test func spzRoundTripsWithinQuantization() throws {
        var cloud = randomCloud(300, degree: 3, seed: 5)
        for k in cloud.positions.indices { cloud.positions[k] *= 3 } // up to 15 m
        for k in cloud.logScales.indices { cloud.logScales[k] = min(5, max(-9.9, cloud.logScales[k])) }
        for k in cloud.shDC.indices { cloud.shDC[k] = min(3, max(-3, cloud.shDC[k])) }
        let back = try SPZ.read(SPZ.write(cloud))
        #expect(back.count == cloud.count && back.shDegree == 3)
        for i in 0..<cloud.count {
            for a in 0..<3 {
                #expect(abs(back.positions[i * 3 + a] - cloud.positions[i * 3 + a]) <= 0.5 / 4096 + 1e-6)
                #expect(abs(back.logScales[i * 3 + a] - cloud.logScales[i * 3 + a]) <= 0.5 / 16 + 1e-5)
                #expect(abs(back.baseColor(i)[a] - cloud.baseColor(i)[a]) < 0.01)
            }
            #expect(abs(back.opacity(i) - cloud.opacity(i)) <= 0.5 / 255 + 1e-4)
            let dot = abs((back.rotation(i) * cloud.rotation(i)).sum())
            #expect(dot > 0.999, "rotation \(i): |q.q'| = \(dot)")
            let n = cloud.restCoefficients
            for k in 0..<n {
                // Reference quantization: round to 1/128, then to the bucket.
                let tolerance: Float = (k < 3 ? 4.5 : 8.5) / 128 + 1e-4
                for c in 0..<3 {
                    let o = (i * n + k) * 3 + c
                    #expect(abs(back.shRest[o] - min(127 / 128, cloud.shRest[o])) <= tolerance)
                }
            }
        }
    }

    @Test func spzRotationPackingIsInverse() {
        var rng = SplitMix(seed: 9)
        for _ in 0..<1000 {
            var q = SIMD4<Float>(rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1))
            q /= (q * q).sum().squareRoot()
            let packed = SPZ.packSmallestThree(q)
            var bytes = [UInt8](repeating: 0, count: 4)
            for k in 0..<4 { bytes[k] = UInt8(truncatingIfNeeded: packed >> (8 * UInt32(k))) }
            let back = SPZ.unpackSmallestThree(bytes, 0)
            #expect(abs((back * q).sum()) > 0.9995)
        }
    }

    // MARK: glTF

    @Test func glbFollowsTheExtensionAndRoundTrips() throws {
        let cloud = randomCloud(50, degree: 2, seed: 8)
        let glb = GLTFSplat.writeGLB(cloud)
        #expect(glb.count % 4 == 0)
        let bytes = [UInt8](glb)
        func u32(_ o: Int) -> Int { Int(UInt32(bytes[o]) | UInt32(bytes[o + 1]) << 8 | UInt32(bytes[o + 2]) << 16 | UInt32(bytes[o + 3]) << 24) }
        #expect(u32(0) == 0x4654_6C67 && u32(4) == 2 && u32(8) == glb.count)
        let json = try #require(JSONSerialization.jsonObject(with: Data(bytes[20..<(20 + u32(12))])) as? [String: Any])
        #expect((json["extensionsUsed"] as? [String]) == ["KHR_gaussian_splatting"])
        let primitive = try #require(((json["meshes"] as? [[String: Any]])?.first?["primitives"] as? [[String: Any]])?.first)
        #expect(primitive["mode"] as? Int == 0)
        let ext = try #require((primitive["extensions"] as? [String: Any])?["KHR_gaussian_splatting"] as? [String: String])
        #expect(ext["kernel"] == "ellipse" && ext["colorSpace"] == "srgb_rec709_display")
        let attributes = try #require(primitive["attributes"] as? [String: Int])
        #expect(attributes.count == 1 + 1 + 4 + 3 + 5) // POSITION, COLOR_0, rot/scale/opacity/SH0, band 1, band 2
        #expect(attributes["KHR_gaussian_splatting:SH_DEGREE_2_COEF_4"] != nil)
        let accessors = try #require(json["accessors"] as? [[String: Any]])
        #expect(accessors[attributes["POSITION"]!]["min"] != nil)

        let back = try GLTFSplat.readGLB(glb)
        #expect(back.count == cloud.count && back.shDegree == 2)
        #expect(back.positions == cloud.positions && back.shDC == cloud.shDC && back.shRest == cloud.shRest)
        for i in 0..<cloud.count {
            #expect(abs(back.opacity(i) - cloud.opacity(i)) < 1e-5)
            #expect(abs((back.rotation(i) * cloud.rotation(i)).sum()) > 0.99999)
            for a in 0..<3 { #expect(abs(back.logScales[i * 3 + a] - cloud.logScales[i * 3 + a]) < 1e-4) }
        }
    }

    // MARK: Alignment

    @Test func turningKeepsEveryViewIncludingSH() {
        let cloud = randomCloud(40, degree: 3, seed: 11)
        let alignment = SceneAlignment(yaw: 0.7, translation: [0.3, -1.2, 2], floorHeight: nil, wallConfidence: 1)
        let turned = cloud.aligned(alignment)
        for camera in [SIMD3<Float>(8, 1, 3), SIMD3<Float>(-4, 6, -9), SIMD3<Float>(0, -7, 2)] {
            for i in 0..<cloud.count {
                let before = SphericalHarmonics.color(cloud: cloud, index: i, cameraPosition: camera)
                let after = SphericalHarmonics.color(cloud: turned, index: i, cameraPosition: alignment.apply(camera))
                let d = before - after
                #expect(max(abs(d.x), abs(d.y), abs(d.z)) < 1e-4, "splat \(i): \(before) vs \(after)")
            }
        }
        // Covariance turns with the positions: the main axis follows the turn.
        for i in 0..<cloud.count {
            let (n0, _) = SceneAlignment.normalAndArea(cloud, i)
            let (n1, _) = SceneAlignment.normalAndArea(turned, i)
            let expected = alignment.apply(n0) - alignment.apply(.zero)
            #expect(abs(abs((expected * n1).sum()) - 1) < 1e-4)
        }
    }

    /// Room 4 x 3 m turned by 20°, floor 1.4 m below the ARKit origin.
    static func syntheticRoom(yaw: Float, floor: Float) -> GaussianCloud {
        var rng = SplitMix(seed: 21)
        var disks: [(SIMD3<Float>, SIMD3<Float>)] = [] // position, normal
        for _ in 0..<1500 { disks.append(([rng.uniform(-2, 2), floor, rng.uniform(-1.5, 1.5)], [0, 1, 0])) }
        for _ in 0..<800 { disks.append(([rng.uniform(-2, 2), floor + 2.5, rng.uniform(-1.5, 1.5)], [0, -1, 0])) }
        for _ in 0..<200 { disks.append(([rng.uniform(-0.5, 0.5), floor + 0.75, rng.uniform(-0.4, 0.4)], [0, 1, 0])) } // table
        for _ in 0..<30 { disks.append(([rng.uniform(-2, 2), floor - rng.uniform(0.1, 0.5), rng.uniform(-1.5, 1.5)], [0, 1, 0])) } // noise
        for _ in 0..<600 {
            let x: Float = rng.next() % 2 == 0 ? -2 : 2
            disks.append(([x, floor + rng.uniform(0, 2.5), rng.uniform(-1.5, 1.5)], [x < 0 ? 1 : -1, 0, 0]))
            let z: Float = rng.next() % 2 == 0 ? -1.5 : 1.5
            disks.append(([rng.uniform(-2, 2), floor + rng.uniform(0, 2.5), z], [0, 0, z < 0 ? 1 : -1]))
        }
        let turn = SceneAlignment(yaw: yaw, translation: [0.4, 0, -0.7], floorHeight: nil, wallConfidence: 1)
        var cloud = GaussianCloud(count: disks.count, shDegree: 0)
        for (i, (p, n)) in disks.enumerated() {
            let q = turn.apply(p)
            for a in 0..<3 { cloud.positions[i * 3 + a] = q[a] }
            // Disk: smallest axis along the normal. Local z -> n via the shortest arc.
            let nn = turn.apply(n) - turn.apply(.zero)
            let z = SIMD3<Float>(0, 0, 1)
            let axis = SIMD3(z.y * nn.z - z.z * nn.y, z.z * nn.x - z.x * nn.z, z.x * nn.y - z.y * nn.x)
            var r = SIMD4<Float>(axis, 1 + (z * nn).sum())
            if (r * r).sum() < 1e-8 { r = [1, 0, 0, 0] }
            r /= (r * r).sum().squareRoot()
            for k in 0..<4 { cloud.rotations[i * 4 + k] = r[k] }
            cloud.logScales[i * 3] = log(0.05)
            cloud.logScales[i * 3 + 1] = log(0.05)
            cloud.logScales[i * 3 + 2] = log(0.002)
            cloud.logitOpacities[i] = 2
        }
        return cloud
    }

    @Test func alignmentFindsFloorAndWalls() {
        let yaw: Float = 20 * .pi / 180
        let room = Self.syntheticRoom(yaw: yaw, floor: -1.4)
        let alignment = SceneAlignment.estimate(room)
        #expect(abs((alignment.floorHeight ?? 99) + 1.4) < 0.02)
        #expect(alignment.wallConfidence > 0.9)
        // The alignment undoes the turn, up to a multiple of 90°.
        let residual = remainder(alignment.yaw + yaw, Float.pi / 2)
        #expect(abs(residual) < 0.01, "yaw \(alignment.yaw)")
        let aligned = room.aligned(alignment)
        var floorHeights: [Float] = []
        for i in 0..<aligned.count {
            let (n, _) = SceneAlignment.normalAndArea(aligned, i)
            if abs(n.y) > 0.9 { continue }
            #expect(max(abs(n.x), abs(n.z)) > 0.999, "wall normal \(n)")
        }
        for i in 0..<1500 { floorHeights.append(aligned.position(i).y) }
        #expect(floorHeights.allSatisfy { abs($0) < 0.02 })
        let b = aligned.bounds!
        #expect(abs(b.min.x + b.max.x) < 0.2 && abs(b.min.z + b.max.z) < 0.2)
    }

    @Test func tappedWallOverridesTheAutomatic() throws {
        let yaw: Float = 20 * .pi / 180
        let room = Self.syntheticRoom(yaw: yaw, floor: -1.4)
        // A wall splat of the room (the generator alternates X and Z walls after floor, ceiling, table, noise).
        let wallIndex = 1500 + 800 + 200 + 30
        let n = try #require(SceneAlignment.wallNormal(room, splat: wallIndex))
        #expect(abs(n.y) < 1e-6)
        #expect(SceneAlignment.wallNormal(room, splat: 0) == nil) // floor splat
        let alignment = SceneAlignment.estimate(room, wallNormal: n)
        #expect(abs(remainder(alignment.yaw + yaw, Float.pi / 2)) < 1e-4)
        // A different wall direction wins over the automatic one.
        let turned = SceneAlignment.estimate(room, wallNormal: [cos(0.3), 0, sin(0.3)])
        #expect(abs(turned.yaw - 0.3) < 1e-5)
    }

    @Test func noFlatSplatsMeansNoTurn() {
        var cloud = randomCloud(200, degree: 0, seed: 4)
        for k in cloud.logScales.indices { cloud.logScales[k] = log(0.01) } // round blobs
        let alignment = SceneAlignment.estimate(cloud)
        #expect(alignment.floorHeight == nil)
        #expect(alignment.yaw == 0)
    }

    // MARK: Thinning and export

    @Test func thinningKeepsTheMostVisible() {
        var cloud = GaussianCloud(count: 5, shDegree: 1)
        for i in 0..<5 {
            cloud.positions[i * 3] = Float(i)
            for a in 0..<3 { cloud.logScales[i * 3 + a] = log(0.01 * Float(i + 1)) }
        }
        cloud.logitOpacities = [0, 0, -9, 0, 0]
        let thin = cloud.thinned(to: 2)
        #expect(thin.count == 2 && thin.shDegree == 1)
        #expect(thin.positions[0] == 3 && thin.positions[3] == 4) // largest two, original order
        #expect(cloud.thinned(to: 10) == cloud)
    }

    @Test func exporterWritesEveryFormat() throws {
        let room = Self.syntheticRoom(yaw: 0.3, floor: -1.2)
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("export-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: directory) }
        for format in SplatExportFormat.allCases {
            let options = SplatExportOptions(format: format, plyAxes: .rub, align: true, maxSplats: 2000)
            let result = try SplatExporter.export(room, name: "room", to: directory, options: options)
            #expect(result.url.lastPathComponent == "room.\(format.rawValue)")
            #expect(result.splats == 2000)
            let back: GaussianCloud = switch format {
            case .ply: try GaussianPLY.read(contentsOf: result.url, axes: .rub)
            case .spz: try SPZ.read(contentsOf: result.url)
            case .glb: try GLTFSplat.readGLB(Data(contentsOf: result.url))
            }
            #expect(back.count == 2000)
            // Floor on Y = 0: nothing far below it.
            let ys = (0..<back.count).map { back.position($0).y }.sorted()
            #expect(ys[back.count / 50] > -0.03, "\(format): 2nd percentile \(ys[back.count / 50])")
        }
    }
}

@Suite struct ScanPlanesTests {
    @Test func floorAndWallsFromPlanes() {
        let turn: Float = 0.3
        let wall1 = SIMD3<Float>(cos(turn), 0, sin(turn))
        let wall2 = SIMD3<Float>(-sin(turn), 0, cos(turn))
        let planes = [
            ScanPlane(kind: .table, vertical: false, center: [0, 0.75, 0], normal: [0, 1, 0], extent: [1.2, 0.8]),
            ScanPlane(kind: .floor, vertical: false, center: [0, -1.4, 0], normal: [0, 1, 0], extent: [3, 4]),
            ScanPlane(kind: .wall, vertical: true, center: [2, 0, 0], normal: wall1, extent: [3, 2.5]),
            ScanPlane(kind: .wall, vertical: true, center: [0, 0, 2], normal: wall2, extent: [2, 2.5]),
        ]
        let a = ScanPlanes.alignment(planes)
        #expect(a.floorHeight == -1.4)
        #expect(abs(a.yaw! - turn) < 1e-4)
        #expect(a.wallConfidence > 0.99)
    }

    @Test func unclassifiedFloorIsTheLowestLargePlane() {
        let planes = [
            ScanPlane(kind: .none, vertical: false, center: [0, -0.2, 0], normal: [0, 1, 0], extent: [0.5, 0.5]),
            ScanPlane(kind: .none, vertical: false, center: [0, 0.7, 0], normal: [0, 1, 0], extent: [2, 2]),
            ScanPlane(kind: .none, vertical: false, center: [0, 0.0, 0], normal: [0, 1, 0], extent: [2, 2]),
            ScanPlane(kind: .none, vertical: false, center: [0, 2.5, 0], normal: [0, -1, 0], extent: [4, 4]),
        ]
        #expect(ScanPlanes.alignment(planes).floorHeight == 0)
        #expect(ScanPlanes.alignment(planes).yaw == nil)
    }

    @Test func planesOverrideSplatsButNotTheTappedWall() {
        let cloud = SplatExportTests.syntheticRoom(yaw: 0.2, floor: 0)
        let planes = [ScanPlane(kind: .floor, vertical: false, center: [0, -0.05, 0], normal: [0, 1, 0], extent: [3, 3]),
                      ScanPlane(kind: .wall, vertical: true, center: [0, 1, -2], normal: [sin(0.25), 0, cos(0.25)], extent: [3, 2])]
        let a = SceneAlignment.estimate(cloud, planes: planes)
        #expect(a.floorHeight == -0.05)
        #expect(abs(remainder(a.yaw + 0.25, Float.pi / 2)) < 1e-3, "\(a.yaw)")
        let tapped = SceneAlignment.estimate(cloud, wallNormal: [1, 0, 0], planes: planes)
        #expect(abs(tapped.yaw) < 1e-5)
    }

    @Test func roundTrip() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("planes-\(UInt32.random(in: 0...UInt32.max))")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let planes = ScanPlanes(planes: [ScanPlane(kind: .wall, vertical: true, center: [1, 2, 3], normal: [1, 0, 0], extent: [2, 3])])
        try planes.write(to: dir)
        #expect(ScanPlanes.load(near: dir.appendingPathComponent("instant_splats.ply")) == planes.planes)
        #expect(planes.planes[0].scaled(by: 2).center == [2, 4, 6])
    }
}
