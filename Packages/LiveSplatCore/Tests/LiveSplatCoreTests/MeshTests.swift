import Foundation
import Testing
@testable import LiveSplatCore

/// Mesh export (E75): shape, texture and files.
@Suite struct MeshTests {
    /// Flat mesh of n x n squares in the plane z = 0, normals towards +z.
    private func sheet(_ n: Int, size: Float = 1, bump: Float = 0) -> TriangleMesh {
        var rng = SplitMix(seed: 3), out = TriangleMesh()
        for y in 0...n { for x in 0...n {
            out.positions.append(SIMD3(Float(x) / Float(n) * size, Float(y) / Float(n) * size, rng.uniform(-bump, bump)))
        }}
        for y in 0..<n { for x in 0..<n {
            let a = Int32(y * (n + 1) + x), b = a + 1, c = a + Int32(n) + 1, d = c + 1
            out.triangles += [SIMD3(a, b, d), SIMD3(a, d, c)]
        }}
        return out
    }

    /// Depth of a ball at the origin.
    private func ball(_ camera: RenderCamera, radius: Float) -> DepthMap {
        let k = camera.intrinsics, eye = camera.position
        return DepthMap(width: k.width, height: k.height, meters: (0..<(k.width * k.height)).map { i in
            let d = camera.pose.rotate(k.unproject(u: Float(i % k.width) + 0.5, v: Float(i / k.width) + 0.5, depth: 1))
            let a = dot(d, d), b = dot(eye, d), c = dot(eye, eye) - radius * radius, root = b * b - a * c
            return root > 0 ? (-b - root.squareRoot()) / a : 0
        })
    }

    // MARK: Shape

    /// Depth maps from all sides give a closed ball of the right size, facing outwards.
    @Test func volumeBuildsABall() {
        let k = CameraIntrinsics(fx: 200, fy: 200, cx: 100, cy: 100, width: 200, height: 200)
        var volume = SurfaceVolume(voxel: 0.01, truncation: 0.04)
        for i in 0..<26 {
            let h = 1 - 2 * (Float(i) + 0.5) / 26, a = Float(i) * 2.4, r = (1 - h * h).squareRoot()
            let pose = Pose.lookAt(eye: SIMD3(r * cos(a), h, r * sin(a)), target: .zero)
            volume.add(ball(RenderCamera(pose: pose, intrinsics: k, near: 0.05), radius: 0.3), intrinsics: k, cameraToWorld: pose)
        }
        let mesh = volume.mesh().withoutCrumbs(area: 0.01)
        #expect(mesh.holes().isEmpty && mesh.parts().count == 1)
        let off = mesh.positions.map { abs(length($0) - 0.3) }.sorted()
        #expect(off[off.count / 2] < 0.001 && off[off.count * 99 / 100] < 0.004)
        #expect(abs(mesh.area - 4 * .pi * 0.09) < 0.04)
        let outward = mesh.triangles.indices.filter { t in
            let f = mesh.triangles[t], a = mesh.positions[Int(f.x)], b = mesh.positions[Int(f.y)], c = mesh.positions[Int(f.z)]
            return dot(cross(b - a, c - a), a) > 0
        }.count
        #expect(Double(outward) > 0.99 * Double(mesh.triangles.count))

        // Simplified, it keeps the shape and stays closed.
        let small = MeshSimplifier(tolerance: 0.001, maxEdge: 0.2, target: 2000).simplify(mesh) { _ in true }
        #expect(small.triangles.count <= 2000 && small.triangles.count > 500)
        #expect(small.holes().isEmpty)
        #expect(small.positions.allSatisfy { abs(length($0) - 0.3) < 0.005 })
    }

    @Test func flatPartsNeedFewTriangles() {
        let mesh = sheet(40), small = MeshSimplifier(tolerance: 0.0005, maxEdge: 10, target: 10).simplify(mesh) { _ in true }
        #expect(small.triangles.count < 200)
        #expect(abs(small.area - 1) < 1e-3)
        #expect(small.positions.allSatisfy { abs($0.z) < 1e-4 })
    }

    @Test func smallHolesCloseAndCrumbsGo() {
        let mesh = sheet(20), torn = mesh.filtered { !(420...423).contains($0) }
        #expect(torn.holes().count == mesh.holes().count + 1)
        let closed = torn.closingHoles(upTo: 1)
        #expect(closed.holes().count == mesh.holes().count)
        #expect(abs(closed.area - 1) < 1e-3)
        var crumb = sheet(1, size: 0.01), both = mesh
        crumb.positions = crumb.positions.map { $0 + SIMD3(5, 0, 0) }
        both.triangles += crumb.triangles.map { $0 &+ Int32(both.positions.count) }
        both.positions += crumb.positions
        #expect(both.withoutCrumbs(area: 0.01).triangles.count == mesh.triangles.count)
    }

    @Test func smoothingCalmsWithoutShrinking() {
        let rough = sheet(40, bump: 0.005), calm = rough.smoothed(rounds: 5)
        func spread(_ m: TriangleMesh) -> Float { (m.positions.reduce(0) { $0 + $1.z * $1.z } / Float(m.positions.count)).squareRoot() }
        #expect(spread(calm) < 0.6 * spread(rough))
        #expect(calm.positions.map(\.x).max()! > 0.97)
    }

    /// A height field over 1 x 1 m with dents like those of a scan (some 3 mm).
    private func dented(_ height: @escaping (Float, Float) -> Float) -> TriangleMesh {
        var mesh = sheet(125)
        for (i, p) in mesh.positions.enumerated() {
            let wide: Float = sin(p.x * 61) * cos(p.y * 47), fine: Float = sin(p.x * 113 + p.y * 89)
            let dent = 0.002 * (wide + 0.6 * fine)
            mesh.positions[i] = SIMD3(p.x, p.y, height(p.x, p.y) + dent)
        }
        return mesh
    }

    /// The table top gets flat, a book, a bowl and the course of a leaning board stay.
    @Test func largeSurfacesGetFlatAndThingsOnThemStay() {
        func inside(_ x: Float, _ y: Float, _ grow: Float) -> Bool {
            x > 0.2 - grow && x < 0.4 + grow && y > 0.2 - grow && y < 0.5 + grow
        }
        func bowl(_ x: Float, _ y: Float) -> Float { ((x - 0.7) * (x - 0.7) + (y - 0.7) * (y - 0.7)).squareRoot() }
        let rough = dented { x, y in
            let r = bowl(x, y), book: Float = inside(x, y, 0) ? 0.02 : 0
            return 0.1 * x + book + max(0, 0.06 - 4 * r * r)
        }
        let (flat, report) = PlaneFlattener().flatten(rough)
        #expect(report.regions >= 1 && report.tiltAfter < 0.3 * report.tiltBefore)
        #expect(flat.triangles == rough.triangles)
        var top: [Float] = [], cover: [Float] = [], moved: Float = 0
        for (i, p) in flat.positions.enumerated() {
            let q = rough.positions[i], z = p.z - 0.1 * p.x
            if inside(q.x, q.y, -0.05) { cover.append(z) }
            else if !inside(q.x, q.y, 0.05), bowl(q.x, q.y) > 0.17 { top.append(abs(z)) }
            else if bowl(q.x, q.y) < 0.08 { moved = max(moved, length(p - q)) }
        }
        top.sort()
        #expect(top[top.count / 2] < 0.0005 && top[top.count * 95 / 100] < 0.0015)
        #expect(cover.min()! > 0.016 && cover.max()! < 0.024)
        #expect(moved < 1e-6)
    }

    /// A column is no wall, and a small plate is left alone.
    @Test func curvedAndSmallShapesKeepTheirForm() {
        let column = dented { x, _ in
            let side: Float = x - 0.5
            return (0.49 - side * side).squareRoot()
        }
        #expect(PlaneFlattener().flatten(column).0 == column)
        var plate = dented { _, _ in 0 }
        plate.positions = plate.positions.map { SIMD3(0.2 * $0.x, 0.2 * $0.y, $0.z) }
        #expect(PlaneFlattener().flatten(plate).0 == plate)
    }

    /// Floor and wall meet in one straight line.
    @Test func edgesBetweenSurfacesStaySharp() {
        var mesh = dented { _, _ in 0 }
        mesh.positions = mesh.positions.map { p in p.x < 0.5 ? p : SIMD3(0.5 - p.z, p.y, p.x - 0.5 + p.z) }
        let (flat, report) = PlaneFlattener().flatten(mesh)
        #expect(report.regions == 2)
        let edge = flat.positions.indices.filter { (62...63).contains($0 % 126) }.map { flat.positions[$0] }
        #expect(edge.allSatisfy { abs($0.x - 0.5) < 0.006 && abs($0.z) < 0.006 })
    }

    /// LiDAR counts where the splats agree, the splats where it saw something else.
    @Test func depthComesFromBothSources() {
        let k = CameraIntrinsics(fx: 40, fy: 40, cx: 20, cy: 15, width: 40, height: 30)
        var splats = DepthMap(width: 40, height: 30, meters: [Float](repeating: 2.01, count: 1200))
        for y in 0..<30 { for x in 20..<40 { splats.meters[y * 40 + x] = 1.5 } }
        let lidar = DepthMap(width: 20, height: 15, meters: [Float](repeating: 2, count: 300))
        let out = ScanMesher.combined(splats, lidar, nil, k, agree: (0.012, 0.03))
        #expect(abs(out.meters[15 * 40 + 8] - 2) < 1e-3)
        #expect(abs(out.meters[15 * 40 + 32] - 1.5) < 1e-3)
    }

    // MARK: Splat depth

    /// A wall of flat splats, seen at an angle, has the depth of the wall.
    @Test func splatDepthIsTheSurface() {
        var cloud = GaussianCloud(count: 3600, shDegree: 0)
        for i in 0..<3600 {
            cloud.positions[i * 3] = (Float(i % 60) - 29.5) * 0.05
            cloud.positions[i * 3 + 1] = (Float(i / 60) - 29.5) * 0.05
            for a in 0..<3 { cloud.logScales[i * 3 + a] = log(a == 2 ? 0.001 : 0.04) }
            cloud.logitOpacities[i] = 3
        }
        let k = CameraIntrinsics(fx: 150, fy: 150, cx: 80, cy: 60, width: 160, height: 120)
        let camera = RenderCamera(pose: .lookAt(eye: SIMD3(0.8, 0.1, 1), target: .zero), intrinsics: k, near: 0.05)
        let depth = CPURasterizer.depth(cloud, camera: camera)
        for (x, y) in [(80, 60), (50, 40), (110, 80)] {
            let d = camera.pose.rotate(k.unproject(u: Float(x) + 0.5, v: Float(y) + 0.5, depth: 1))
            #expect(abs(depth[x, y] - -camera.position.z / d.z) < 0.004)
        }
    }

    // MARK: The whole way

    /// A room with known walls and colors: the file's mesh lies on the walls and looks like the photos.
    @Test func roomBecomesATexturedMesh() throws {
        let room = TestRoom(count: 24, turns: 1), (folder, loader) = try room.scan(poses: room.poses)
        defer { try? FileManager.default.removeItem(at: folder) }
        let scan = ScanReconstructor(scan: folder, loadImage: loader), views = try ScanMesher.views(scan)
        var p = ScanMesher.Parameters()
        p.voxel = 0.03
        p.depthWidth = 160
        p.triangles = 20_000
        p.texture.size = 1024
        let depth: ScanMesher.Depth = { camera in
            let k = camera.intrinsics
            return DepthMap(width: k.width, height: k.height, meters: (0..<(k.width * k.height)).map { i in
                TestRoom.hit(camera.position, camera.pose.rotate(k.unproject(u: Float(i % k.width) + 0.5, v: Float(i / k.width) + 0.5, depth: 1))).t
            })
        }
        let (shape, report) = try #require(try ScanMesher(parameters: p).shape(scan, views: views, maxDepth: 5, depth: depth))
        let off = shape.positions.map { v in (0..<3).map { min(abs(v[$0] - TestRoom.lo[$0]), abs(v[$0] - TestRoom.hi[$0])) }.min()! }.sorted()
        #expect(off[off.count * 9 / 10] < 0.01)
        let (mesh, _) = try #require(try MeshTexturer(parameters: p.texture).texture(shape, views: views, scan: scan, voxel: report.voxel))
        let camera = RenderCamera(pose: room.poses[5], intrinsics: TestRoom.full.scaled(toWidth: 240, height: 180), near: 0.05)
        let (image, covered) = mesh.render(camera), photo = TestRoom.photo(room.poses[5], width: 240)
        #expect(covered.filter { $0 }.count > covered.count * 95 / 100)
        var sum: Float = 0
        for i in covered.indices where covered[i] { sum += (0..<3).reduce(0) { $0 + abs(image.rgb[i * 3 + $1] - photo.rgb[i * 3 + $1]) } / 3 }
        #expect(sum / Float(covered.count) < 0.05)

        // Stopping gives nothing and is no error.
        #expect(try ScanMesher(parameters: p).shape(scan, views: views, maxDepth: 5, depth: depth) { _, _ in false } == nil)
    }

    // MARK: Files

    private var small: TexturedMesh {
        var page = TexturedMesh.Page()
        page.positions = [SIMD3(0, 0, 0), SIMD3(1, 0, 0), SIMD3(0, 2, 0)]
        page.normals = [SIMD3(0, 0, 1), SIMD3(0, 0, 1), SIMD3(0, 0, 1)]
        page.uvs = [SIMD2(0, 1), SIMD2(1, 1), SIMD2(0, 0.25)]
        page.triangles = [SIMD3(0, 1, 2)]
        page.size = 16
        page.pixels = (0..<256).flatMap { [UInt8($0), 128, 40] }
        return TexturedMesh(pages: [page])
    }

    @Test func glbHoldsMeshAndPicture() throws {
        let data = [UInt8](MeshFile.glb(small))
        func u32(_ o: Int) -> Int { (0..<4).reduce(0) { $0 | Int(data[o + $1]) << (8 * $1) } }
        #expect(u32(0) == 0x4654_6C67 && u32(8) == data.count && u32(12) % 4 == 0)
        let json = try #require(try JSONSerialization.jsonObject(with: Data(data[20..<(20 + u32(12))])) as? [String: Any])
        let views = try #require(json["bufferViews"] as? [[String: Any]]), accessors = try #require(json["accessors"] as? [[String: Any]])
        #expect(accessors[0]["max"] as? [Double] == [1, 2, 0])
        let image = try #require((json["images"] as? [[String: Any]])?[0]["bufferView"] as? Int), base = 28 + u32(12)
        let start = base + (views[image]["byteOffset"] as! Int)
        #expect(data[start] == 0xFF && data[start + 1] == 0xD8)
        #expect(views.allSatisfy { ($0["byteOffset"] as! Int) % 4 == 0 })
    }

    /// Nothing compressed, data on multiples of 64 bytes, the scene first.
    @Test func usdzIsAligned() throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("\(UUID().uuidString).usdz")
        defer { try? FileManager.default.removeItem(at: url) }
        try MeshFile.write(small, shape: small.shape, format: .usdz, to: url)
        let data = [UInt8](try Data(contentsOf: url))
        func u16(_ o: Int) -> Int { Int(data[o]) | Int(data[o + 1]) << 8 }
        func u32(_ o: Int) -> Int { u16(o) | u16(o + 2) << 16 }
        var at = 0, names: [String] = []
        while u32(at) == 0x0403_4B50 {
            let name = u16(at + 26), extra = u16(at + 28), start = at + 30 + name + extra
            #expect(start % 64 == 0 && u16(at + 8) == 0)
            names.append(String(decoding: data[(at + 30)..<(at + 30 + name)], as: UTF8.self))
            at = start + u32(at + 18)
        }
        #expect(names == ["scan.usda", "textures/textur_1.jpg"])
    }

    @Test func textFilesTurnTheTexture() {
        let obj = String(decoding: MeshFile.obj(small, library: "modell.mtl"), as: UTF8.self)
        #expect(obj.contains("v 0 2 0\n") && obj.contains("vt 0 0.75\n") && obj.contains("f 1/1/1 2/2/2 3/3/3\n"))
        let usd = String(decoding: MeshFile.usda(small, textures: ["a.jpg"]), as: UTF8.self)
        #expect(usd.contains("[(0, 0), (1, 0), (0, 0.75)]") && usd.contains("@a.jpg@"))
        var text = MeshFile.Text()
        for v in [Float(-0.05), 1.25, -3, 0.000001, 12.3456789, .nan] { text.number(v, 5); text.add(" ") }
        #expect(String(decoding: text.bytes, as: UTF8.self) == "-0.05 1.25 -3 0 12.34568 0 ")
    }

    @Test func stlIsInMillimetersWithZUp() {
        let data = MeshFile.stl(small.shape)
        #expect(data.count == 84 + 50)
        let v = data.dropFirst(84).prefix(48).withUnsafeBytes { b in (0..<12).map { b.loadUnaligned(fromByteOffset: $0 * 4, as: Float.self) } }
        #expect(Array(v[0..<3]) == [0, -1, 0]) // the normal +z of the scan points to -y
        #expect(Array(v[9..<12]) == [0, 0, 2000])
    }

    /// Sizes that are no multiple of 8, and every restart marker in its place.
    @Test func jpegHasAllRows() {
        let w = 37, h = 85, data = [UInt8](JPEGEncoder.rgb8(width: w, height: h, pixels: (0..<(w * h * 3)).map { UInt8($0 % 251) }, quality: 90))
        #expect(data.prefix(2) == [0xFF, 0xD8] && data.suffix(2) == [0xFF, 0xD9])
        let markers = data.indices.dropLast().filter { data[$0] == 0xFF && (0xD0...0xD7).contains(data[$0 + 1]) }.map { Int(data[$0 + 1]) - 0xD0 }
        #expect(markers == (0..<10).map { $0 % 8 })
    }

    @Test func cutsAndMemoryReachTheMesh() {
        var o = MeshExportOptions()
        o.clip = ClipBox(min: .zero, max: .one)
        o.cuts = [SplatCut(.cylinder(.init(base: .zero, radius: 0.5, height: 1)))]
        #expect(o.keeps(SIMD3(0.1, 0.5, 0.1)) && !o.keeps(SIMD3(0.9, 0.5, 0.1)) && !o.keeps(SIMD3(-0.1, 0.5, 0)))
        o.detail = .maximum
        let roomy = MeshExporter.parameters(o, available: 4 << 30), tight = MeshExporter.parameters(o, available: 900 << 20)
        #expect(roomy.texture.pages == 2 && tight.texture.pages == 1 && tight.volumeBytes == 300 << 20)
    }
}
