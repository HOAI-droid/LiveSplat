import Foundation
import Testing
@testable import LiveSplatCore

/// Cutouts around the object (E77).
@Suite struct PhotoCropTests {
    private let k = CameraIntrinsics(fx: 1400, fy: 1400, cx: 960, cy: 540, width: 1920, height: 1080)
    private let box = ClipBox(min: [-0.1, -0.1, -0.1], max: [0.1, 0.1, 0.1])
    private func camera(_ eye: SIMD3<Float>, target: SIMD3<Float> = .zero) -> RenderCamera {
        RenderCamera(pose: Pose.lookAt(eye: eye, target: target), intrinsics: k, near: 0.05)
    }

    @Test func framesTheObject() {
        let c = camera([0.3, 0.4, 0.8]), crop = PhotoCrop.around(box, camera: c, depth: (256, 144)), part = crop.applied(to: c)
        #expect(crop.width < 1000 && crop.height < 1000)
        // Whole pixels of the depth map: 30 photo pixels are 4 of its own.
        #expect([crop.x, crop.y, crop.width, crop.height].allSatisfy { $0 % 30 == 0 })
        for x in [box.min.x, box.max.x] { for y in [box.min.y, box.max.y] { for z in [box.min.z, box.max.z] {
            let q = c.view.transform(SIMD3(x, y, z)), all = c.intrinsics, own = part.intrinsics
            let whole = SIMD2(all.fx * q.x / -q.z + all.cx, all.cy - all.fy * q.y / -q.z), cut = SIMD2(own.fx * q.x / -q.z + own.cx, own.cy - own.fy * q.y / -q.z)
            #expect(cut.x > 0 && cut.y > 0 && cut.x < Float(crop.width) && cut.y < Float(crop.height))
            #expect(length3(whole - cut - SIMD2(Float(crop.x), Float(crop.y))) < 0.01)
        } } }
    }

    @Test func staysWholeWhereItMust() {
        let all = PhotoCrop.whole(k)
        #expect(PhotoCrop.around(box, camera: camera([0, 0, 0.12]), depth: nil) == all) // inside the object
        #expect(PhotoCrop.around(box, camera: camera([0, 0, 1], target: [5, 0, 1]), depth: nil) == all) // not in the picture
        #expect(PhotoCrop.around(box, camera: camera([0, 0, 0.27]), depth: nil) == all) // fills it
        #expect(PhotoCrop.around(box, camera: camera([0, 0, 1]), depth: (251, 144)) == all) // no common grid
    }

    /// Also far off the image center a splat keeps its shape. Only at the rim of
    /// a splat (exp(-4.5) = 0.011) can a pixel fall on the other side by rounding.
    @Test func showsTheSamePart() {
        var rng = SplitMix64(seed: 3), cloud = GaussianCloud(count: 300, shDegree: 0)
        func r(_ a: Float, _ b: Float) -> Float { Float.random(in: a...b, using: &rng) }
        for i in 0..<cloud.count {
            for (a, size) in [Float(3), 2, 1].enumerated() {
                cloud.positions[i * 3 + a] = r(-size, size)
                cloud.logScales[i * 3 + a] = r(-4, -1)
                cloud.shDC[i * 3 + a] = r(-1, 1)
            }
            for a in 0..<4 { cloud.rotations[i * 4 + a] = r(-1, 1) }
            cloud.logitOpacities[i] = r(-1, 3)
        }
        cloud.normalizeRotations()
        let k = CameraIntrinsics(fx: 60, fy: 60, cx: 40, cy: 30, width: 80, height: 60)
        let camera = RenderCamera(pose: Pose.lookAt(eye: [0.3, 0.2, 4], target: .zero), intrinsics: k)
        let whole = ColorImage(width: 80, height: 60, rgb: CPURasterizer.render(cloud, camera: camera).pixels)
        for crop in [PhotoCrop(x: 0, y: 4, width: 20, height: 40), PhotoCrop(x: 58, y: 40, width: 22, height: 20)] {
            let part = CPURasterizer.render(cloud, camera: crop.applied(to: camera)).pixels
            let worst = zip(part, crop.applied(to: whole).rgb).map { abs($0 - $1) }.max() ?? 1
            #expect(worst < 0.025, "\(crop): \(worst)")
        }
    }

    @Test func cutsImageDepthAndMaskAlike() {
        let size = CameraIntrinsics(fx: 40, fy: 40, cx: 20, cy: 15, width: 40, height: 30), crop = PhotoCrop(x: 8, y: 4, width: 20, height: 16)
        var image = ColorImage(width: 40, height: 30), depth = DepthMap(width: 20, height: 15, meters: .init(repeating: 1, count: 300))
        var hidden = [Bool](repeating: false, count: 300)
        image[10, 6] = SIMD3(1, 0.5, 0)
        depth.meters[3 * 20 + 5] = 7 // the same place
        hidden[3 * 20 + 5] = true
        let a = crop.applied(to: image), b = crop.applied(to: depth, size: size), c = crop.applied(to: PersonMask(width: 20, height: 15, hidden: hidden), size: size)
        #expect(a.width == 20 && a.height == 16 && a[2, 2] == SIMD3(1, 0.5, 0))
        #expect(b.width == 10 && b.height == 8 && b.meters[1 * 10 + 1] == 7 && b.meters.count { $0 == 7 } == 1)
        #expect(c.hides(2, 2, width: 20, height: 16) && c.hides(3, 3, width: 20, height: 16) && c.hidden.count { $0 } == 4)
    }

    private func length3(_ v: SIMD2<Float>) -> Float { (v * v).sum().squareRoot() }
}
