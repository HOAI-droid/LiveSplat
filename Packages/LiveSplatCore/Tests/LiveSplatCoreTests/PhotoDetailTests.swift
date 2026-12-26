import Foundation
import Testing
@testable import LiveSplatCore

/// Detail of the photos on top of a soft model (E92), without the GPU.
@Suite struct PhotoDetailTests {
    static let size = (width: 160, height: 120)
    static let lens = CameraIntrinsics(fx: 160, fy: 160, cx: 80, cy: 60, width: 160, height: 120)

    static func camera(_ x: Float = 0, back: Float = 0) -> RenderCamera { RenderCamera(pose: .lookAt(eye: [x, 0, back], target: [x * 0.5, 0, -2]), intrinsics: lens, near: 0.05) }

    /// A wall at z = -2 with a fine pattern; `soft` without it, as a model after a short training.
    static func wall(_ camera: RenderCamera, soft: Bool = false, gain: SIMD3<Float> = .one) -> ColorImage {
        let k = camera.intrinsics
        var rgb = [Float](repeating: 0, count: k.width * k.height * 3)
        for y in 0..<k.height {
            for x in 0..<k.width {
                let p = place(camera, x, y), fine: Float = soft ? 0 : 0.12 * sin(p.x * 35) * cos(p.y * 35)
                let c = SIMD3<Float>(0.5 + 0.1 * p.x + fine, 0.45 + fine, 0.4 + 0.1 * p.y - 0.5 * fine) * gain
                for i in 0..<3 { rgb[(y * k.width + x) * 3 + i] = c[i] }
            }
        }
        return ColorImage(width: k.width, height: k.height, rgb: rgb)
    }

    static func place(_ camera: RenderCamera, _ x: Int, _ y: Int) -> SIMD3<Float> {
        let eye = camera.position, d = camera.pose.transform(camera.intrinsics.unproject(u: Float(x) + 0.5, v: Float(y) + 0.5, depth: 1)) - eye
        return eye + d * ((-2 - eye.z) / d.z)
    }

    static func depth(_ camera: RenderCamera, scale: Float = 1) -> DepthMap {
        let k = camera.intrinsics, view = camera.view
        return DepthMap(width: k.width, height: k.height, meters: (0..<(k.width * k.height)).map { -view.transform(place(camera, $0 % k.width, $0 / k.width)).z * scale })
    }

    static func detail(_ camera: RenderCamera, gain: SIMD3<Float> = .one, blur: Float = 0, hidden: PersonMask? = nil) -> PhotoDetail {
        PhotoDetail(photo: wall(camera, gain: gain), picture: wall(camera, soft: true), depth: depth(camera), camera: camera, blurAt960: blur, hidden: hidden)
    }

    /// Mean difference away from the border, where every photo sees the wall.
    static func error(_ a: ColorImage, _ b: ColorImage) -> Float {
        var sum: Float = 0, n: Float = 0
        for y in 20..<(a.height - 20) {
            for x in 30..<(a.width - 30) {
                let d = a[x, y] - b[x, y]
                sum += abs(d.x) + abs(d.y) + abs(d.z)
                n += 3
            }
        }
        return sum / n
    }

    @Test func bringsBackWhatTheModelLacks() {
        let here = Self.camera(0.1), soft = Self.wall(here, soft: true), sharp = Self.wall(here)
        // The photos were taken with other exposures than the model.
        let photos = [(photo: Self.detail(Self.camera(0), gain: [1.3, 1.25, 1.2]), share: Float(1)), (photo: Self.detail(Self.camera(0.3), gain: [0.8, 0.8, 0.8]), share: Float(1))]
        let picture = PhotoDetails.compose(soft, depth: Self.depth(here), camera: here, photos: photos)
        let before = Self.error(soft, sharp), after = Self.error(picture, sharp)
        #expect(after < 0.25 * before, "\(before) -> \(after)")
    }

    @Test func staysAwayWhereItDoesNotFit() {
        let here = Self.camera(0.1), soft = Self.wall(here, soft: true), photo = Self.detail(Self.camera(0))
        // Something stands before the wall, the photo sees another surface there.
        #expect(PhotoDetails.compose(soft, depth: Self.depth(here, scale: 0.8), camera: here, photos: [(photo, 1)]) == soft)
        #expect(PhotoDetails.compose(soft, depth: DepthMap(width: 160, height: 120, meters: [Float](repeating: 0, count: 160 * 120)), camera: here, photos: [(photo, 1)]) == soft)
        #expect(PhotoDetails.compose(soft, depth: Self.depth(here), camera: here, photos: []) == soft)
        // From the side it counts less and less.
        #expect(PhotoDetails.weight([0, 0, -1], [0, 0, -1], trust: 1) == 1)
        #expect(PhotoDetails.weight([0, 0, -1], [0.5, 0, -1], trust: 1) < 0.01)
        #expect(PhotoDetails.weight([0, 0, -1], [0, 0, -2], trust: 1) == 0.5)
    }

    @Test func peopleAreLeftOut() {
        let c = Self.camera(0), mask = PersonMask(width: 16, height: 12, hidden: (0..<192).map { $0 % 16 < 8 })
        let d = Self.detail(c, hidden: mask)
        #expect(d.depth[60 * d.depthWidth + 20] == 0 && d.depth[60 * d.depthWidth + 140] != 0)
        let soft = Self.wall(c, soft: true), picture = PhotoDetails.compose(soft, depth: Self.depth(c), camera: c, photos: [(d, 1)])
        #expect(picture[30, 60] == soft[30, 60] && Self.error(picture, soft) > 0.01)
    }

    @Test func levelsHalveAndBlurryPhotosCountLess() {
        let d = Self.detail(Self.camera(0))
        #expect(d.luma.map(\.count) == [160 * 120, 80 * 60, 40 * 30, 20 * 15] && d.chroma.map(\.count) == [80 * 60 * 2, 40 * 30 * 2, 20 * 15 * 2, 10 * 7 * 2])
        #expect(d.trust == 1 && Self.detail(Self.camera(0), blur: 1).trust == 0.5)
        #expect(PhotoDetails.level(photoFocal: 100, photoDepth: 1, focal: 100, depth: 1) == 0)
        #expect(abs(PhotoDetails.level(photoFocal: 400, photoDepth: 1, focal: 100, depth: 1) - 1.5) < 1e-5)
        #expect(PhotoDetails.level(photoFocal: 100, photoDepth: 1, focal: 100, depth: 1000) == 3)
    }

    @Test func plansSizeAndOrder() {
        #expect(PhotoDetails.plan(photos: 30, width: 1920, height: 1440, budget: 256 << 20) == (1920, 1440, 30))
        let many = PhotoDetails.plan(photos: 200, width: 1920, height: 1440, budget: 256 << 20)
        #expect(many.width == 960 && many.count > 100 && many.count * PhotoDetail.bytes(width: many.width, height: many.height) <= 256 << 20)
        #expect(PhotoDetails.plan(photos: 0, width: 1920, height: 1440, budget: 1 << 30).count == 0)
        let order = PhotoDetails.order(20, first: [13, 4, 99])
        #expect(Array(order.prefix(5)) == [13, 4, 0, 8, 16] && order.sorted() == Array(0..<20))
    }

    @Test func choosesPhotosThatSeeTheView() {
        // Two groups of places left and right; every photo sees one of them.
        let places = (0..<200).map { i in SIMD3<Float>((i < 100 ? -0.7 : 0.7) + 0.05 * Float(i % 10) - 0.25, 0.08 * Float(i / 10 % 10) - 0.4, -2) }
        func half(_ left: Bool) -> [UInt64] {
            var bits = [UInt64](repeating: 0, count: 4)
            for i in 0..<200 where (i < 100) == left { bits[i / 64] |= 1 << UInt64(i % 64) }
            return bits
        }
        var chooser = PhotoChooser(places: places)
        #expect(chooser.choose(for: Self.camera()) == [])
        for i in 0..<4 { chooser.add(center: [0.02 * Float(i), 0, 0], trust: 1, sees: half(true)) }
        chooser.add(center: [0.1, 0, 0], trust: 1, sees: half(false))
        chooser.add(center: [0, 0, 0], trust: 1, sees: [0, 0, 0, 0])
        let two = chooser.choose(for: Self.camera(), count: 2)
        #expect(two.count == 2 && two.contains(4), "\(two)") // both sides, not the best two of one
        #expect(!chooser.choose(for: Self.camera()).contains(5))
        // Looking the other way nothing is there.
        #expect(chooser.choose(for: RenderCamera(pose: .lookAt(eye: .zero, target: [0, 0, 1]), intrinsics: Self.lens)) == [])
    }

    @Test func currentPhotosStayAmongEquals() {
        let places = (0..<100).map { SIMD3<Float>(0.1 * Float($0 % 10) - 0.45, 0.1 * Float($0 / 10) - 0.45, -2) }, all: [UInt64] = [.max, .max]
        var chooser = PhotoChooser(places: places)
        chooser.add(center: [0.01, 0, 0], trust: 1, sees: all)
        chooser.add(center: [-0.012, 0, 0], trust: 1, sees: all)
        let camera = Self.camera(0.0)
        #expect(chooser.choose(for: camera, count: 1) == [0])
        #expect(chooser.choose(for: camera, current: [1], count: 1) == [1])
    }

    @Test func photosFadeInsteadOfJumping() {
        var fader = PhotoFader()
        fader.update(wanted: [3, 5], seconds: nil)
        #expect(fader.isResting && fader.shown.map(\.photo) == [3, 5])
        fader.update(wanted: [5, 7], seconds: 0.1)
        #expect(!fader.isResting)
        #expect(fader.shown.map(\.photo) == [3, 5, 7])
        #expect(abs(fader.shown[0].share - 2 / 3) < 1e-5 && abs(fader.shown[2].share - 1 / 3) < 1e-5)
        for _ in 0..<3 { fader.update(wanted: [5, 7], seconds: 0.1) }
        #expect(fader.isResting && fader.shown.map(\.photo) == [5, 7])
        // Never more than the shader mixes.
        fader.update(wanted: Array(10..<30), seconds: 0.1)
        #expect(fader.shown.count == PhotoDetails.slots)
    }
}
