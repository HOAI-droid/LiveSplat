// The part of each photo that shows the scanned object (E77). Object scans train
// on these cutouts: the photos then fit into the memory at full resolution, and
// no time goes into the background. A cutout is a photo of its own with a moved
// image center, so the trainer needs no special case.
//
// Platform independent.

import Foundation

public struct PhotoCrop: Equatable, Sendable {
    /// Pixels of the photo at the working resolution.
    public var x: Int, y: Int, width: Int, height: Int

    public init(x: Int, y: Int, width: Int, height: Int) {
        self.x = x
        self.y = y
        self.width = width
        self.height = height
    }

    public static func whole(_ k: CameraIntrinsics) -> PhotoCrop { PhotoCrop(x: 0, y: 0, width: k.width, height: k.height) }

    /// Every n-th photo stays whole, so the surroundings are trained as well.
    public static let wholeEvery = 6

    /// Cutout around the box with some space, cut where pixels of photo and
    /// depth map (`depth`: its size) meet. Whole where the object is not in
    /// the picture, the camera is too close, or little would be saved.
    public static func around(_ box: ClipBox, camera: RenderCamera, depth: (width: Int, height: Int)?, margin: Float = 0.12) -> PhotoCrop {
        let k = camera.intrinsics, view = camera.view, all = whole(k)
        var lo = SIMD2<Float>(repeating: .infinity), hi = -lo
        for i in 0..<8 {
            let corner = SIMD3(i & 1 == 0 ? box.min.x : box.max.x, i & 2 == 0 ? box.min.y : box.max.y, i & 4 == 0 ? box.min.z : box.max.z)
            let q = view.transform(corner), d = -q.z
            guard d > camera.near else { return all }
            let p = SIMD2(k.fx * q.x / d + k.cx, k.cy - k.fy * q.y / d)
            lo = pointwiseMin(lo, p)
            hi = pointwiseMax(hi, p)
        }
        let space = margin * max(hi.x - lo.x, hi.y - lo.y)
        guard let (x, w) = cut(lo.x - space, hi.x + space, size: k.width, depth: depth?.width),
              let (y, h) = cut(lo.y - space, hi.y + space, size: k.height, depth: depth?.height),
              w * h * 10 < k.width * k.height * 9 else { return all }
        return PhotoCrop(x: x, y: y, width: w, height: h)
    }

    /// Start and length along one axis, or nil if that is not possible.
    private static func cut(_ from: Float, _ to: Float, size: Int, depth: Int?) -> (Int, Int)? {
        // Even, for the half resolution, and whole pixels of the depth map.
        var step = 2
        if let depth, depth > 0 {
            step = size / gcd(size, depth)
            if step % 2 == 1 { step *= 2 }
        }
        guard step * 8 <= size, from < Float(size), to > 0 else { return nil }
        let a = Int(max(0, from)) / step * step
        let b = min(size / step * step, (Int(min(Float(size), to).rounded(.up)) + step - 1) / step * step)
        // The loss compares windows of 11 pixels, at half resolution as well.
        return b - a >= 64 ? (a, b - a) : nil
    }

    private static func gcd(_ a: Int, _ b: Int) -> Int { b == 0 ? a : gcd(b, a % b) }

    public func applied(to camera: RenderCamera) -> RenderCamera {
        var c = camera
        c.intrinsics = CameraIntrinsics(fx: c.intrinsics.fx, fy: c.intrinsics.fy, cx: c.intrinsics.cx - Float(x), cy: c.intrinsics.cy - Float(y),
                                        width: width, height: height)
        return c
    }

    public func applied(to image: ColorImage) -> ColorImage {
        if width == image.width, height == image.height { return image }
        var rgb: [Float] = []
        rgb.reserveCapacity(width * height * 3)
        for row in y..<(y + height) { rgb += image.rgb[((row * image.width + x) * 3)..<((row * image.width + x + width) * 3)] }
        return ColorImage(width: width, height: height, rgb: rgb)
    }

    /// `size`: the whole photo this is a part of.
    public func applied(to depth: DepthMap, size: CameraIntrinsics) -> DepthMap {
        if width == size.width, height == size.height { return depth }
        let x0 = x * depth.width / size.width, y0 = y * depth.height / size.height
        let w = width * depth.width / size.width, h = height * depth.height / size.height
        return DepthMap(width: w, height: h, meters: (y0..<(y0 + h)).flatMap { depth.meters[($0 * depth.width + x0)..<($0 * depth.width + x0 + w)] })
    }

    public func applied(to mask: PersonMask, size: CameraIntrinsics) -> PersonMask {
        if width == size.width, height == size.height { return mask }
        var hidden: [Bool] = []
        hidden.reserveCapacity(width * height)
        for v in y..<(y + height) { for u in x..<(x + width) { hidden.append(mask.hides(u, v, width: size.width, height: size.height)) } }
        return PersonMask(width: width, height: height, hidden: hidden)
    }
}
