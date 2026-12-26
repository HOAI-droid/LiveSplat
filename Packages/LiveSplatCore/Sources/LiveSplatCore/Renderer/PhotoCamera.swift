// Comparison of the model with the photos (E72): the photo closest to the
// viewer's camera, and the brightness of one matched to the other.

import Foundation

public extension ScanFrameInfo {
    /// The photo taken closest to a viewer camera, looking the same way;
    /// blurred ones only if nothing else is near.
    static func nearest(to pose: Pose, in frames: [ScanFrameInfo]) -> Int? { nearest(1, to: pose, in: frames).first }

    static func nearest(_ count: Int, to pose: Pose, in frames: [ScanFrameInfo]) -> [Int] {
        let ahead = pose.rotate(SIMD3(0, 0, -1))
        func cost(_ f: ScanFrameInfo) -> Float {
            let way = length(f.cameraToWorld.translation - pose.translation)
            let turn = 1 - dot(f.cameraToWorld.rotate(SIMD3(0, 0, -1)), ahead)
            return way + 1.5 * turn + 0.03 * f.blurAt960
        }
        return frames.map(cost).enumerated().sorted { ($0.element, $0.offset) < ($1.element, $1.offset) }.prefix(count).map(\.offset)
    }

    /// Motion blur in pixels of an image 960 pixels wide, 0 if unknown.
    var blurAt960: Float { (blurPixels ?? 0) * 960 / Float(max(1, intrinsics.width)) }

    /// Camera of the stored photo at the size of a decoded copy of it.
    func camera(width: Int, height: Int) -> RenderCamera {
        RenderCamera(pose: cameraToWorld, intrinsics: intrinsics.scaled(toWidth: width, height: height), near: 0.05)
    }
}

public extension ColorImage {
    /// The image with the brightness of `photo` (one factor per channel): the
    /// camera changes its exposure between photos, the splats cannot know it.
    func exposed(like photo: ColorImage, ignoring hidden: (Int, Int) -> Bool = { _, _ in false }) -> ColorImage {
        let gain = brightness(of: photo, ignoring: hidden)
        var out = self
        for i in out.rgb.indices { out.rgb[i] = min(max(out.rgb[i] * gain[i % 3], 0), 1) }
        return out
    }
}
