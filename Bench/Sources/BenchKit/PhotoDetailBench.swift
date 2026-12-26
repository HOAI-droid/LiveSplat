// The viewer's photo detail (E92) on the CPU: loads the photos the given
// views need and adds their detail to pictures of the model.

import Foundation
import LiveSplatCore

public struct PhotoDetailScene {
    public let chooser: PhotoChooser
    public private(set) var details: [Int: PhotoDetail] = [:]
    /// Share of the full size at which the depth of a photo is kept.
    public static let depthShare = 2

    /// `views`: only photos chosen for these places are loaded, `width` pixels wide.
    public init(_ cloud: GaussianCloud, photos: [ScanFrameInfo], reconstructor: ScanReconstructor, width: Int, views: [ScanFrameInfo]) throws {
        var chooser = PhotoChooser(places: PhotoDetails.places(cloud))
        for f in photos {
            let camera = f.camera(width: 128, height: 128 * f.intrinsics.height / f.intrinsics.width), blur = f.blurAt960
            chooser.add(center: camera.position, trust: 1 / (1 + blur * blur), sees: PhotoDetail.sees(chooser.places, camera: camera, depth: CPURasterizer.depth(cloud, camera: camera)))
        }
        self.chooser = chooser
        for v in views {
            for i in chooser.choose(for: v.camera(width: width, height: width * v.intrinsics.height / v.intrinsics.width)) where details[i] == nil {
                let f = photos[i], photo = try reconstructor.image(f, width: width), camera = f.camera(width: photo.width, height: photo.height)
                let picture = ColorImage(width: photo.width, height: photo.height, rgb: CPURasterizer.render(cloud, camera: camera).pixels)
                let depth = CPURasterizer.depth(cloud, camera: f.camera(width: photo.width / Self.depthShare, height: photo.height / Self.depthShare))
                details[i] = PhotoDetail(photo: photo, picture: picture, depth: depth, camera: camera, blurAt960: f.blurAt960)
            }
        }
    }

    public func detailed(_ picture: ColorImage, _ cloud: GaussianCloud, camera: RenderCamera) -> ColorImage {
        let photos = chooser.choose(for: camera).compactMap { details[$0] }.map { (photo: $0, share: Float(1)) }
        return PhotoDetails.compose(picture, depth: CPURasterizer.depth(cloud, camera: camera), camera: camera, photos: photos)
    }
}
