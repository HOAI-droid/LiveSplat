// Photo detail on the GPU (E92): the textures with the differences between
// photos and model, and which of them the current picture uses. Filled photo
// by photo in the background while the viewer already draws.

#if canImport(Metal)
import Foundation
import Metal

public final class MetalPhotoDetails: @unchecked Sendable {
    /// Photos there is room for, and their size.
    public let capacity: Int
    public let width: Int, height: Int
    let luma: any MTLTexture, chroma: any MTLTexture, depth: any MTLTexture

    private let lock = NSLock()
    private let queue = DispatchQueue(label: "PhotoDetails", qos: .userInteractive)
    // Everything below only with the lock.
    private var chooser: PhotoChooser
    private var cameras: [(camera: RenderCamera, trust: Float)] = []
    private var fader = PhotoFader()
    private var wanted: [Int] = []
    /// What the choice was made for: camera and number of photos at that time.
    private var chosenFor: (pose: Pose, photos: Int)?
    private var choosing = false
    private var lastTime: Double?
    private var visible = true
    private var most: Int?

    /// The size of the photos is that of `PhotoDetails.plan`.
    public init(device: any MTLDevice, places: [SIMD3<Float>], capacity: Int, width: Int, height: Int) throws {
        func textures(_ format: MTLPixelFormat, _ w: Int, _ h: Int, levels: Int) throws -> any MTLTexture {
            let d = MTLTextureDescriptor()
            d.textureType = .type2DArray
            d.pixelFormat = format
            d.width = max(1, w)
            d.height = max(1, h)
            d.arrayLength = max(1, capacity)
            d.mipmapLevelCount = levels
            d.usage = .shaderRead
            d.storageMode = .shared
            guard let t = device.makeTexture(descriptor: d) else { throw MetalRendererError.allocationFailed }
            return t
        }
        luma = try textures(.r8Unorm, width, height, levels: PhotoDetail.levels)
        chroma = try textures(.rg8Unorm, width / 2, height / 2, levels: PhotoDetail.levels)
        depth = try textures(.r16Float, width / 2, height / 2, levels: 1)
        self.capacity = min(capacity, luma.arrayLength)
        self.width = width
        self.height = height
        chooser = PhotoChooser(places: places)
    }

    /// Photos loaded so far.
    public var count: Int { lock.withLock { chooser.count } }

    /// Off lets the detail fade out.
    public var isOn: Bool {
        get { lock.withLock { visible } }
        set { lock.withLock { visible = newValue } }
    }

    /// At most so many photos, at once: a fade would slow down the very
    /// pictures that have to be quick. nil brings all of them back gently.
    public var limit: Int? {
        get { lock.withLock { most } }
        set { lock.withLock { most = newValue } }
    }

    /// True once nothing changes any more without a movement of the camera.
    public var isResting: Bool { lock.withLock { fader.isResting && !choosing && (!visible || chosenFor?.photos == chooser.count || chooser.count == 0) } }

    /// Adds a photo, from one thread at a time. Returns false when it is full or has another size.
    @discardableResult
    public func add(_ detail: PhotoDetail) -> Bool {
        let layer = count
        guard layer < capacity, detail.width == width, detail.height == height,
              detail.depthWidth == depth.width, detail.depthHeight == depth.height else { return false }
        // No picture uses this layer before the photo is in the list.
        func fill(_ t: any MTLTexture, level: Int, _ bytes: UnsafeRawBufferPointer, pixel: Int) {
            let w = max(1, t.width >> level), h = max(1, t.height >> level)
            t.replace(region: MTLRegionMake2D(0, 0, w, h), mipmapLevel: level, slice: layer, withBytes: bytes.baseAddress!, bytesPerRow: w * pixel, bytesPerImage: 0)
        }
        for level in 0..<PhotoDetail.levels {
            detail.luma[level].withUnsafeBytes { fill(luma, level: level, $0, pixel: 1) }
            detail.chroma[level].withUnsafeBytes { fill(chroma, level: level, $0, pixel: 2) }
        }
        detail.depth.withUnsafeBytes { fill(depth, level: 0, $0, pixel: 2) }
        let sees = detail.sees(chooser.places)
        lock.withLock {
            chooser.add(center: detail.camera.position, trust: detail.trust, sees: sees)
            cameras.append((detail.camera, detail.trust))
        }
        return true
    }

    /// The photos for a picture from `camera` with their share. Moves the fades
    /// on and has new photos chosen in the background when the camera moved.
    /// - Parameter now: seconds of any steady clock; nil chooses and shows at once.
    func views(for camera: RenderCamera, now: Double?) -> [PhotoDetailView] {
        lock.lock()
        defer { lock.unlock() }
        if most == 0 {
            lastTime = now
            fader.update(wanted: [], seconds: nil)
            return []
        }
        if !visible {
            wanted = []
            chosenFor = nil
        } else if now == nil {
            wanted = chooser.choose(for: camera, current: wanted)
            chosenFor = (camera.pose, chooser.count)
        } else if !choosing, chooser.count > 0, needsChoice(camera.pose) {
            choosing = true
            let (chooser, current) = (chooser, wanted)
            queue.async { [self] in
                let found = chooser.choose(for: camera, current: current)
                lock.withLock {
                    choosing = false
                    chosenFor = (camera.pose, chooser.count)
                    if visible { wanted = found }
                }
            }
        }
        // After a pause the clock starts again: the fade must not jump to its end.
        let seconds = now.map { Float(min(0.05, max(0, $0 - (lastTime ?? $0)))) }
        lastTime = now
        let some = most.map { Array(wanted.prefix($0)) } ?? wanted
        fader.update(wanted: some, seconds: most.map { fader.shown.count > $0 } ?? false ? nil : seconds)
        return current
    }

    /// What the last picture used.
    var shown: [PhotoDetailView] { lock.withLock { current } }

    private var current: [PhotoDetailView] {
        fader.shown.map { PhotoDetailView(camera: cameras[$0.photo].camera, trust: cameras[$0.photo].trust, share: $0.share, layer: $0.photo) }
    }

    private func needsChoice(_ pose: Pose) -> Bool {
        guard let last = chosenFor else { return true }
        return last.photos != chooser.count || last.pose.distance(to: pose) > 0.01 || last.pose.rotationAngle(to: pose) > 0.01
    }
}

public extension MetalPhotoDetails {
    /// Memory for the photos: at most this much, and a quarter of what is free.
    static func budget(available: UInt64 = SplatBudget.availableMemory()) -> Int { Int(min(256 << 20, available / 4)) }

    /// Room for the photos of a scan; nil if there are none or no memory for them.
    static func make(_ cloud: GaussianCloud, frames: [ScanFrameInfo], device: any MTLDevice, budget: Int = budget()) -> MetalPhotoDetails? {
        guard let first = frames.first else { return nil }
        let plan = PhotoDetails.plan(photos: frames.count, width: first.intrinsics.width, height: first.intrinsics.height, budget: budget)
        guard plan.count > 0 else { return nil }
        return try? MetalPhotoDetails(device: device, places: PhotoDetails.places(cloud), capacity: plan.count, width: plan.width, height: plan.height)
    }

    /// Draws the model from every photo and stores the differences; takes
    /// some seconds, not for the main thread.
    /// - Parameters:
    ///   - snapshots: of the whole model, nothing cut away.
    ///   - view: photos close to it come first.
    ///   - proceed: asked before every photo; may block, false ends the loading.
    ///   - added: called after each photo.
    func load(_ snapshots: SplatSnapshots, scan: ScanReconstructor, frames: [ScanFrameInfo], view: Pose? = nil, proceed: () -> Bool = { true },
              added: () -> Void = {}) throws {
        let used = capacity >= frames.count ? frames : (0..<capacity).map { frames[$0 * frames.count / capacity] }
        for i in PhotoDetails.order(used.count, first: view.map { ScanFrameInfo.nearest(PhotoDetails.chosen, to: $0, in: used) } ?? []) {
            guard proceed() else { return }
            try drainingPool {
                let f = used[i], photo = try scan.image(f, width: width)
                // Photos of another size (added with another camera) are left out.
                guard photo.width >= width, photo.height >= height, photo.width - width < 2, photo.height - height < 2 else { return }
                let camera = f.camera(width: photo.width, height: photo.height)
                let picture = try snapshots.image(camera), surface = try snapshots.depth(f.camera(width: width / 2, height: height / 2))
                add(PhotoDetail(photo: photo, picture: picture, depth: surface, camera: camera, blurAt960: f.blurAt960, hidden: try? scan.mask(f)))
                added()
            }
        }
    }
}
#endif
