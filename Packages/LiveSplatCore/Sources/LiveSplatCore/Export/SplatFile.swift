// Opens splat files by extension: Inria .ply (also LiveSplat start points)
// .spz and .glb with KHR_gaussian_splatting. Everything comes back in the internal convention.

import Foundation

public enum SplatFile {
    public enum LoadError: Error, LocalizedError {
        case unknownExtension(String)
        public var errorDescription: String? {
            switch self {
            case .unknownExtension(let e): return "Unknown file type .\(e); expected .ply, .spz or .glb"
            }
        }
    }

    public static let extensions = ["ply", "spz", "glb"]

    public static func load(contentsOf url: URL) throws -> GaussianCloud {
        let ext = url.pathExtension.lowercased()
        guard extensions.contains(ext) else { throw LoadError.unknownExtension(ext) }
        let data = try Data(contentsOf: url, options: .mappedIfSafe)
        switch ext {
        case "ply": return try GaussianPLY.read(data)
        case "spz": return try SPZ.read(data)
        default: return try GLTFSplat.readGLB(data)
        }
    }
}
