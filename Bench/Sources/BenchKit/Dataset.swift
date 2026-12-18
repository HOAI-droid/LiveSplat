// Reference dataset in Nerfstudio format (transforms.json + images), as
// written by the capture app (M1) and read by gsplat, Brush and Nerfstudio.

import Foundation

public struct BenchDataset: Sendable {
    public struct Frame: Hashable, Sendable {
        /// Path as written in transforms.json, relative to the dataset root.
        public var filePath: String
        public var url: URL
        /// File name without extension; renders are matched by this stem.
        public var stem: String { url.deletingPathExtension().lastPathComponent }
    }

    public enum SplitSource: String, Codable, Sendable {
        /// `test_filenames` (or `val_filenames`) from transforms.json.
        case explicit
        /// Every n-th frame, sorted by file path (Mip-NeRF 360 / 3DGS convention).
        case everyNth
    }

    public var name: String
    public var root: URL
    public var frames: [Frame]
    public var testFrames: [Frame]
    public var splitSource: SplitSource

    public static let defaultHoldoutEvery = 8

    public enum LoadError: Error, CustomStringConvertible {
        case missingTransforms(URL)
        case malformed(URL, String)

        public var description: String {
            switch self {
            case .missingTransforms(let url): return "no transforms.json in \(url.path)"
            case .malformed(let url, let reason): return "malformed \(url.path): \(reason)"
            }
        }
    }

    public static func load(root: URL, holdoutEvery: Int = defaultHoldoutEvery) throws -> BenchDataset {
        precondition(holdoutEvery > 1)
        let transformsURL = root.appendingPathComponent("transforms.json")
        guard FileManager.default.fileExists(atPath: transformsURL.path) else {
            throw LoadError.missingTransforms(root)
        }
        let object = try JSONSerialization.jsonObject(with: Data(contentsOf: transformsURL))
        guard let json = object as? [String: Any], let rawFrames = json["frames"] as? [[String: Any]] else {
            throw LoadError.malformed(transformsURL, "expected an object with a 'frames' array")
        }
        var frames: [Frame] = []
        for raw in rawFrames {
            guard let path = raw["file_path"] as? String else {
                throw LoadError.malformed(transformsURL, "frame without 'file_path'")
            }
            frames.append(Frame(filePath: path, url: root.appendingPathComponent(path).standardizedFileURL))
        }
        frames.sort { $0.filePath < $1.filePath }
        guard !frames.isEmpty else { throw LoadError.malformed(transformsURL, "no frames") }

        let explicit = (json["test_filenames"] as? [String]) ?? (json["val_filenames"] as? [String])
        let testFrames: [Frame]
        let source: SplitSource
        if let explicit, !explicit.isEmpty {
            let wanted = Set(explicit.map { normalize($0) })
            testFrames = frames.filter { wanted.contains(normalize($0.filePath)) }
            guard testFrames.count == wanted.count else {
                throw LoadError.malformed(transformsURL, "test_filenames lists files that are not frames")
            }
            source = .explicit
        } else {
            testFrames = frames.enumerated().filter { $0.offset % holdoutEvery == 0 }.map(\.element)
            source = .everyNth
        }
        return BenchDataset(
            name: root.lastPathComponent,
            root: root,
            frames: frames,
            testFrames: testFrames,
            splitSource: source
        )
    }

    private static func normalize(_ path: String) -> String {
        path.hasPrefix("./") ? String(path.dropFirst(2)) : path
    }
}
