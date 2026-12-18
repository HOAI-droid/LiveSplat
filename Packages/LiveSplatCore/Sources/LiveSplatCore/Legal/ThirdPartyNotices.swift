// Data behind the in-app license page.
//
// `third-party-notices.json` lists every third-party code component that is
// compiled into the app, with its full license text (MIT and Apache 2.0 both
// require the notice to ship with the binary). Models come from the model
// registry: every bundled model allowed in the current flavor is shown too.

import Foundation

public struct ThirdPartyNotice: Codable, Hashable, Identifiable, Sendable {
    public var id: String { name }
    public var name: String
    public var version: String
    /// SPDX identifier, e.g. "MIT".
    public var license: String
    public var url: String
    /// Full license and copyright text as required by the license.
    public var text: String

    public init(name: String, version: String, license: String, url: String, text: String) {
        self.name = name
        self.version = version
        self.license = license
        self.url = url
        self.text = text
    }
}

public struct ThirdPartyNotices: Codable, Hashable, Sendable {
    public var schemaVersion: Int
    public var notices: [ThirdPartyNotice]

    public init(schemaVersion: Int = 1, notices: [ThirdPartyNotice]) {
        self.schemaVersion = schemaVersion
        self.notices = notices
    }
}

/// Everything the license page needs, loaded from the package resources.
public struct LicenseCatalog: Sendable {
    public var notices: [ThirdPartyNotice]
    /// Models that ship in this build.
    public var models: [ModelEntry]

    public init(notices: [ThirdPartyNotice], models: [ModelEntry]) {
        self.notices = notices
        self.models = models
    }

    public static func load(flavor: BuildFlavor = .current) throws -> LicenseCatalog {
        let notices = try JSONDecoder().decode(
            ThirdPartyNotices.self,
            from: Data(contentsOf: try resourceURL("third-party-notices", "json"))
        )
        let registry = try ModelRegistry.loadBundled()
        let models = registry.bundledModels.filter { $0.clearance.allows(flavor) }
        return LicenseCatalog(notices: notices.notices, models: models)
    }
}

public extension ModelRegistry {
    /// The registry shipped as a package resource.
    static func loadBundled() throws -> ModelRegistry {
        try load(contentsOf: resourceURL("model-registry", "json"))
    }
}

struct MissingResourceError: Error, CustomStringConvertible {
    var name: String
    var description: String { "package resource '\(name)' not found" }
}

func resourceURL(_ name: String, _ ext: String) throws -> URL {
    guard let url = Bundle.module.url(forResource: name, withExtension: ext) else {
        throw MissingResourceError(name: "\(name).\(ext)")
    }
    return url
}
