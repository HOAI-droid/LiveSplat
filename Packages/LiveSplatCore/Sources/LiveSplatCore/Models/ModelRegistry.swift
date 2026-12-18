// Model registry with a license field per model.
//
// Every neural network LiveSplat can ship is listed in `model-registry.json`
// and in THIRD_PARTY.md. The registry decides which models a build flavor may
// contain. `RegistryValidator` enforces this at build time (see
// Scripts/check-model-registry.sh) and the app asserts it again at launch.
//
// This file and RegistryValidator.swift only use Foundation, because the build
// phase script compiles them directly with swiftc, outside the package.

import Foundation

/// The two builds LiveSplat produces (decision E10).
public enum BuildFlavor: String, Codable, CaseIterable, Sendable {
    /// Public App Store build: only freely licensed components.
    case appStore
    /// Research build: may additionally contain research-only models.
    case research

    /// Flavor of the binary currently running, set via the Swift compilation
    /// condition `LIVESPLAT_RESEARCH` in the Research build configuration.
    public static var current: BuildFlavor {
        #if LIVESPLAT_RESEARCH
        return .research
        #else
        return .appStore
        #endif
    }
}

/// Which builds a model is cleared for. Mirrors the "Build" column of THIRD_PARTY.md.
public enum ModelClearance: String, Codable, Sendable {
    /// Cleared for the public App Store build (and therefore also for research).
    case appStore
    /// Research build only (e.g. non-commercial research licenses).
    case research
    /// License not yet resolved. Allowed in no build until it is.
    case unresolved

    public func allows(_ flavor: BuildFlavor) -> Bool {
        switch (self, flavor) {
        case (.appStore, _): return true
        case (.research, .research): return true
        case (.research, .appStore), (.unresolved, _): return false
        }
    }

    /// Spelling used in the "Build" column of THIRD_PARTY.md.
    public var thirdPartyLabel: String {
        switch self {
        case .appStore: return "App Store"
        case .research: return "Forschung"
        case .unresolved: return "offen"
        }
    }
}

/// One model in the registry.
public struct ModelEntry: Codable, Hashable, Identifiable, Sendable {
    /// Stable identifier used in code, e.g. "prompt-depth-anything-small".
    public var id: String
    /// Name exactly as in the first column of the THIRD_PARTY.md model table.
    public var name: String
    /// What the model is used for.
    public var purpose: String
    /// SPDX identifier of the weights' license, or "unknown".
    public var license: String
    /// Where the license was read.
    public var licenseURL: String
    public var clearance: ModelClearance
    /// File name of the compiled model inside the app bundle (e.g.
    /// "PromptDepthAnythingSmall.mlmodelc"), or nil while it is not bundled.
    public var bundledResource: String?

    public init(
        id: String,
        name: String,
        purpose: String,
        license: String,
        licenseURL: String,
        clearance: ModelClearance,
        bundledResource: String? = nil
    ) {
        self.id = id
        self.name = name
        self.purpose = purpose
        self.license = license
        self.licenseURL = licenseURL
        self.clearance = clearance
        self.bundledResource = bundledResource
    }
}

/// The decoded registry file.
public struct ModelRegistry: Codable, Hashable, Sendable {
    public var schemaVersion: Int
    public var models: [ModelEntry]

    public init(schemaVersion: Int = 1, models: [ModelEntry]) {
        self.schemaVersion = schemaVersion
        self.models = models
    }

    public static func decode(from data: Data) throws -> ModelRegistry {
        try JSONDecoder().decode(ModelRegistry.self, from: data)
    }

    public static func load(contentsOf url: URL) throws -> ModelRegistry {
        try decode(from: Data(contentsOf: url))
    }

    public func entry(id: String) -> ModelEntry? {
        models.first { $0.id == id }
    }

    /// Models the given flavor may use at runtime.
    public func models(allowedIn flavor: BuildFlavor) -> [ModelEntry] {
        models.filter { $0.clearance.allows(flavor) }
    }

    /// Models whose files are part of the app bundle.
    public var bundledModels: [ModelEntry] {
        models.filter { $0.bundledResource != nil }
    }
}
