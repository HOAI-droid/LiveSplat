// Checks the model registry against a build flavor, THIRD_PARTY.md and the
// model files actually present in a built app bundle.
//
// Foundation only: compiled standalone by Scripts/check-model-registry.sh.

import Foundation

public struct RegistryIssue: Hashable, Sendable, CustomStringConvertible {
    public enum Severity: String, Sendable {
        case error
        case warning
    }

    public var severity: Severity
    public var message: String

    public init(_ severity: Severity, _ message: String) {
        self.severity = severity
        self.message = message
    }

    public var description: String { "\(severity.rawValue): \(message)" }
}

public enum RegistryValidator {
    /// Licenses that may appear in the App Store build without further review.
    /// Anything else needs an explicit decision in docs/ENTSCHEIDUNGEN.md and
    /// an extension of this list.
    public static let appStoreLicenses: Set<String> = [
        "MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "ISC", "Zlib", "CC0-1.0",
    ]

    /// File extensions treated as model files when scanning a bundle.
    public static let modelFileExtensions: Set<String> = ["mlmodelc", "mlpackage", "mlmodel"]

    /// Structural checks of the registry itself.
    public static func validateRegistry(_ registry: ModelRegistry) -> [RegistryIssue] {
        var issues: [RegistryIssue] = []
        if registry.schemaVersion != 1 {
            issues.append(.init(.error, "unsupported schemaVersion \(registry.schemaVersion)"))
        }
        var seenIDs: Set<String> = []
        var seenNames: Set<String> = []
        var seenResources: Set<String> = []
        for model in registry.models {
            if !seenIDs.insert(model.id).inserted {
                issues.append(.init(.error, "duplicate model id '\(model.id)'"))
            }
            if !seenNames.insert(model.name).inserted {
                issues.append(.init(.error, "duplicate model name '\(model.name)'"))
            }
            if let resource = model.bundledResource, !seenResources.insert(resource).inserted {
                issues.append(.init(.error, "resource '\(resource)' is claimed by more than one model"))
            }
            if model.license.trimmingCharacters(in: .whitespaces).isEmpty {
                issues.append(.init(.error, "model '\(model.id)' has no license"))
            }
            if model.clearance == .appStore, !appStoreLicenses.contains(model.license) {
                issues.append(.init(
                    .error,
                    "model '\(model.id)' is cleared for the App Store, but license '\(model.license)' is not in the App Store license list"
                ))
            }
        }
        return issues
    }

    /// Every registry entry must appear in THIRD_PARTY.md with the same build clearance.
    public static func validateAgainstThirdParty(
        _ registry: ModelRegistry,
        thirdPartyMarkdown: String
    ) -> [RegistryIssue] {
        let rows = ThirdPartyTable.parseRows(thirdPartyMarkdown)
        var issues: [RegistryIssue] = []
        for model in registry.models {
            guard let row = rows.first(where: { $0.name == model.name }) else {
                issues.append(.init(.error, "model '\(model.name)' is missing in THIRD_PARTY.md"))
                continue
            }
            if row.build != model.clearance.thirdPartyLabel {
                issues.append(.init(
                    .error,
                    "model '\(model.name)': registry says '\(model.clearance.thirdPartyLabel)', THIRD_PARTY.md says '\(row.build)'"
                ))
            }
        }
        return issues
    }

    /// The flavor check: no bundled model may lack clearance for the flavor, and
    /// every model file found in the bundle must be registered.
    ///
    /// - Parameter bundledFiles: names of model files found in the built bundle,
    ///   or nil to check only the registry's own `bundledResource` entries.
    public static func validate(
        _ registry: ModelRegistry,
        flavor: BuildFlavor,
        bundledFiles: [String]? = nil
    ) -> [RegistryIssue] {
        var issues: [RegistryIssue] = []
        for model in registry.bundledModels where !model.clearance.allows(flavor) {
            issues.append(.init(
                .error,
                "model '\(model.id)' (\(model.license), clearance \(model.clearance.rawValue)) is bundled but not allowed in the \(flavor.rawValue) build"
            ))
        }
        guard let bundledFiles else { return issues }

        let byResource = Dictionary(
            registry.bundledModels.map { ($0.bundledResource!, $0) },
            uniquingKeysWith: { first, _ in first }
        )
        for file in bundledFiles {
            guard let model = byResource[file] else {
                issues.append(.init(.error, "model file '\(file)' is in the bundle but not in the model registry"))
                continue
            }
            if !model.clearance.allows(flavor) {
                // Already reported above; keep the message specific to the file.
                issues.append(.init(.error, "model file '\(file)' must not ship in the \(flavor.rawValue) build"))
            }
        }
        for (resource, model) in byResource where !bundledFiles.contains(resource) {
            issues.append(.init(.warning, "model '\(model.id)' declares '\(resource)', but the file is not in the bundle"))
        }
        return issues
    }

    /// Model files (by name) directly or indirectly inside `directory`.
    /// Does not descend into model packages themselves.
    public static func findModelFiles(in directory: URL) -> [String] {
        guard let enumerator = FileManager.default.enumerator(
            at: directory,
            includingPropertiesForKeys: nil
        ) else { return [] }
        var found: [String] = []
        for case let url as URL in enumerator where modelFileExtensions.contains(url.pathExtension) {
            found.append(url.lastPathComponent)
            enumerator.skipDescendants()
        }
        return found.sorted()
    }
}

/// Minimal reader for the Markdown tables in THIRD_PARTY.md.
public enum ThirdPartyTable {
    public struct Row: Hashable, Sendable {
        /// First column with Markdown link syntax removed.
        public var name: String
        /// Content of the "Build" column.
        public var build: String
    }

    public static func parseRows(_ markdown: String) -> [Row] {
        var rows: [Row] = []
        var buildColumn: Int?
        for rawLine in markdown.components(separatedBy: .newlines) {
            let line = rawLine.trimmingCharacters(in: .whitespaces)
            guard line.hasPrefix("|") else {
                buildColumn = nil
                continue
            }
            let cells = splitCells(line)
            if cells.allSatisfy({ $0.allSatisfy { "-: ".contains($0) } }) {
                continue // separator row
            }
            if let column = buildColumn {
                guard column < cells.count, let first = cells.first else { continue }
                rows.append(Row(name: stripLink(first), build: cells[column]))
            } else {
                // Header row of a new table.
                buildColumn = cells.firstIndex(of: "Build")
                if buildColumn == nil { buildColumn = Int.max }
            }
        }
        return rows
    }

    static func splitCells(_ line: String) -> [String] {
        var parts = line.split(separator: "|", omittingEmptySubsequences: false).map {
            $0.trimmingCharacters(in: .whitespaces)
        }
        if parts.first == "" { parts.removeFirst() }
        if parts.last == "" { parts.removeLast() }
        return parts
    }

    /// "[Name](url)" -> "Name"; other text is returned unchanged.
    static func stripLink(_ cell: String) -> String {
        guard cell.hasPrefix("["), let close = cell.range(of: "](") else { return cell }
        return String(cell[cell.index(after: cell.startIndex)..<close.lowerBound])
    }
}
