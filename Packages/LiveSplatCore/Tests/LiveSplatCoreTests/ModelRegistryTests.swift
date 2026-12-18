import Foundation
import Testing
@testable import LiveSplatCore

@Suite struct ModelRegistryTests {
    static let repoRoot = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent() // LiveSplatCoreTests
        .deletingLastPathComponent() // Tests
        .deletingLastPathComponent() // LiveSplatCore
        .deletingLastPathComponent() // Packages
        .deletingLastPathComponent() // repo root

    func entry(_ id: String, _ clearance: ModelClearance, license: String = "Apache-2.0", resource: String? = nil) -> ModelEntry {
        ModelEntry(id: id, name: id, purpose: "test", license: license, licenseURL: "https://example.org", clearance: clearance, bundledResource: resource)
    }

    @Test func shippedRegistryIsValid() throws {
        let registry = try ModelRegistry.loadBundled()
        #expect(!registry.models.isEmpty)
        #expect(RegistryValidator.validateRegistry(registry).isEmpty)
        for flavor in BuildFlavor.allCases {
            let issues = RegistryValidator.validate(registry, flavor: flavor)
            #expect(issues.filter { $0.severity == .error }.isEmpty, "\(flavor): \(issues)")
        }
    }

    @Test func shippedRegistryMatchesThirdPartyFile() throws {
        let registry = try ModelRegistry.loadBundled()
        let markdown = try String(contentsOf: Self.repoRoot.appendingPathComponent("THIRD_PARTY.md"), encoding: .utf8)
        let issues = RegistryValidator.validateAgainstThirdParty(registry, thirdPartyMarkdown: markdown)
        #expect(issues.isEmpty, "\(issues)")
    }

    @Test func clearanceMatrix() {
        #expect(ModelClearance.appStore.allows(.appStore))
        #expect(ModelClearance.appStore.allows(.research))
        #expect(!ModelClearance.research.allows(.appStore))
        #expect(ModelClearance.research.allows(.research))
        #expect(!ModelClearance.unresolved.allows(.appStore))
        #expect(!ModelClearance.unresolved.allows(.research))
    }

    @Test func researchModelBreaksAppStoreBuild() {
        let registry = ModelRegistry(models: [
            entry("free", .appStore, resource: "Free.mlmodelc"),
            entry("research", .research, license: "LicenseRef-Apple-AMLR", resource: "Research.mlmodelc"),
        ])
        let appStore = RegistryValidator.validate(registry, flavor: .appStore, bundledFiles: ["Free.mlmodelc", "Research.mlmodelc"])
        #expect(appStore.contains { $0.severity == .error && $0.message.contains("research") })
        let research = RegistryValidator.validate(registry, flavor: .research, bundledFiles: ["Free.mlmodelc", "Research.mlmodelc"])
        #expect(research.filter { $0.severity == .error }.isEmpty)
    }

    @Test func unregisteredModelFileIsAnError() {
        let registry = ModelRegistry(models: [entry("free", .appStore, resource: "Free.mlmodelc")])
        let issues = RegistryValidator.validate(registry, flavor: .research, bundledFiles: ["Free.mlmodelc", "Sneaky.mlpackage"])
        #expect(issues.contains { $0.severity == .error && $0.message.contains("Sneaky.mlpackage") })
    }

    @Test func unresolvedModelIsAllowedNowhere() {
        let registry = ModelRegistry(models: [entry("open", .unresolved, license: "unknown", resource: "Open.mlmodelc")])
        for flavor in BuildFlavor.allCases {
            #expect(!RegistryValidator.validate(registry, flavor: flavor).isEmpty)
        }
    }

    @Test func appStoreClearanceNeedsFreeLicense() {
        let registry = ModelRegistry(models: [entry("bad", .appStore, license: "CC-BY-NC-4.0")])
        #expect(RegistryValidator.validateRegistry(registry).contains { $0.message.contains("CC-BY-NC-4.0") })
    }

    @Test func duplicatesAreRejected() {
        let registry = ModelRegistry(models: [entry("a", .appStore), entry("a", .appStore)])
        #expect(RegistryValidator.validateRegistry(registry).contains { $0.message.contains("duplicate model id") })
    }

    @Test func thirdPartyMismatchIsReported() {
        let markdown = """
        | Modell | Zweck | Lizenz | Build | Status |
        | --- | --- | --- | --- | --- |
        | [m1](https://example.org) | x | MIT | Forschung | ok |
        """
        let registry = ModelRegistry(models: [entry("m1", .appStore, license: "MIT"), entry("m2", .appStore, license: "MIT")])
        let issues = RegistryValidator.validateAgainstThirdParty(registry, thirdPartyMarkdown: markdown)
        #expect(issues.contains { $0.message.contains("'m1'") && $0.message.contains("Forschung") })
        #expect(issues.contains { $0.message.contains("'m2' is missing") })
    }

    @Test func findsModelFilesWithoutDescending() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: dir) }
        try FileManager.default.createDirectory(at: dir.appendingPathComponent("A.mlmodelc/inner.mlmodel"), withIntermediateDirectories: true)
        try Data().write(to: dir.appendingPathComponent("B.mlmodel"))
        try Data().write(to: dir.appendingPathComponent("readme.txt"))
        #expect(RegistryValidator.findModelFiles(in: dir) == ["A.mlmodelc", "B.mlmodel"])
    }
}

@Suite struct LicenseCatalogTests {
    @Test func loadsFromPackageResources() throws {
        let catalog = try LicenseCatalog.load(flavor: .appStore)
        #expect(catalog.models.allSatisfy { $0.clearance.allows(.appStore) })
    }
}

@Suite struct SplatBudgetTests {
    let gib: UInt64 = 1024 * 1024 * 1024

    @Test func neverExceedsCeiling() {
        let budget = SplatBudget(availableBytes: 12 * gib)
        #expect(budget.splatBytes <= SplatBudget.peakCeilingBytes)
    }

    @Test func shrinksWithAvailableMemory() {
        let large = SplatBudget(availableBytes: 3 * gib)
        let small = SplatBudget(availableBytes: 1 * gib)
        #expect(small.maxSplats < large.maxSplats)
        #expect(small.maxSplats > 0)
    }

    @Test func zeroWhenOnlyReserveFits() {
        #expect(SplatBudget(availableBytes: 500 * 1024 * 1024).maxSplats == 0)
    }

    @Test func currentIsPositiveOnHost() {
        #expect(SplatBudget.availableMemory() > 0)
    }
}

@Suite struct MemoryFootprintTests {
    @Test func samplesProcess() throws {
        let sample = try #require(MemoryFootprint.sample())
        #expect(sample.currentBytes > 0)
        #expect(sample.peakBytes >= sample.currentBytes / 2)
    }
}
