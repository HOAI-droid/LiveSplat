// Command line entry point of the model registry check.
//
// Compiled together with ModelRegistry.swift and RegistryValidator.swift from
// LiveSplatCore by check-model-registry.sh. Exit code 1 fails the build.
//
// Usage: registry-check --registry <json> --third-party <THIRD_PARTY.md>
//                       --flavor appStore|research [--bundle <dir>]

import Foundation

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data("error: \(message)\n".utf8))
    exit(1)
}

var options: [String: String] = [:]
var arguments = CommandLine.arguments.dropFirst()
while let key = arguments.popFirst() {
    guard key.hasPrefix("--"), let value = arguments.popFirst() else {
        fail("usage: registry-check --registry <json> --third-party <md> --flavor appStore|research [--bundle <dir>]")
    }
    options[String(key.dropFirst(2))] = value
}

guard let registryPath = options["registry"] else { fail("--registry missing") }
guard let thirdPartyPath = options["third-party"] else { fail("--third-party missing") }
guard let flavorName = options["flavor"], let flavor = BuildFlavor(rawValue: flavorName) else {
    fail("--flavor must be one of \(BuildFlavor.allCases.map(\.rawValue))")
}

let registry: ModelRegistry
do {
    registry = try ModelRegistry.load(contentsOf: URL(fileURLWithPath: registryPath))
} catch {
    fail("cannot read model registry \(registryPath): \(error)")
}
guard let thirdParty = try? String(contentsOfFile: thirdPartyPath, encoding: .utf8) else {
    fail("cannot read \(thirdPartyPath)")
}

let bundledFiles = options["bundle"].map { RegistryValidator.findModelFiles(in: URL(fileURLWithPath: $0)) }

let issues = RegistryValidator.validateRegistry(registry)
    + RegistryValidator.validateAgainstThirdParty(registry, thirdPartyMarkdown: thirdParty)
    + RegistryValidator.validate(registry, flavor: flavor, bundledFiles: bundledFiles)

// Xcode shows lines starting with "error:" / "warning:" in the issue navigator.
for issue in issues {
    print("\(issue.severity.rawValue): [model registry] \(issue.message)")
}
let errors = issues.filter { $0.severity == .error }.count
let scanned = bundledFiles.map { "\($0.count) model file(s) in bundle" } ?? "bundle not scanned"
print("model registry: flavor \(flavor.rawValue), \(registry.models.count) registered model(s), \(scanned), \(errors) error(s)")
exit(errors == 0 ? 0 : 1)
