// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "LiveSplatCore",
    defaultLocalization: "de",
    platforms: [
        // Deployment targets: see docs/ENTSCHEIDUNGEN.md (E15).
        .iOS(.v26),
        .macOS(.v26),
    ],
    products: [
        .library(name: "LiveSplatCore", targets: ["LiveSplatCore"]),
    ],
    targets: [
        .target(
            name: "LiveSplatCore",
            resources: [
                .copy("Models/model-registry.json"),
                .copy("Legal/third-party-notices.json"),
                .copy("Renderer/Shaders/GaussianSplat.metal"),
                .copy("Depth/Shaders/DepthUpsample.metal"),
                .copy("Trainer/Shaders/SceneTraining.metal"),
            ],
            swiftSettings: [
                .enableUpcomingFeature("ExistentialAny"),
            ]
        ),
        .testTarget(
            name: "LiveSplatCoreTests",
            dependencies: ["LiveSplatCore"],
            resources: [.copy("Fixtures")]
        ),
    ],
    swiftLanguageModes: [.v6]
)
