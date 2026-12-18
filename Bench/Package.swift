// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "Bench",
    platforms: [
        .macOS(.v26),
        .iOS(.v26),
    ],
    products: [
        .library(name: "BenchKit", targets: ["BenchKit"]),
        .executable(name: "livesplat-bench", targets: ["livesplat-bench"]),
    ],
    dependencies: [
        .package(path: "../Packages/LiveSplatCore"),
    ],
    targets: [
        .target(
            name: "BenchKit",
            dependencies: [.product(name: "LiveSplatCore", package: "LiveSplatCore")]
        ),
        .executableTarget(
            name: "livesplat-bench",
            dependencies: ["BenchKit"]
        ),
        .testTarget(
            name: "BenchKitTests",
            dependencies: ["BenchKit"]
        ),
    ],
    swiftLanguageModes: [.v6]
)
