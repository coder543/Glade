// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "STTCoreAI",
    platforms: [.macOS("27.0"), .iOS("27.0")],
    products: [
        .library(name: "STTCoreAI", targets: ["STTCoreAI"]),
        .executable(name: "sttcoreai", targets: ["STTCoreAICLI"]),
        .executable(name: "granite-coreai-bench", targets: ["GraniteCoreAIBench"]),
        .executable(name: "turboctc-coreai-bench", targets: ["TurboCTCCoreAIBench"]),
        .executable(name: "parakeet-coreai-bench", targets: ["ParakeetCoreAIBench"])
    ],
    targets: [
        .target(name: "STTCoreAI"),
        .executableTarget(name: "STTCoreAICLI", dependencies: ["STTCoreAI"]),
        .executableTarget(name: "GraniteCoreAIBench", dependencies: ["STTCoreAI"]),
        .executableTarget(name: "TurboCTCCoreAIBench", dependencies: ["STTCoreAI"]),
        .executableTarget(name: "ParakeetCoreAIBench", dependencies: ["STTCoreAI"]),
        .testTarget(name: "STTCoreAITests", dependencies: ["STTCoreAI"])
    ]
)
