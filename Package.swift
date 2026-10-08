// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "STTCoreAI",
    platforms: [.macOS("27.0"), .iOS("27.0"), .watchOS("27.0")],
    products: [
        .library(name: "STTCoreAI", targets: ["STTCoreAI"]),
        .executable(name: "sttcoreai", targets: ["STTCoreAICLI"]),
        .executable(name: "granite-coreai-bench", targets: ["GraniteCoreAIBench"]),
        .executable(name: "turboctc-coreai-bench", targets: ["TurboCTCCoreAIBench"]),
        .executable(name: "parakeet-coreai-bench", targets: ["ParakeetCoreAIBench"]),
        .executable(name: "cohere-coreai-bench", targets: ["CohereCoreAIBench"]),
        .executable(name: "nemotron-coreai-bench", targets: ["NemotronCoreAIBench"]),
        .executable(name: "diarization-coreai-bench", targets: ["DiarizationCoreAIBench"]),
        .executable(name: "qwen-aligner-coreai-bench", targets: ["QwenAlignerCoreAIBench"]),
        .executable(name: "qwen-asr-coreai-bench", targets: ["QwenASRCoreAIBench"]),
        .executable(name: "mfa-align-bench", targets: ["MFAAlignBench"]),
        .executable(name: "kokoro-coreai-bench", targets: ["KokoroCoreAIBench"]),
        .executable(name: "tts-coreai-bench", targets: ["KokoroCoreAIBench"])
    ],
    targets: [
        .target(name: "STTMFA", exclude: ["vendor/provenance.json"], publicHeadersPath: "include", cxxSettings: [
            .headerSearchPath("vendor/kaldi"), .headerSearchPath("vendor/openfst"),
            .define("HAVE_CLAPACK"), .define("ACCELERATE_NEW_LAPACK"),
            .define("KALDI_DOUBLEPRECISION", to: "0"), .define("OPENFST_VER", to: "10803"),
            .define("KALDI_VERSION", to: "\"native-alignment\"")
        ], linkerSettings: [.linkedFramework("Accelerate")]),
        .target(name: "STTAccelerate", cSettings: [
            .define("ACCELERATE_NEW_LAPACK"), .define("ACCELERATE_LAPACK_ILP64")
        ], linkerSettings: [.linkedFramework("Accelerate")]),
        .target(name: "STTCoreAI", dependencies: ["STTAccelerate", "STTMFA"]),
        .executableTarget(name: "STTCoreAICLI", dependencies: ["STTCoreAI"]),
        .executableTarget(name: "GraniteCoreAIBench", dependencies: ["STTCoreAI"]),
        .executableTarget(name: "TurboCTCCoreAIBench", dependencies: ["STTCoreAI"]),
        .executableTarget(name: "ParakeetCoreAIBench", dependencies: ["STTCoreAI"]),
        .executableTarget(name: "CohereCoreAIBench", dependencies: ["STTCoreAI"]),
        .executableTarget(name: "NemotronCoreAIBench", dependencies: ["STTCoreAI"]),
        .executableTarget(name: "DiarizationCoreAIBench", dependencies: ["STTCoreAI"]),
        .executableTarget(name: "QwenAlignerCoreAIBench", dependencies: ["STTCoreAI"]),
        .executableTarget(name: "QwenASRCoreAIBench", dependencies: ["STTCoreAI"]),
        .executableTarget(name: "MFAAlignBench", dependencies: ["STTCoreAI"]),
        .executableTarget(name: "KokoroCoreAIBench", dependencies: ["STTCoreAI"]),
        .testTarget(name: "STTCoreAITests", dependencies: ["STTCoreAI", "STTAccelerate"], resources: [.process("Fixtures")])
    ],
    cxxLanguageStandard: .cxx17
)
