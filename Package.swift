// swift-tools-version: 6.2
import PackageDescription

let package = Package(
  name: "Glade",
  platforms: [.macOS("27.0"), .iOS("27.0"), .watchOS("27.0")],
  products: [
    .library(name: "Glade", targets: ["Glade"]),
    .executable(name: "granite-nar-coreai-bench", targets: ["GraniteNARCoreAIBench"]),
    .executable(name: "turboctc-coreai-bench", targets: ["TurboCTCCoreAIBench"]),
    .executable(name: "parakeet-coreai-bench", targets: ["ParakeetCoreAIBench"]),
    .executable(name: "cohere-coreai-bench", targets: ["CohereCoreAIBench"]),
    .executable(name: "nemotron-coreai-bench", targets: ["NemotronCoreAIBench"]),
    .executable(name: "diarization-coreai-bench", targets: ["DiarizationCoreAIBench"]),
    .executable(name: "qwen-aligner-coreai-bench", targets: ["QwenAlignerCoreAIBench"]),
    .executable(name: "qwen-asr-coreai-bench", targets: ["QwenASRCoreAIBench"]),
    .executable(name: "mfa-align-bench", targets: ["MFAAlignBench"]),
    .executable(name: "word-alignment-bench", targets: ["WordAlignmentBench"]),
    .executable(name: "vad-coreai-bench", targets: ["VADCoreAIBench"]),
    .executable(name: "kokoro-coreai-bench", targets: ["KokoroCoreAIBench"]),
    // Historical alias: Benchmarks/Paradee documents this name.
    .executable(name: "tts-coreai-bench", targets: ["KokoroCoreAIBench"]),
    .executable(name: "pocket-coreai-bench", targets: ["PocketCoreAIBench"]),
    .executable(name: "ming-tts-bench", targets: ["MingTTSBench"]),
    .executable(name: "ming-tiny-bench", targets: ["MingTinyBench"]),
    .library(name: "GladeMOSS", targets: ["GladeMOSS"]),
    .library(name: "GladeMingTiny", targets: ["GladeMingTiny"]),
    .library(name: "GladeEarlybird", targets: ["GladeEarlybird"]),
    .executable(name: "earlybird-bench", targets: ["EarlybirdBench"]),
    .executable(name: "moss-tts-bench", targets: ["MOSSTTSBench"]),
    .executable(name: "moss-local-bench", targets: ["MOSSLocalBench"]),
    .executable(name: "moss-nano-bench", targets: ["MOSSNanoBench"]),
    .executable(name: "tts-session-bench", targets: ["TTSSessionBench"]),
  ],
  dependencies: [
    .package(url: "https://github.com/ml-explore/mlx-swift", from: "0.32.3")
  ],
  targets: [
    .target(
      name: "MisakiMeCab", exclude: ["vendor/LICENSE", "vendor/provenance.json"],
      publicHeadersPath: "include",
      cxxSettings: [.headerSearchPath("vendor"), .define("HAVE_CONFIG_H")],
      linkerSettings: [.linkedLibrary("iconv")]),
    .target(
      name: "STTMFA", exclude: ["vendor/provenance.json"], publicHeadersPath: "include",
      cxxSettings: [
        .headerSearchPath("vendor/kaldi"), .headerSearchPath("vendor/openfst"),
        .define("HAVE_CLAPACK"), .define("ACCELERATE_NEW_LAPACK"),
        .define("KALDI_DOUBLEPRECISION", to: "0"), .define("OPENFST_VER", to: "10803"),
        .define("KALDI_VERSION", to: "\"native-alignment\""),
      ], linkerSettings: [.linkedFramework("Accelerate")]),
    .target(
      name: "STTAccelerate",
      cSettings: [
        .define("ACCELERATE_NEW_LAPACK"), .define("ACCELERATE_LAPACK_ILP64"),
      ], linkerSettings: [.linkedFramework("Accelerate")]),
    .target(
      name: "Glade", dependencies: ["STTAccelerate", "STTMFA", "MisakiMeCab"],
      resources: [.process("Resources")]),
    .executableTarget(name: "GraniteNARCoreAIBench", dependencies: ["Glade"]),
    .executableTarget(name: "TurboCTCCoreAIBench", dependencies: ["Glade"]),
    .executableTarget(name: "ParakeetCoreAIBench", dependencies: ["Glade"]),
    .executableTarget(name: "CohereCoreAIBench", dependencies: ["Glade"]),
    .executableTarget(name: "NemotronCoreAIBench", dependencies: ["Glade"]),
    .executableTarget(name: "DiarizationCoreAIBench", dependencies: ["Glade"]),
    .executableTarget(name: "QwenAlignerCoreAIBench", dependencies: ["Glade"]),
    .executableTarget(name: "QwenASRCoreAIBench", dependencies: ["Glade"]),
    .executableTarget(name: "MFAAlignBench", dependencies: ["Glade"]),
    .executableTarget(name: "WordAlignmentBench", dependencies: ["Glade"]),
    .executableTarget(name: "VADCoreAIBench", dependencies: ["Glade"]),
    .executableTarget(name: "KokoroCoreAIBench", dependencies: ["Glade"]),
    .executableTarget(name: "PocketCoreAIBench", dependencies: ["Glade"]),
    .executableTarget(name: "MingTTSBench", dependencies: ["Glade"]),
    .executableTarget(
      name: "MingTinyBench",
      dependencies: ["Glade", "GladeMingTiny", .product(name: "MLX", package: "mlx-swift")]),
    // Optional GPU language backend. Existing Core AI clients do not link MLX.
    .target(
      name: "GladeMOSS",
      dependencies: [
        "Glade",
        .product(name: "MLX", package: "mlx-swift"),
        .product(name: "MLXNN", package: "mlx-swift"),
      ]),
    .target(
      name: "GladeMingTiny",
      dependencies: [
        "Glade", "STTAccelerate",
        .product(name: "MLX", package: "mlx-swift"),
        .product(name: "MLXFast", package: "mlx-swift"),
        .product(name: "MLXNN", package: "mlx-swift"),
      ]),
    .target(
      name: "GladeEarlybird",
      dependencies: [
        "Glade", .product(name: "MLX", package: "mlx-swift"),
        .product(name: "MLXNN", package: "mlx-swift"),
      ]),
    .executableTarget(
      name: "EarlybirdBench",
      dependencies: ["Glade", "GladeEarlybird", .product(name: "MLX", package: "mlx-swift")]),
    .testTarget(name: "GladeEarlybirdTests", dependencies: ["Glade", "GladeEarlybird"]),
    .executableTarget(
      name: "MOSSTTSBench",
      dependencies: ["Glade", "GladeMOSS", .product(name: "MLX", package: "mlx-swift")]),
    .executableTarget(
      name: "MOSSLocalBench",
      dependencies: ["Glade", "GladeMOSS", .product(name: "MLX", package: "mlx-swift")]),
    .executableTarget(
      name: "MOSSNanoBench",
      dependencies: ["Glade", "GladeMOSS", .product(name: "MLX", package: "mlx-swift")]),
    .executableTarget(
      name: "TTSSessionBench",
      dependencies: ["Glade", "GladeMOSS", .product(name: "MLX", package: "mlx-swift")]),
    .testTarget(
      name: "GladeMOSSTests",
      dependencies: ["GladeMOSS", .product(name: "MLX", package: "mlx-swift")]),
    .testTarget(
      name: "GladeMingTinyTests",
      dependencies: ["GladeMingTiny", .product(name: "MLX", package: "mlx-swift")],
      resources: [.process("Fixtures")]),
    .testTarget(
      name: "GladeTests", dependencies: ["Glade", "STTAccelerate"],
      resources: [.process("Fixtures")]),
  ],
  cxxLanguageStandard: .cxx17
)
