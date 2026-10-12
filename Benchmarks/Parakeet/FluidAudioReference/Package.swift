// swift-tools-version: 6.2
import PackageDescription

// Black-box benchmark only. The Glade library has no FluidAudio dependency.
let package = Package(
  name: "FluidAudioReference",
  platforms: [.macOS("27.0")],
  dependencies: [
    .package(
      url: "https://github.com/FluidInference/FluidAudio",
      revision: "5c51c5c93afff0d89594a2a93c3103e790ba648c")
  ],
  targets: [
    .executableTarget(
      name: "FluidAudioReference",
      dependencies: [
        .product(name: "FluidAudio", package: "FluidAudio")
      ]),
    .executableTarget(
      name: "NemotronFluidReference",
      dependencies: [
        .product(name: "FluidAudio", package: "FluidAudio")
      ]),
    .executableTarget(
      name: "DiarizationFluidReference",
      dependencies: [
        .product(name: "FluidAudio", package: "FluidAudio")
      ]),
  ]
)
