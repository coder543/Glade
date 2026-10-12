// swift-tools-version: 6.2
import PackageDescription

let package = Package(
  name: "FluidPhononReference",
  platforms: [.macOS("27.0")],
  dependencies: [
    .package(
      url: "https://github.com/FluidInference/FluidAudio.git",
      revision: "ea63ac36fcadb8a6611d0f58a8e4a0e7dd4381e2")
  ],
  targets: [
    .executableTarget(
      name: "FluidPhononReference",
      dependencies: [.product(name: "FluidAudio", package: "FluidAudio")])
  ]
)
