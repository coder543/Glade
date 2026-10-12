// swift-tools-version: 6.2
import PackageDescription

let package = Package(
  name: "FluidKokoroReference",
  platforms: [.macOS("27.0")],
  dependencies: [
    .package(
      url: "https://github.com/FluidInference/FluidAudio.git",
      revision: "0c0f113e8db4b862b19a99ce9fd7c9da73324f5f", traits: [])
  ],
  targets: [
    .executableTarget(
      name: "FluidKokoroReference",
      dependencies: [.product(name: "FluidAudio", package: "FluidAudio")])
  ]
)
