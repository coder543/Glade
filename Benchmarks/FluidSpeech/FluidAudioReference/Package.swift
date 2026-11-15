// swift-tools-version: 6.2
import PackageDescription

let package = Package(
  name: "FluidSpeechReference",
  platforms: [.macOS("27.0")],
  dependencies: [
    .package(
      url: "https://github.com/altic-dev/FluidAudio.git",
      revision: "386f7195670b77f2954c7ee143ec63fcb50b6c3b")
  ],
  targets: [
    .executableTarget(
      name: "FluidSpeechReference",
      dependencies: [.product(name: "FluidAudio", package: "FluidAudio")])
  ])
