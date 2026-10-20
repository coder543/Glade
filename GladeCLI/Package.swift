// swift-tools-version: 6.2
import PackageDescription

let package = Package(
  name: "GladeCLI", platforms: [.macOS("27.0")],
  products: [.executable(name: "glade", targets: ["GladeCLI"])],
  dependencies: [
    .package(path: ".."), .package(path: "../GladeTools"),
    .package(url: "https://github.com/ml-explore/mlx-swift", from: "0.32.3"),
  ],
  targets: [
    .executableTarget(
      name: "GladeCLI",
      dependencies: [
        .product(name: "Glade", package: "Glade"), .product(name: "GladeMOSS", package: "Glade"),
        .product(name: "GladeMingTiny", package: "Glade"),
        .product(name: "GladeTools", package: "GladeTools"),
        .product(name: "MLX", package: "mlx-swift"),
      ]),
    .testTarget(
      name: "GladeCLITests",
      dependencies: ["GladeCLI", .product(name: "GladeTools", package: "GladeTools")]),
  ])
