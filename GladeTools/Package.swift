// swift-tools-version: 6.2
import PackageDescription

let package = Package(
  name: "GladeTools", platforms: [.macOS("27.0"), .iOS("27.0")],
  products: [.library(name: "GladeTools", targets: ["GladeTools"])],
  dependencies: [
    .package(path: ".."),
    .package(url: "https://github.com/coder543/SwiftModelHub.git", branch: "main"),
  ],
  targets: [
    .target(
      name: "GladeTools",
      dependencies: [
        .product(name: "Glade", package: "Glade"), .product(name: "GladeMOSS", package: "Glade"),
        .product(name: "GladeMingTiny", package: "Glade"),
        .product(name: "SwiftModelHub", package: "SwiftModelHub"),
      ], resources: [.process("Resources")]),
    .testTarget(
      name: "GladeToolsTests",
      dependencies: ["GladeTools", .product(name: "Glade", package: "Glade")]),
  ])
