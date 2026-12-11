// swift-tools-version: 6.2
import PackageDescription

let package = Package(
  name: "GladeDemoTests", platforms: [.macOS("27.0")],
  dependencies: [
    .package(path: ".."), .package(path: "../GladeTools"),
    // DEV OVERRIDE: local sibling checkout while hub v2 is unpushed.
    // Revert to the remote URL pinned at the hub v2 revision before
    // committing/pushing Glade standalone, or resolution breaks.
    .package(path: "../../SwiftModelHub"),
  ],
  targets: [
    .target(
      name: "GladeDemoCore",
      dependencies: [
        .product(name: "Glade", package: "Glade"),
        .product(name: "GladeTools", package: "GladeTools"),
        .product(name: "SwiftModelHub", package: "SwiftModelHub"),
      ],
      path: "App",
      exclude: [
        "GladeDemoApp.swift", "Components.swift", "SpeechViews.swift", "SettingsView.swift",
        "BenchmarkSheet.swift", "Assets.xcassets",
      ]),
    .testTarget(
      name: "GladeDemoTests",
      dependencies: ["GladeDemoCore", .product(name: "GladeTools", package: "GladeTools")],
      path: "Tests"),
  ])
