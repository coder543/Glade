// swift-tools-version: 6.2
import PackageDescription

let package = Package(
  name: "GladeDemoTests", platforms: [.macOS("27.0")],
  dependencies: [
    .package(path: ".."), .package(path: "../GladeTools"),
    .package(url: "https://github.com/coder543/SwiftModelHub.git", branch: "main"),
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
