import Foundation
import Testing

@testable import Glade

private func placementManifest(flags: [Any], regionHash: String?, version: String = "7.0.63") throws
  -> Data
{
  var manifest: [String: Any] = [
    "Optimized Modules": ["module": ["Entry Function Attributes": ["frames_3008": flags]]]
  ]
  if let regionHash { manifest["ANERegionsHash"] = ["h16p": regionHash] }
  return try PropertyListSerialization.data(
    fromPropertyList: ["Package Version": [version: manifest]], format: .binary, options: 0)
}

@Test func placementRequiresExplicitEvidenceRatherThanMissingANEFlags() throws {
  let flags: [Any] = ["mps.aneAlignedIO", "mps.disablePreAllocate", "mps.disableNDX"]
  #expect(
    STTModelPlacement.parse(try placementManifest(flags: flags, regionHash: nil)).status == .unknown
  )
  #expect(
    STTModelPlacement.parse(try placementManifest(flags: flags, regionHash: "unexpected")).status
      == .unknown)
  let empty =
    String(repeating: "A", count: 64)
    + "_E3B0C44298FC1C149AFBF4C8996FB92427AE41E4649B934CA495991B7852B855"
  #expect(
    STTModelPlacement.parse(try placementManifest(flags: flags, regionHash: empty)).status
      == .noNeuralEngineRegions)
  #expect(
    STTModelPlacement.parse(
      try placementManifest(flags: flags + [["mps.ane.calleeName": "region"]], regionHash: empty)
    ).status == .unknown)
}

@Test func placementRejectsUnknownVersionsAndPartialPlans() throws {
  let flags: [Any] = [
    "mps.fullyPlacedOnANE", "mps.noGPUActivity", ["mps.ane.calleeName": "region"],
  ]
  #expect(
    STTModelPlacement.parse(try placementManifest(flags: flags, regionHash: "nonempty")).status
      == .fullyNeuralEngine)
  #expect(
    STTModelPlacement.parse(
      try placementManifest(flags: flags, regionHash: "nonempty", version: "8.0")
    ).status == .unknown)
  #expect(
    STTModelPlacement.parse(
      try placementManifest(flags: ["mps.noGPUActivity"], regionHash: "nonempty")
    ).status == .unknown)
  #expect(STTModelPlacement.parse(Data("not a plist".utf8)).status == .unknown)
}

@Test func cacheBookmarkMustContainOnlyBoundedHexKeys() throws {
  func bookmark(_ hash: String) throws -> Data {
    try JSONSerialization.data(withJSONObject: [
      "entryIdentifier": ["modelHash": hash, "optionsHash": String(repeating: "B", count: 64)]
    ])
  }
  #expect(STTModelPlacement.entry(from: try bookmark(String(repeating: "a", count: 64))) != nil)
  for invalid in [
    "../model", "", String(repeating: "a", count: 65), String(repeating: "z", count: 64),
  ] {
    #expect(STTModelPlacement.entry(from: try bookmark(invalid)) == nil)
  }
  #expect(STTModelPlacement.entry(from: Data(repeating: 32, count: 4097)) == nil)
}

@Test func placementMatchesPhoneTraceQualifiedManifests() throws {
  for (fixture, status) in [
    ("PlacementANE", STTModelPlacement.Status.fullyNeuralEngine),
    ("PlacementFallback", .noNeuralEngineRegions),
  ] {
    let url = try #require(Bundle.module.url(forResource: fixture, withExtension: "plist"))
    let report = STTModelPlacement.parse(try Data(contentsOf: url))
    #expect(report.status == status)
    #expect(report.functions.count == 2)
  }
}

@Test func loadEvidenceIsNeverRestoredAcrossSessionsAndLateLoadsCannotRestoreWarnings() {
  var session = ModelLoadEvidence<String>()
  let first = session.begin("encoder")
  session.complete("encoder", generation: first, bookmark: Data([1]))
  #expect(session.bookmark(for: "encoder") == Data([1]))
  #expect(ModelLoadEvidence<String>().bookmark(for: "encoder") == nil)
  let second = session.begin("encoder")
  #expect(session.bookmark(for: "encoder") == nil)
  session.complete("encoder", generation: first, bookmark: Data([1]))
  #expect(session.bookmark(for: "encoder") == nil)
  session.complete("encoder", generation: second, bookmark: Data([2]))
  #expect(session.bookmark(for: "encoder") == Data([2]))
  session.remove { $0 == "encoder" }
  session.complete("encoder", generation: second, bookmark: Data([2]))
  #expect(session.keys.isEmpty)
}

@Test func placementReadsOnlyTheSmallHashSidecarAndRejectsReplacedOrMissingAssets() throws {
  let asset = URL.temporaryDirectory.appending(path: UUID().uuidString + ".aimodel")
  try FileManager.default.createDirectory(at: asset, withIntermediateDirectories: true)
  defer { try? FileManager.default.removeItem(at: asset) }
  let hash = Data(repeating: 0xab, count: 32)
  let bookmark = try JSONSerialization.data(withJSONObject: [
    "entryIdentifier": [
      "modelHash": String(repeating: "AB", count: 32),
      "optionsHash": String(repeating: "B", count: 64),
    ]
  ])
  #expect(!STTModelPlacement.sourceMatches(bookmark: bookmark, asset: asset))
  try hash.write(to: asset.appending(path: "main.hash"))
  #expect(STTModelPlacement.sourceMatches(bookmark: bookmark, asset: asset))
  try Data(repeating: 0xcd, count: 32).write(to: asset.appending(path: "main.hash"))
  #expect(!STTModelPlacement.sourceMatches(bookmark: bookmark, asset: asset))
  try (hash + Data([0])).write(to: asset.appending(path: "main.hash"))
  #expect(!STTModelPlacement.sourceMatches(bookmark: bookmark, asset: asset))
}
