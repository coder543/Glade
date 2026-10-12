#if canImport(CoreAI)
  import CoreAI
  import Foundation
  import Testing
  @testable import Glade

  @Test func commandLineHostsKeepTheDefaultCache() throws {
    let cache = try STTModelCache.resolve(appGroupValue: nil) { _ in
      Issue.record("A host without an App Group must not request a group cache")
      return nil
    }
    #expect(cache === AIModelCache.default)
  }

  @Test func modelRemovalFindsNestedAssetsWithoutEnteringGraphPackages() throws {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
      .resolvingSymlinksInPath()
    defer { try? FileManager.default.removeItem(at: root) }
    for path in [
      "encoder.aimodel/internal.aimodel", "silero/silero.aimodel", "head.aimodelc",
      ".staging/draft.aimodel",
    ] {
      try FileManager.default.createDirectory(
        at: root.appendingPathComponent(path), withIntermediateDirectories: true)
    }
    let actual = try STTModelCache.modelAssets(in: root).map { $0.resolvingSymlinksInPath() }
    let expected = ["encoder.aimodel", "head.aimodelc", "silero/silero.aimodel"].map {
      root.appendingPathComponent($0).resolvingSymlinksInPath()
    }
    #expect(actual == expected)
    #expect(try STTModelCache.modelAssets(in: root.appendingPathComponent("missing")).isEmpty)
  }

  @Test func anUnavailableSharedCacheDoesNotFallBackToPrivateSpecialization() {
    #expect(throws: STTModelCache.ConfigurationError.self) {
      try STTModelCache.resolve(appGroupValue: "group.example.Models") { identifier in
        #expect(identifier == "group.example.Models")
        return nil
      }
    }
  }

  @Test func malformedGroupConfigurationDoesNotSelectTheDefaultCache() {
    for value: Any in ["", " group.example.Models", 123, false] {
      #expect(throws: STTModelCache.ConfigurationError.self) {
        try STTModelCache.resolve(appGroupValue: value) { _ in
          Issue.record("Malformed configuration must be rejected before opening a cache")
          return .default
        }
      }
    }
  }
#endif
