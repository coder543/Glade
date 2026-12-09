#if canImport(CoreAI)
  import CoreAI
  import Foundation
  import Synchronization

  /// Cache used by every Glade runtime, including preparation and recovery.
  /// Set `GladeModelCacheAppGroup` in the host app's Info.plist to share
  /// specializations with other entitled apps using the same model files.
  /// Hosts without that key (including the CLI) retain their app-local cache.
  public enum STTModelCache {
    public struct LoadedPlacement: Sendable {
      public let asset: URL
      public let options: SpecializationOptions
      public let placement: STTModelPlacement
    }
    private struct LoadKey: Hashable, Sendable {
      let url: URL
      let options: SpecializationOptions
    }
    private static let evidence = Mutex(ModelLoadEvidence<LoadKey>())
    public static let appGroupInfoKey = "GladeModelCacheAppGroup"

    private static let configuredCache = Result {
      try resolve(appGroupValue: Bundle.main.object(forInfoDictionaryKey: appGroupInfoKey))
    }

    /// A declared but unavailable group is an error, never a silent local fallback.
    public static func shared() throws -> AIModelCache {
      try configuredCache.get()
    }

    public static func load(contentsOf url: URL, options: SpecializationOptions = .default)
      async throws -> AIModel
    {
      try Task.checkCancellation()
      let key = LoadKey(url: url.resolvingSymlinksInPath(), options: options)
      let generation = evidence.withLock { $0.begin(key) }
      let attempt = ModelPreparationLog.begin(
        asset: key.url, backend: "coreai", operation: "specialize",
        options: [
          "preferredComputeUnit": options.preferredComputeUnitKind.map { String(describing: $0) }
            ?? "default",
          "allowedComputeUnits": options.allowedComputeUnitKinds.map { String(describing: $0) }
            .sorted().joined(separator: ","),
          "expectFrequentReshapes": String(options.expectFrequentReshapes),
          "deviceArchitecture": AIModel.deviceArchitectureName,
        ], logFastUnknownLoads: true)
      do {
        let cache = try shared()
        let model = try await AIModel.specialize(
          contentsOf: key.url, options: options, cache: cache, cachePolicy: .default)
        let elapsed = attempt.elapsedSeconds
        let finishedAt = Date()
        try Task.checkCancellation()
        evidence.withLock { $0.complete(key, generation: generation, bookmark: model.bookmarkData) }
        let bookmark = model.bookmarkData
        let startedAt = attempt.startedAt
        attempt.finish(
          functions: Array(model.functionNames).sorted(), elapsed: elapsed,
          assetHash: STTModelPlacement.entry(from: bookmark)?.modelHash,
          cacheEvidenceProvider: {
            ModelPreparationLog.cacheEvidence(
              artifact: STTModelPlacement.inspect(bookmark: bookmark).cachedArtifact,
              since: startedAt, through: finishedAt)
          })
        return model
      } catch {
        attempt.finish(error: error, cancelled: Task.isCancelled)
        throw error
      }
    }

    /// Inspect only a specialization successfully loaded in this process, using
    /// its current compiler manifest. No placement result is persisted. A fresh
    /// app launch, failed reload or cache invalidation yields unknown, not an old warning.
    public static func placement(
      for url: URL, options: SpecializationOptions = .default
    ) -> STTModelPlacement {
      let key = LoadKey(url: url.resolvingSymlinksInPath(), options: options)
      guard let bookmark = evidence.withLock({ $0.bookmark(for: key) }) else {
        return .unknown("No successful load in the current process")
      }
      guard STTModelPlacement.sourceMatches(bookmark: bookmark, asset: key.url) else {
        return .unknown("The source asset changed since its successful load")
      }
      // A status refresh must never instantiate another AIModel. Inspect its
      // exact recorded artifact directly; a purged artifact returns unknown.
      return STTModelPlacement.inspect(bookmark: bookmark)
    }

    /// User-facing warning when the current-process specialization of an
    /// asset has no Neural Engine program; nil otherwise. Callers combine
    /// this with their own gates (compute policy, per-asset exclusions).
    public static func placementWarning(assetName: String, for url: URL) -> String? {
      placement(for: url).status == .noNeuralEngineRegions
        ? "\(assetName): the current specialization has no Neural Engine program; this component may run slower."
        : nil
    }

    /// Assets loaded in this process, not all entries left behind on disk.
    public static func loadedAssets(in directory: URL) -> [URL] {
      let prefix = directory.resolvingSymlinksInPath().path + "/"
      return evidence.withLock {
        Array(Set($0.keys.filter { $0.url.path.hasPrefix(prefix) }.map(\.url))).sorted {
          $0.path < $1.path
        }
      }
    }
    /// Exact options from successful loads in this process, including stages
    /// deliberately scheduled on CPU/GPU. No stale placement is persisted.
    public static func loadedPlacements(in directory: URL) -> [LoadedPlacement] {
      let prefix = directory.resolvingSymlinksInPath().path + "/"
      let keys = evidence.withLock { $0.keys.filter { $0.url.path.hasPrefix(prefix) } }
      return keys.sorted { $0.url.path < $1.url.path }.map {
        LoadedPlacement(
          asset: $0.url, options: $0.options, placement: placement(for: $0.url, options: $0.options)
        )
      }
    }

    public static func deleteEntry(for url: URL, options: SpecializationOptions) throws {
      let key = LoadKey(url: url.resolvingSymlinksInPath(), options: options)
      evidence.withLock { $0.remove { $0 == key } }
      try shared().deleteEntry(for: url.resolvingSymlinksInPath(), options: options)
    }

    public static func deleteEntries(for url: URL) throws {
      let url = url.resolvingSymlinksInPath()
      evidence.withLock { $0.remove { $0.url == url } }
      try shared().deleteEntries(for: url.resolvingSymlinksInPath())
    }

    /// Invalidate installed graph assets before removing a complete model bundle.
    /// Does not traverse the contents of each graph's package or clear other models.
    public static func deleteEntries(in directory: URL) throws {
      for url in try modelAssets(in: directory) { try deleteEntries(for: url) }
    }

    static func modelAssets(in directory: URL) throws -> [URL] {
      guard FileManager.default.fileExists(atPath: directory.path) else { return [] }
      var enumerationError: (any Error)?
      guard
        let files = FileManager.default.enumerator(
          at: directory, includingPropertiesForKeys: nil,
          options: [.skipsHiddenFiles],
          errorHandler: { _, error in
            enumerationError = error
            return false
          })
      else { throw CocoaError(.fileReadUnknown) }
      var assets: [URL] = []
      for case let url as URL in files where ["aimodel", "aimodelc"].contains(url.pathExtension) {
        assets.append(url)
        files.skipDescendants()
      }
      if let enumerationError { throw enumerationError }
      return assets.sorted { $0.path < $1.path }
    }

    static func resolve(
      appGroupValue: Any?,
      makeGroupCache: (String) -> AIModelCache? = {
        AIModelCache(appGroup: $0)
      }
    ) throws -> AIModelCache {
      guard let appGroupValue else { return .default }
      guard let identifier = appGroupValue as? String, !identifier.isEmpty,
        identifier == identifier.trimmingCharacters(in: .whitespacesAndNewlines)
      else {
        throw ConfigurationError.invalidAppGroup
      }
      guard let cache = makeGroupCache(identifier) else {
        throw ConfigurationError.unavailableAppGroup(identifier)
      }
      return cache
    }

    enum ConfigurationError: Error, LocalizedError {
      case invalidAppGroup
      case unavailableAppGroup(String)

      var errorDescription: String? {
        switch self {
        case .invalidAppGroup:
          "The app's GladeModelCacheAppGroup configuration is invalid."
        case .unavailableAppGroup(let identifier):
          "The shared speech model cache is unavailable for \(identifier). Check the app's signing and App Group entitlement."
        }
      }
    }
  }
#endif
