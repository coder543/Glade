import Foundation

#if canImport(CoreAI)
  import CoreAI
  import os
#endif

/// A bundle may explicitly supply an architecture-specific public AoT asset.
/// Core AI validates its compatibility when loading it. Do not silently switch
/// backends or hide a broken compiled asset by falling back to another file.
package enum CoreAIModelAsset {
  static func existing(in directory: URL, named name: String) -> URL? {
    for suffix in ["aimodelc", "aimodel"] {
      let url = directory.appendingPathComponent("\(name).\(suffix)")
      if FileManager.default.fileExists(atPath: url.path) { return url.resolvingSymlinksInPath() }
    }
    return nil
  }

  package static func required(in directory: URL, named name: String) throws -> URL {
    guard let url = existing(in: directory, named: name) else {
      throw STTError.invalidBundle("missing Core AI asset \(name)")
    }
    return url
  }

  #if canImport(CoreAI)
    /// Keep diagnostic details in logs/reports rather than the preparation UI.
    static func diagnosticDescription(_ error: any Error) -> String {
      var details = "\(String(reflecting: type(of: error))): \(error.localizedDescription)\n"
      if let assetError = error as? AssetError {
        details += "Kind: \(assetError.kind)\nDebug: \(assetError.debugMessage ?? "<none>")\n"
      }
      dump(error, to: &details, maxDepth: 8, maxItems: 64)
      return details
    }

    /// An OS purge can remove the ANE program beneath a cached specialization.
    /// Retry once through the public cache API, preserving graph and placement.
    package static func loadFunctions(
      asset: URL, options: SpecializationOptions, names: [String]? = nil,
      onLoad: (@Sendable (String) -> Void)? = nil,
      onRetry: @Sendable (String) async -> Void
    ) async throws -> [String: InferenceFunction] {
      try await loadFunctions(asset: asset, options: options, onLoad: onLoad, onRetry: onRetry) { model in
        var result: [String: InferenceFunction] = [:]
        for name in names ?? Array(model.functionNames) {
          try Task.checkCancellation()
          guard let function = try model.loadFunction(named: name) else {
            throw STTError.missingOutput(name)
          }
          result[name] = function
          onLoad?("loaded_" + name)
        }
        return result
      }
    }

    /// Retry-once load with a caller-supplied extraction step (descriptor
    /// inspection, prefixed result keys, benchmark events). STTErrors
    /// rethrow immediately; other failures delete the cache entry and
    /// retry once, reporting through `onRetry` first.
    package static func loadFunctions(
      asset: URL, options: SpecializationOptions,
      onLoad: (@Sendable (String) -> Void)? = nil,
      onRetry: @Sendable (String) async -> Void,
      load: @escaping @Sendable (AIModel) async throws -> [String: InferenceFunction]
    ) async throws -> [String: InferenceFunction] {
      func attempt() async throws -> [String: InferenceFunction] {
        do {
          let model = try await STTModelCache.load(contentsOf: asset, options: options)
          onLoad?("specialized")
          return try await load(model)
        } catch {
          if !(error is CancellationError) {
            Logger(subsystem: "Glade", category: "Preparation").error(
              "Core AI preparation failed for \(asset.lastPathComponent, privacy: .public): \(diagnosticDescription(error), privacy: .public)"
            )
          }
          throw error
        }
      }
      do { return try await attempt() } catch let error as STTError { throw error } catch {
        try Task.checkCancellation()
        await onRetry(error.localizedDescription)
        try STTModelCache.deleteEntry(for: asset, options: options)
        return try await attempt()
      }
    }
  #endif
}
