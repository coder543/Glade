import Foundation

#if canImport(CoreAI)
  import CoreAI
  import Darwin
#endif

/// Best-effort inspection of the cached compiler plan, not a hardware measurement.
/// Only Foundation file reads and public Core AI APIs are used. Apple's file
/// formats are undocumented: missing, ambiguous or unfamiliar data is unknown.
public struct STTModelPlacement: Codable, Sendable, Equatable {
  public enum Status: String, Codable, Sendable {
    case fullyNeuralEngine
    case noNeuralEngineRegions
    case unknown
  }
  public let status: Status
  public let detail: String
  public let cachedArtifact: URL?
  public let functions: [String]

  static func unknown(_ detail: String, artifact: URL? = nil) -> Self {
    .init(status: .unknown, detail: detail, cachedArtifact: artifact, functions: [])
  }

  struct Entry: Decodable {
    struct Identifier: Decodable {
      let modelHash: String
      let optionsHash: String
    }
    let entryIdentifier: Identifier
  }

  static func entry(from bookmark: Data) -> Entry.Identifier? {
    guard bookmark.count <= 4096,
      let entry = try? JSONDecoder().decode(Entry.self, from: bookmark).entryIdentifier,
      [entry.modelHash, entry.optionsHash].allSatisfy({ value in
        value.utf8.count == 64
          && value.utf8.allSatisfy {
            (48...57).contains($0) || (65...70).contains($0) || (97...102).contains($0)
          }
      })
    else { return nil }
    return entry
  }

  /// The portable asset's small hash sidecar lets inspection reject stale load
  /// evidence after replacement without importing another model or its weights.
  static func sourceMatches(bookmark: Data, asset: URL) -> Bool {
    guard let entry = entry(from: bookmark) else { return false }
    let source = asset.appending(path: "main.hash")
    guard let size = try? source.resourceValues(forKeys: [.fileSizeKey]).fileSize,
      size == 32, let data = try? Data(contentsOf: source), data.count == 32
    else { return false }
    return data.map { String(format: "%02x", $0) }.joined() == entry.modelHash.lowercased()
  }

  /// Parse only the compiler format qualified against hardware traces. A lack
  /// of fully-ANE flags alone is NOT sufficient evidence of fallback.
  static func parse(_ data: Data, artifact: URL? = nil) -> Self {
    guard data.count <= 2 * 1024 * 1024,
      let plist = try? PropertyListSerialization.propertyList(from: data, format: nil)
        as? [String: Any],
      let versions = plist["Package Version"] as? [String: Any], versions.count == 1,
      let version = versions["7.0.63"] as? [String: Any],
      let modules = version["Optimized Modules"] as? [String: [String: Any]], !modules.isEmpty
    else { return .unknown("Unrecognized compiler manifest", artifact: artifact) }
    var functions: [String] = []
    var allFullyANE = true
    var anyANECall = false
    for module in modules.values {
      guard let attributes = module["Entry Function Attributes"] as? [String: [Any]],
        !attributes.isEmpty
      else {
        return .unknown("Missing function placement metadata", artifact: artifact)
      }
      for (name, values) in attributes {
        functions.append(name)
        let flags = values.compactMap { $0 as? String }
        allFullyANE =
          allFullyANE && flags.contains("mps.fullyPlacedOnANE")
          && flags.contains("mps.noGPUActivity")
        anyANECall =
          anyANECall || values.contains { ($0 as? [String: Any])?["mps.ane.calleeName"] != nil }
      }
    }
    let emptySHA256 = "E3B0C44298FC1C149AFBF4C8996FB92427AE41E4649B934CA495991B7852B855"
    let regionHashes = version["ANERegionsHash"] as? [String: String]
    let explicitlyEmpty =
      regionHashes?.isEmpty == false
      && regionHashes!.values.allSatisfy { value in
        let parts = value.split(separator: "_", omittingEmptySubsequences: false)
        return parts.count == 2 && parts[0].count == 64 && parts[1] == emptySHA256
      }
    if allFullyANE && !explicitlyEmpty {
      return .init(
        status: .fullyNeuralEngine,
        detail:
          "Cached compiler metadata marks every function fully on the Neural Engine with no GPU activity.",
        cachedArtifact: artifact, functions: functions.sorted())
    }
    // In the qualified format the suffix is the digest of the ANE region
    // payload. Require the explicit empty-payload digest; absence is unknown.
    if !anyANECall && !allFullyANE && explicitlyEmpty {
      return .init(
        status: .noNeuralEngineRegions,
        detail:
          "Cached compiler metadata contains no Neural Engine region payload. The fallback may use CPU or GPU.",
        cachedArtifact: artifact, functions: functions.sorted())
    }
    return .unknown("Partial or unrecognized placement metadata", artifact: artifact)
  }

  #if canImport(CoreAI)
    /// Inspect an already-specialized model without running it or changing caches.
    public static func inspect(_ model: AIModel) -> Self {
      inspect(bookmark: model.bookmarkData)
    }

    static func inspect(bookmark: Data) -> Self {
      guard let entry = entry(from: bookmark) else {
        return .unknown("Unrecognized model bookmark")
      }
      var size = 0
      guard sysctlbyname("kern.osversion", nil, &size, nil, 0) == 0, size > 1, size < 128 else {
        return .unknown("OS cache version unavailable")
      }
      var bytes = [CChar](repeating: 0, count: size)
      guard sysctlbyname("kern.osversion", &bytes, &size, nil, 0) == 0 else {
        return .unknown("OS cache version unavailable")
      }
      let build = String(
        decoding: bytes.prefix(while: { $0 != 0 }).map { UInt8(bitPattern: $0) }, as: UTF8.self)
      guard
        build.utf8.allSatisfy({
          (48...57).contains($0) || (65...90).contains($0) || (97...122).contains($0)
        })
      else {
        return .unknown("Unrecognized OS cache version")
      }
      // Shared-cache layout has not been qualified. Do not infer a private
      // entry's placement for an app explicitly using the App Group cache.
      guard Bundle.main.object(forInfoDictionaryKey: STTModelCache.appGroupInfoKey) == nil,
        let caches = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first
      else {
        return .unknown("Cache location not qualified for inspection")
      }
      let root = caches.appendingPathComponent("coreai-cache/\(build)").resolvingSymlinksInPath()
      let namespaces: [URL]
      if let bundleID = Bundle.main.bundleIdentifier {
        namespaces = [root.appendingPathComponent(bundleID)]
      } else {
        namespaces =
          (try? FileManager.default.contentsOfDirectory(at: root, includingPropertiesForKeys: nil))
          ?? []
      }
      guard namespaces.count <= 128 else { return .unknown("Ambiguous cache namespace") }
      let candidates = namespaces.map {
        $0.appendingPathComponent("\(entry.modelHash)/\(entry.optionsHash)/model.aimodelx")
          .resolvingSymlinksInPath()
      }.filter {
        $0.path.hasPrefix(root.path + "/") && FileManager.default.fileExists(atPath: $0.path)
      }
      guard candidates.count == 1, let artifact = candidates.first else {
        return .unknown("Exact cached artifact unavailable or ambiguous")
      }
      let manifest = artifact.appendingPathComponent(
        "main-this-delegates/MPSGraph/mpsExecutable.mpsgraphpackage/manifest.plist"
      ).resolvingSymlinksInPath()
      guard manifest.path.hasPrefix(artifact.path + "/"),
        let count = try? manifest.resourceValues(forKeys: [.fileSizeKey]).fileSize,
        count <= 2 * 1024 * 1024,
        let data = try? Data(contentsOf: manifest)
      else { return .unknown("Compiler manifest unavailable", artifact: artifact) }
      return parse(data, artifact: artifact)
    }
  #endif
}
