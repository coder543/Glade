import Foundation
import Synchronization

#if canImport(CoreAI)
  import CoreAI
#endif

/// One preparable graph asset within a catalog bundle: the unit
/// clients' preparation queues schedule, deduplicate, and report
/// progress over. Enumerated by
/// `GladeCatalogModel.preparationComponents(at:)`.
public struct GladePreparationComponent: Hashable, Sendable {
  public enum Configuration: Hashable, Sendable {
    case standard
    case cpu
  }

  /// The `.aimodel` asset URL.
  public let url: URL
  /// The catalog bundle directory containing `url`.
  public let directory: URL
  /// Last path component of `url` (e.g. `encoder_0.aimodel`).
  public let assetName: String
  public let configuration: Configuration
  /// The single function to prepare when `preparesAllFunctions` is
  /// false; nil means `main`.
  public let functionName: String?
  public let preparesAllFunctions: Bool
  public let warnsOnMissingANE: Bool

  public init(
    url: URL, configuration: Configuration, functionName: String? = nil,
    preparesAllFunctions: Bool = false, warnsOnMissingANE: Bool = true
  ) {
    self.url = url
    directory = url.deletingLastPathComponent()
    assetName = url.lastPathComponent
    self.configuration = configuration
    self.functionName = functionName
    self.preparesAllFunctions = preparesAllFunctions
    self.warnsOnMissingANE = warnsOnMissingANE
  }
}

/// A component preparation failure with the failing asset and
/// operation preserved, including the underlying framework error
/// chain (kind/debug for Core AI `AssetError`s).
public struct GladePreparationFailure: LocalizedError, Sendable {
  public let assetName: String
  public let operation: String
  public let details: String

  public init(asset: URL, operation: String, underlying error: any Error) {
    assetName = asset.lastPathComponent
    self.operation = operation
    var lines: [String] = []
    func append(_ text: String?) {
      guard let text, !text.isEmpty, !lines.contains(text) else { return }
      lines.append(text)
    }
    var cause: (any Error)? = error
    // Underlying NSError chains may contain the useful compiler/cache cause.
    for _ in 0..<4 {
      guard let error = cause else { break }
      let nsError = error as NSError
      append(error.localizedDescription)
      append("\(nsError.domain) (code \(nsError.code))")
      append(nsError.localizedFailureReason)
      append(nsError.localizedRecoverySuggestion)
      // Swift enum case names can be more specific than localizedDescription.
      append(String(reflecting: error))
      #if canImport(CoreAI)
        if let assetError = error as? AssetError {
          append("Kind: \(assetError.kind)")
          append(assetError.debugMessage)
        }
      #endif
      cause = nsError.userInfo[NSUnderlyingErrorKey] as? any Error
    }
    details = lines.joined(separator: "\n")
  }

  public var errorDescription: String? { "\(assetName): failed while \(operation).\n\(details)" }
}

/// Shared per-component preparation: specialize/load one `.aimodel`
/// asset (all functions or one named function) through the shared
/// retry-once loader, releasing loaded functions before returning
/// so preparing a whole bundle does not retain it in RAM.
///
/// Queueing, deduplication, concurrency, and progress UI stay with
/// the client; this owns only the per-component load semantics both
/// clients duplicated (including retrying once after a cache purge
/// when an OS purge removed the ANE program beneath a cached
/// specialization).
public enum GladeSpeechModelPreparer {
  public static func prepare(_ component: GladePreparationComponent) async throws {
    #if canImport(CoreAI)
      let url = component.url.resolvingSymlinksInPath()
      let options: SpecializationOptions =
        component.configuration == .cpu
        ? .cpuOnly : .init(preferredComputeUnitKind: .neuralEngine)
      let operation = Mutex("specializing model")
      do {
        _ = try await CoreAIModelAsset.loadFunctions(
          asset: url, options: options,
          onRetry: { _ in operation.withLock { $0 = "resetting the specialization cache" } }
        ) { model in
          let names =
            component.preparesAllFunctions ? model.functionNames : [component.functionName ?? "main"]
          guard !names.isEmpty else {
            throw STTError.invalidState("model has no functions to prepare")
          }
          for name in names {
            try Task.checkCancellation()
            operation.withLock { $0 = "loading function \(name)" }
            guard let function = try model.loadFunction(named: name) else {
              throw STTError.missingOutput(name)
            }
            withExtendedLifetime(function) {}
          }
          return [:]
        }
      } catch {
        if error is CancellationError { throw error }
        throw GladePreparationFailure(
          asset: url, operation: operation.withLock { $0 }, underlying: error)
      }
    #else
      throw STTError.unsupportedPlatform
    #endif
  }

  /// ANE placement warning for a component, subject to its
  /// configuration and opt-out flag; nil when placement is fine.
  public static func placementWarning(for component: GladePreparationComponent) -> String? {
    #if canImport(CoreAI)
      guard component.configuration != .cpu, component.warnsOnMissingANE else { return nil }
      return STTModelCache.placementWarning(
        assetName: component.url.lastPathComponent, for: component.url)
    #else
      return nil
    #endif
  }
}

extension GladeCatalogModel {
  private func component(
    in directory: URL, named name: String, configuration: GladePreparationComponent.Configuration,
    preparesAllFunctions: Bool = true
  ) -> GladePreparationComponent {
    GladePreparationComponent(
      url: directory.appendingPathComponent(name + ".aimodel"),
      configuration: configuration, preparesAllFunctions: preparesAllFunctions,
      warnsOnMissingANE: warnsOnMissingANE(assetName: name + ".aimodel"))
  }

  /// Every preparable component of this catalog model as installed
  /// under `directory`: ASR graph assets (plus the CPU Silero VAD
  /// component for models with recording VAD), live-streaming and
  /// diarizer graph roots, and the standalone VAD/aligner bundles.
  /// Families without Core AI graphs (MFA) have no components.
  public func preparationComponents(at directory: URL) throws -> [GladePreparationComponent] {
    switch family {
    case .silero:
      return [
        component(in: directory, named: "silero", configuration: .cpu)
      ]
    case .nemotron:
      return try NemotronModelBundle(directory: directory).modelNames.map {
        component(in: directory, named: $0, configuration: .standard)
      }
    case .diarizer:
      return NemotronDiarizationModelBundle.preparationModelNames.map {
        component(in: directory, named: $0, configuration: .standard)
      }
    case .qwenAligner:
      return try QwenForcedAlignerBundle(directory: directory).modelNames.map {
        component(in: directory, named: $0, configuration: .standard)
      }
    case .mfa:
      return []
    default:
      var components = try speechModelNames(at: directory).map {
        component(in: directory, named: $0, configuration: .standard)
      }
      #if canImport(CoreAI)
        let vad = directory.appendingPathComponent("silero", isDirectory: true)
        if supportsRecordingVAD, FileManager.default.fileExists(atPath: vad.path) {
          _ = try SileroVAD(directory: vad)
          components.append(
            GladePreparationComponent(
              url: vad.appendingPathComponent("silero.aimodel"), configuration: .cpu,
              preparesAllFunctions: true, warnsOnMissingANE: false))
        }
      #endif
      return components
    }
  }
}
