import Foundation
import Glade

public struct ComponentPlacement: Identifiable, Codable, Sendable {
  public var id: String { asset + options }
  public let asset, options, status, detail: String
}
public enum ModelPreparation {
  public static func family(at directory: URL) throws -> ModelFamily {
    if FileManager.default.fileExists(atPath: directory.appending(path: "acoustic/meta.json").path)
    {
      return .mfa
    }
    if FileManager.default.fileExists(atPath: directory.appending(path: "language").path) {
      return try TTSRuntime.family(at: directory)
    }
    let metadata =
      try JSONSerialization.jsonObject(
        with: Data(contentsOf: directory.appending(path: "metadata.json"))) as? [String: Any]
    if let family = (metadata?["model_family"] as? String).flatMap(ModelFamily.init(rawValue:)),
      [.kokoro, .paradee, .pocket, .mossNano, .mingTTS, .mingTiny].contains(family)
    {
      return family
    }
    if metadata?["model"] as? String == "silero-vad-16k" { return .silero }
    switch metadata?["format"] as? String {
    case "granite-turboctc-coreai-v1": return .turboCTC
    case "parakeet-tdt-coreai-v1": return .parakeet
    case "parakeet-hybrid-coreai-v1": return .hybrid
    case "parakeet-hybrid-coreml-v1": return .hybridCoreML
    case "cohere-transcribe-coreai-v1", "cohere-transcribe-coreai-v2": return .cohere
    case "qwen3-asr-coreai-v1": return .qwenASR
    case "nemotron-rnnt-streaming-coreai-v1": return .nemotron
    case "qwen3-forced-aligner-coreai-v1": return .qwenAligner
    case "nemotron3-diarization-coreai-v1": return .diarizer
    default:
      _ = try GraniteNARModelBundle(directory: directory)
      return .granite
    }
  }
  public static func prepare(directory: URL) async throws -> [ComponentPlacement] {
    switch try family(at: directory) {
    case .kokoro, .paradee, .pocket, .moss, .mossLocal, .mossNano, .mingTTS, .mingTiny:
      let backend = try await TTSRuntime.makeSynthesizer(directory: directory)
      do {
        try await backend.prepare()
        try? await backend.unload()
      } catch {
        try? await backend.unload()
        throw error
      }
    case .mfa:
      let backend = MFAForcedAligner(bundle: try MFAForcedAlignerBundle(directory: directory))
      do {
        try await backend.prepare()
        try? await backend.unload()
      } catch {
        try? await backend.unload()
        throw error
      }
    case .nemotron:
      #if canImport(CoreAI)
        let backend = try NemotronLiveTranscriber(
          bundle: NemotronModelBundle(directory: directory), lowLatencyPreview: true)
        do {
          try await backend.prepare()
          try? await backend.unload()
        } catch {
          try? await backend.unload()
          throw error
        }
      #else
        throw STTError.unsupportedPlatform
      #endif
    case .qwenAligner:
      #if canImport(CoreAI)
        let backend = try QwenForcedAligner(bundle: QwenForcedAlignerBundle(directory: directory))
        do {
          try await backend.prepare()
          try? await backend.unload()
        } catch {
          try? await backend.unload()
          throw error
        }
      #else
        throw STTError.unsupportedPlatform
      #endif
    case .diarizer:
      #if canImport(CoreAI)
        let backend = try NemotronDiarizer(
          bundle: NemotronDiarizationModelBundle(directory: directory))
        do {
          try await backend.prepare()
          try? await backend.unload()
        } catch {
          try? await backend.unload()
          throw error
        }
      #else
        throw STTError.unsupportedPlatform
      #endif
    case .silero:
      #if canImport(CoreAI)
        let backend = try SileroVAD(directory: directory)
        do {
          try await backend.prepare()
          try? await backend.unload()
        } catch {
          try? await backend.unload()
          throw error
        }
      #else
        throw STTError.unsupportedPlatform
      #endif
    default:
      var options = ASROptions()
      options.includeNativeWordTimings = true
      let backend = try ASRRuntime.makeRecognizer(directory: directory, options: options)
      do {
        try await backend.prepare()
        try? await backend.unload()
      } catch {
        try? await backend.unload()
        throw error
      }
    }
    return placements(directory: directory)
  }
  public static func placements(directory: URL) -> [ComponentPlacement] {
    #if canImport(CoreAI)
      return STTModelCache.loadedPlacements(in: directory).map {
        ComponentPlacement(
          asset: $0.asset.lastPathComponent, options: String(describing: $0.options),
          status: $0.placement.status.rawValue, detail: $0.placement.detail)
      }
    #else
      return []
    #endif
  }
  public static func metadata(directory: URL) throws -> String {
    try ["metadata.json", "runtime.json"].compactMap { name -> String? in
      let url = directory.appending(path: name)
      guard FileManager.default.fileExists(atPath: url.path) else { return nil }
      let object = try JSONSerialization.jsonObject(with: Data(contentsOf: url))
      return name + "\n"
        + String(
          decoding: try JSONSerialization.data(
            withJSONObject: object, options: [.prettyPrinted, .sortedKeys]), as: UTF8.self)
    }.joined(separator: "\n\n")
  }
}
