import Foundation

extension ToolModel {
  public func supports(_ locale: Locale) -> Bool {
    guard let code = locale.language.languageCode?.identifier else { return false }
    return languageCodes?.contains(["nb": "no", "fil": "tl", "cmn": "zh"][code] ?? code) == true
  }

  /// Core AI speech distributions that can use the shared native speech lifecycle.
  public var isCoreAISpeechModel: Bool {
    (task == .asr || task == .liveASR) && family != .hybridCoreML
  }

  /// Stable relative directories let clients share one installed bundle.
  public var speechStorageDirectory: String {
    switch id {
    case "granite-4.1": return "GraniteSpeechCoreAI"
    case "granite-5": return "GraniteTurboCTCCoreAI"
    case "cohere": return "CohereTranscribeCoreAI"
    case "qwen-asr": return "QwenASRCoreAI"
    case "parakeet-ultra": return "ParakeetUltraCoreAI"
    case "nemotron-en": return "NemotronCoreAI/nemotronEnglish"
    case "nemotron-multilingual": return "NemotronCoreAI/nemotronMultilingual"
    case "parakeet-v2-fast": return "ParakeetV2CoreAI/fast"
    case "parakeet-v2-quality": return "ParakeetV2CoreAI/quality"
    case "parakeet-v3-fast": return "ParakeetV3CoreAI/fast"
    case "parakeet-v3-quality": return "ParakeetV3CoreAI/quality"
    default:
      if id == "parakeet-110-fast" || id == "parakeet-110-quality" {
        return "Parakeet110CoreAI/" + profile!
      }
      return "Glade/" + id
    }
  }

  public var profile: String? {
    ["fast/", "quality/"].contains(prefix) ? String(prefix.dropLast()) : nil
  }

  public var supportsCohereTranscriptionModes: Bool {
    family == .cohere && (id == "cohere-2" || id == "cohere-2-nano")
  }

  public var supportsRecordingVAD: Bool { !supportsCohereTranscriptionModes }

  public var trimsLongRecordingPauses: Bool {
    supportsRecordingVAD && family.trimsLongRecordingPauses
  }

  public var speechDownloadFiles: [String] {
    let sidecars: [String]
    switch family {
    case .granite: sidecars = ["metadata.json", "embeddings.f16", "tokenizer.json"]
    case .turboCTC: sidecars = ["metadata.json", "tokenizer.json"]
    case .cohere:
      sidecars =
        [
          "metadata.json", "decoder-graph.json", "embeddings.f32", "embeddings.json",
          "vocabulary.json", "prompts.json", "mel-filter.f32", "window.f32",
        ]
        + (supportsCohereTranscriptionModes ? ["tokenizer.json", "alignment-tokenizer.json"] : [])
    case .qwenASR:
      sidecars = [
        "metadata.json", "embeddings.f16", "tokenizer.json", "prompts.json", "mel-filter.f32",
        "window.f32",
      ]
    case .nemotron:
      sidecars = [
        "metadata.json", "embeddings.f16", "vocabulary.json", "mel-filter.f32", "window.f32",
      ]
    case .parakeet, .hybrid:
      var files = [
        "metadata.json", "runtime.json", "vocabulary.json", "mel-filter.f32", "window.f32",
      ]
      if id == "bark-plus" || id == "bark-pro" {
        files += ["decoder.bin", "decoder-packed.json"]
      } else if id.hasPrefix("phonon-") {
        files += ["decoder.i6", "decoder-packed.json"]
      } else {
        files += ["decoder.f32", "decoder.json"]
      }
      if id == "parakeet-ultra" { files += ["vad.f32", "vad.json"] }
      if id == "phonon-size" { files += ["encoder.fv", "encoder-packed.json"] }
      sidecars = files
    default: sidecars = []
    }
    return sidecars + ["LICENSE", "README.md"]
      + (transcriptionStyle != nil || supportsCohereTranscriptionModes ? ["NOTICE"] : [])
  }

  private var speechSourceRepository: String? {
    switch id {
    case "fluid-speech-pro-clean", "fluid-speech-pro-verbatim":
      return "FluidVoice-Labs/fluid-speech-pro"
    case "cohere": return CohereModelBundle.repository
    case "cohere-2": return "CohereLabs/cohere-transcribe-2.0"
    case "cohere-2-nano": return "CohereLabs/cohere-transcribe-2.0-nano"
    case "bark-plus": return "ConwayResearch/Underdog-Bark-3.0-Plus"
    case "bark-pro": return "ConwayResearch/Underdog-Bark-3.0-Pro"
    case "parakeet-ultra": return "moondream/parakeet-ultra"
    case "parakeet-v2-fast", "parakeet-v2-quality": return "nvidia/parakeet-tdt-0.6b-v2"
    case "parakeet-v3-fast", "parakeet-v3-quality": return "nvidia/parakeet-tdt-0.6b-v3"
    case "phonon-lut4", "phonon-lut6", "phonon-size": return "FermionResearch/Phonon-2"
    case "nemotron-en": return "nvidia/nemotron-speech-streaming-en-0.6b"
    case "nemotron-multilingual": return "nvidia/nemotron-3.5-asr-streaming-0.6b"
    default: return nil
    }
  }

  public func speechModelNames(at directory: URL) throws -> [String] {
    switch family {
    case .granite: return try GraniteModelBundle(directory: directory).modelNames
    case .turboCTC: return try TurboCTCModelBundle(directory: directory).modelNames
    case .qwenASR: return try QwenASRModelBundle(directory: directory).modelNames
    case .cohere: return try cohereBundle(at: directory).modelNames
    case .hybrid:
      let bundle = try ParakeetHybridModelBundle(directory: directory)
      guard bundle.profile == profile else {
        throw GraniteError.invalidBundle("Unexpected speech model profile")
      }
      return bundle.modelNames
    case .parakeet:
      let bundle = try ParakeetModelBundle(directory: directory)
      guard bundle.repository == speechSourceRepository,
        profile == nil || bundle.profile == profile,
        transcriptionStyle == nil || bundle.transcriptionStyle == transcriptionStyle?.rawValue,
        id != "parakeet-ultra"
          || (bundle.nativeVAD != nil && bundle.runtimePolicy?.chunkPolicy == "learned")
      else { throw GraniteError.invalidBundle("Unexpected speech model identity or profile") }
      return bundle.modelNames
    case .nemotron:
      let bundle = try NemotronModelBundle(directory: directory)
      guard bundle.repository == speechSourceRepository, bundle.usesANEDecoder else {
        throw GraniteError.invalidBundle("Unexpected streaming speech model")
      }
      return bundle.modelNames
    default: throw GraniteError.invalidBundle("This catalog entry is not a Core AI speech model")
    }
  }

  private func cohereBundle(at directory: URL) throws -> CohereModelBundle {
    let bundle = try CohereModelBundle(directory: directory)
    guard bundle.sourceRepository == speechSourceRepository else {
      throw GraniteError.invalidBundle("Unexpected Cohere speech model")
    }
    return bundle
  }

  public func speechModelFiles(at directory: URL) throws -> [String] {
    let cohere = family == .cohere ? try cohereBundle(at: directory) : nil
    let names = try cohere?.modelNames ?? speechModelNames(at: directory)
    if family == .granite { return try GraniteModelBundle(directory: directory).modelFiles }
    if family == .nemotron { return try NemotronModelBundle(directory: directory).modelFiles }
    let hostTiming =
      cohere?.usesHostTimestampProjection == true ? CohereModelBundle.hostTimestampFiles : []
    return speechDownloadFiles.filter { !["LICENSE", "README.md"].contains($0) }
      + hostTiming
      + names.flatMap { name in
        ["main.mlirb", "main.hash", "metadata.json"].map { name + ".aimodel/" + $0 }
      }
  }

  public func makeSpeechTranscriber(
    at directory: URL, language: String, style: SpeechTranscriptionStyle? = nil
  ) throws -> any GraniteTranscribing {
    guard
      supports(Locale(identifier: language))
        || (supportsCohereTranscriptionModes && language == "auto")
    else {
      throw GraniteError.invalidBundle("Unsupported speech language")
    }
    _ = try speechModelNames(at: directory)
    switch family {
    case .granite: return try GraniteModelBundle(directory: directory).makeTranscriber()
    case .turboCTC: return try TurboCTCModelBundle(directory: directory).makeTranscriber()
    case .cohere:
      return try CohereModelBundle(directory: directory).makeTranscriber(
        language: language, style: style ?? .verbatim)
    case .qwenASR:
      return try QwenASRModelBundle(directory: directory).makeTranscriber(
        language: language == "tl" ? "fil" : language)
    case .hybrid:
      return try ParakeetHybridModelBundle(directory: directory).makeTranscriber(mode: .tdt)
    case .parakeet: return try ParakeetModelBundle(directory: directory).makeTranscriber()
    default: throw GraniteError.invalidBundle("This model requires a streaming speech session")
    }
  }

  public func warnsOnMissingANE(assetName: String) -> Bool {
    family != .parakeet || !["decoder.aimodel", "decoder.aimodelc"].contains(assetName)
  }
}
