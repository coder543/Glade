import Foundation

public enum GladeCatalogError: Error, LocalizedError, Sendable {
  case invalid(String)
  public var errorDescription: String? {
    if case .invalid(let message) = self { message } else { nil }
  }
}

public enum ModelTask: String, Codable, Sendable, CaseIterable {
  case asr, liveASR, tts, alignment, diarization, vad
}
public enum SpeechTranscriptionStyle: String, Codable, Sendable {
  case clean, verbatim

  public var description: String {
    switch self {
    case .clean: "Removes fillers and repetitions"
    case .verbatim: "Keeps fillers and repetitions"
    }
  }
}
public enum ModelFamily: String, Codable, Sendable {
  case granite, turboCTC, parakeet, hybrid, hybridCoreML, cohere, qwenASR, nemotron, qwenAligner,
    mfa, diarizer, silero
  case kokoro, paradee, pocket, moss, mossLocal, mossNano, mingTTS
  case mingTiny = "mingTinyTTS"

  public var acceptsReferenceAudio: Bool {
    [.pocket, .moss, .mossLocal, .mossNano, .mingTTS, .mingTiny].contains(self)
  }
  public var supportsUnconditionedVoice: Bool {
    [.moss, .mossLocal, .mossNano, .mingTTS].contains(self)
  }

  public var trimsLongRecordingPauses: Bool { self == .cohere || self == .qwenASR }
}

public struct GladeCatalogModel: Identifiable, Hashable, Codable, Sendable {
  public let id, name, repository, prefix: String
  public let task: ModelTask
  public let family: ModelFamily
  public let languageCodes: Set<String>?
  public let transcriptionStyle: SpeechTranscriptionStyle?
  public init(
    _ id: String, _ name: String, _ repository: String, prefix: String = "", task: ModelTask,
    family: ModelFamily, languages: Set<String>? = nil,
    transcriptionStyle: SpeechTranscriptionStyle? = nil
  ) {
    self.id = id
    self.name = name
    self.repository = repository
    self.prefix = prefix
    self.task = task
    self.family = family
    self.languageCodes = languages
    self.transcriptionStyle = transcriptionStyle
  }
  public var sourceURL: URL {
    URL(string: "https://huggingface.co")!.appendingPathComponent(repository)
  }
  public var supportsRecorder: Bool { task == .asr || task == .liveASR }

  /// Select one runtime distribution, excluding other profiles and archives.
  public func includes(_ path: String) -> Bool {
    let components = path.split(separator: "/").map(String.init)
    guard let first = components.first, !first.hasPrefix("."),
      !components.contains(where: { $0 == ".." || $0 == "." })
    else { return false }
    if isCoreAISpeechModel && components.count == 1 {
      return speechDownloadFiles.contains(path) || path == "NOTICE"
        || (supportsCohereTranscriptionModes && CohereModelBundle.hostTimestampFiles.contains(path))
    }
    if family == .mfa {
      return MFAForcedAlignerBundle.requiredFiles.contains(path)
        || ["LICENSE", "NOTICE"].contains(path)
    }
    if [.moss, .mossLocal].contains(family) {
      if ["language", "codec"].contains(first) { return true }
      return ["metadata.json", "LICENSE", "NOTICE", "README.md"].contains(path)
    }
    if family == .mossNano, first == "codec" { return true }
    if family == .mingTiny, ["language", "audio", "speaker"].contains(first) { return true }
    if [.kokoro, .paradee, .mingTTS].contains(family), first == "frontend" { return true }
    if family == .pocket, first == "profiles" { return true }
    if components.count > 1 {
      return first.hasSuffix(".aimodel") || first.hasSuffix(".aimodelc")
        || family == .hybridCoreML && first.hasSuffix(".mlmodelc")
    }
    return ["json", "f16", "f32", "bin", "safetensors"].contains(URL(filePath: path).pathExtension)
      || ["LICENSE", "NOTICE", "CODE-LICENSE", "README.md"].contains(path)
  }

}

public enum GladeModelCatalog {
  private static var coreMLPrefix: String {
    #if os(iOS)
      "coreml-ios/"
    #elseif os(watchOS)
      "coreml-watch/"
    #else
      "coreml-macos/"
    #endif
  }
  public static let models: [GladeCatalogModel] = [
    .init(
      "fluid-speech-pro-clean", "Fluid Speech Pro · Clean", "coder543/fluid-speech-pro-glade",
      prefix: "clean/", task: .asr, family: .parakeet,
      languages: [
        "bg", "hr", "cs", "da", "nl", "en", "et", "fi", "fr", "de", "el", "hu", "it", "lv", "lt",
        "mt", "pl", "pt", "ro", "sk", "sl", "es", "sv", "ru", "uk",
      ], transcriptionStyle: .clean),
    .init(
      "fluid-speech-pro-verbatim", "Fluid Speech Pro · Verbatim", "coder543/fluid-speech-pro-glade",
      prefix: "verbatim/", task: .asr, family: .parakeet,
      languages: [
        "bg", "hr", "cs", "da", "nl", "en", "et", "fi", "fr", "de", "el", "hu", "it", "lv", "lt",
        "mt", "pl", "pt", "ro", "sk", "sl", "es", "sv", "ru", "uk",
      ], transcriptionStyle: .verbatim),
    .init(
      "cohere-2", "Cohere Transcribe 2.0", "coder543/cohere-transcribe-2.0-glade",
      task: .asr, family: .cohere, languages: CohereModelBundle.languages),
    .init(
      "cohere-2-nano", "Cohere Transcribe 2.0 Nano", "coder543/cohere-transcribe-2.0-nano-glade",
      task: .asr, family: .cohere, languages: CohereModelBundle.languages),
    .init(
      "cohere", "Cohere Transcribe", "coder543/cohere-transcribe-glade", task: .asr,
      family: .cohere,
      languages: [
        "en", "fr", "de", "es", "it", "pt", "nl", "pl", "el", "ar", "ja", "zh", "vi", "ko",
      ]
    ),
    .init(
      "qwen-asr", "Qwen3-ASR 1.7B", "coder543/qwen3-asr-1.7b-glade", task: .asr, family: .qwenASR,
      languages: [
        "ar", "yue", "zh", "cs", "da", "nl", "en", "tl", "fi", "fr", "de", "el", "hi", "hu", "id",
        "it", "ja", "ko", "mk", "ms", "fa", "pl", "pt", "ro", "ru", "es", "sv", "th", "tr", "vi",
      ]),
    .init(
      "parakeet-ultra", "Parakeet Ultra", "coder543/parakeet-ultra-glade", task: .asr,
      family: .parakeet,
      languages: [
        "bg", "hr", "cs", "da", "nl", "en", "et", "fi", "fr", "de", "el", "hu", "it", "lv", "lt",
        "mt", "pl", "pt", "ro", "sk", "sl", "es", "sv", "ru", "uk",
      ]),
    .init(
      "bark-plus", "Bark 3.0 Plus", "coder543/underdog-bark-3.0-plus-glade", task: .asr,
      family: .parakeet, languages: ["en"]),
    .init(
      "bark-pro", "Bark 3.0 Pro", "coder543/underdog-bark-3.0-pro-glade", task: .asr,
      family: .parakeet, languages: ["en"]),
    .init(
      "parakeet-v2-fast", "Parakeet TDT V2 · Fast", "coder543/parakeet-v2-glade", prefix: "fast/",
      task: .asr, family: .parakeet, languages: ["en"]),
    .init(
      "parakeet-v2-quality", "Parakeet TDT V2 · Quality", "coder543/parakeet-v2-glade",
      prefix: "quality/", task: .asr, family: .parakeet, languages: ["en"]),
    .init(
      "parakeet-v3-fast", "Parakeet TDT V3 · Fast", "coder543/parakeet-v3-glade", prefix: "fast/",
      task: .asr, family: .parakeet,
      languages: [
        "bg", "hr", "cs", "da", "nl", "en", "et", "fi", "fr", "de", "el", "hu", "it", "lv", "lt",
        "mt", "pl", "pt", "ro", "sk", "sl", "es", "sv", "ru", "uk",
      ]),
    .init(
      "parakeet-v3-quality", "Parakeet TDT V3 · Quality", "coder543/parakeet-v3-glade",
      prefix: "quality/", task: .asr, family: .parakeet,
      languages: [
        "bg", "hr", "cs", "da", "nl", "en", "et", "fi", "fr", "de", "el", "hu", "it", "lv", "lt",
        "mt", "pl", "pt", "ro", "sk", "sl", "es", "sv", "ru", "uk",
      ]),
    .init(
      "granite-5", "Granite Speech 5.0 TurboCTC", "coder543/granite-speech-5.0-470m-turboctc-glade",
      task: .asr, family: .turboCTC, languages: ["en", "fr", "de", "es", "pt", "it", "ja"]),
    .init(
      "granite-4.1", "Granite Speech 4.1 NAR", "coder543/granite-speech-4.1-2b-nar-glade",
      task: .asr,
      family: .granite, languages: ["en", "fr", "de", "es", "pt"]),
    .init(
      "parakeet-110-fast", "Parakeet TDT 110M · Fast", "coder543/parakeet-tdt-ctc-110m-glade",
      prefix: "fast/", task: .asr, family: .hybrid, languages: ["en"]),
    .init(
      "parakeet-110-quality", "Parakeet TDT 110M · Quality", "coder543/parakeet-tdt-ctc-110m-glade",
      prefix: "quality/", task: .asr, family: .hybrid, languages: ["en"]),
    .init(
      "parakeet-110-coreml", "Parakeet TDT 110M · Core ML",
      "coder543/parakeet-tdt-ctc-110m-glade", prefix: coreMLPrefix, task: .asr,
      family: .hybridCoreML, languages: ["en"]),
    .init(
      "phonon-lut4", "Phonon-2 · Compact", "coder543/phonon-2-glade-experimental", prefix: "lut4/",
      task: .asr, family: .parakeet,
      languages: ["en"]),
    .init(
      "phonon-lut6", "Phonon-2 · Fast", "coder543/phonon-2-glade-experimental", prefix: "lut6/",
      task: .asr, family: .parakeet,
      languages: ["en"]),
    .init(
      "phonon-size", "Phonon-2 · Smallest", "coder543/phonon-2-glade-experimental", prefix: "size/",
      task: .asr, family: .parakeet,
      languages: ["en"]),
    .init(
      "nemotron-en", "Nemotron English", "coder543/nemotron-speech-streaming-en-0.6b-glade",
      task: .liveASR, family: .nemotron, languages: ["en"]),
    .init(
      "nemotron-multilingual", "Nemotron Multilingual",
      "coder543/nemotron-3.5-asr-streaming-0.6b-glade", task: .liveASR, family: .nemotron,
      languages: [
        "en", "es", "fr", "it", "pt", "nl", "de", "tr", "ru", "ar", "hi", "ja", "ko", "vi", "uk",
        "pl", "sv", "cs", "no", "da", "bg", "fi", "hr", "sk", "zh", "hu", "ro", "et",
      ]),
    .init("kokoro", "Kokoro-82M", "coder543/kokoro-82m-glade", task: .tts, family: .kokoro),
    .init("paradee", "Paradee-8M v1.1", "coder543/paradee-8m-glade", task: .tts, family: .paradee),
    .init(
      "paradee-v1", "Paradee-8M v1.0", "coder543/paradee-8m-glade", prefix: "v1.0/",
      task: .tts, family: .paradee),
    .init("pocket", "Pocket TTS", "coder543/pocket-tts-glade", task: .tts, family: .pocket),
    .init(
      "pocket-18m", "Pocket TTS 18.2M", "coder543/pocket-tts-glade",
      prefix: "small/18m/", task: .tts, family: .pocket),
    .init(
      "pocket-18m-refl", "Pocket TTS 18.2M · REFL", "coder543/pocket-tts-glade",
      prefix: "small/18m-refl/", task: .tts, family: .pocket),
    .init(
      "pocket-7m", "Pocket TTS 6.9M", "coder543/pocket-tts-glade",
      prefix: "small/7m/", task: .tts, family: .pocket),
    .init(
      "pocket-7m-refl", "Pocket TTS 6.9M · REFL", "coder543/pocket-tts-glade",
      prefix: "small/7m-refl/", task: .tts, family: .pocket),
    .init(
      "pocket-2m", "Pocket TTS 1.9M", "coder543/pocket-tts-glade",
      prefix: "small/2m/", task: .tts, family: .pocket),
    .init(
      "pocket-2m-refl", "Pocket TTS 1.9M · REFL", "coder543/pocket-tts-glade",
      prefix: "small/2m-refl/", task: .tts, family: .pocket),
    .init(
      "ming-tts-0.5b", "Ming 3.0 TTS 0.5B", "coder543/ming-3.0-tts-0.5b-glade",
      task: .tts, family: .mingTTS),
    .init(
      "ming-tts-tiny", "Ming 3.0 TTS Tiny", "coder543/ming-3.0-tts-tiny-glade",
      task: .tts, family: .mingTiny),
    .init("moss", "MOSS-TTS 1.5", "coder543/moss-tts-v1.5-glade", task: .tts, family: .moss),
    .init(
      "moss-local", "MOSS-TTS Local 1.5", "coder543/moss-tts-local-transformer-v1.5-glade",
      task: .tts, family: .mossLocal),
    .init(
      "moss-nano", "MOSS-TTS Nano 100M", "coder543/moss-tts-nano-100m-glade",
      task: .tts, family: .mossNano),
    .init(
      "mfa", "English MFA word alignment", MFAForcedAlignerBundle.repository, task: .alignment,
      family: .mfa),
    .init(
      "qwen-aligner", "Qwen3 ForcedAligner", "coder543/qwen3-forced-aligner-glade",
      task: .alignment, family: .qwenAligner),
    .init(
      "diarizer-live", "Nemotron Diarization · Live", "coder543/nemotron-3-diarization-glade",
      prefix: "fast32/", task: .diarization, family: .diarizer),
    .init(
      "diarizer-quality", "Nemotron Diarization · Quality", "coder543/nemotron-3-diarization-glade",
      prefix: "fast128/", task: .diarization, family: .diarizer),
    .init("silero", "Silero VAD", "coder543/silero-vad-glade", task: .vad, family: .silero),
  ]
  public static func model(_ id: String) throws -> GladeCatalogModel {
    guard let model = models.first(where: { $0.id == id }) else {
      throw GladeCatalogError.invalid("Unknown model: \(id). Use 'glade models list'.")
    }
    return model
  }

  /// Non-throwing catalog lookup by id; nil when the id is unknown.
  public static func model(id: String) -> GladeCatalogModel? {
    models.first(where: { $0.id == id })
  }

  /// Canonical catalog spelling of a language tag, folding bundle prompt
  /// aliases (nb/no, fil/tl, cmn/zh) into the catalog's code.
  public static func canonicalLanguageCode(_ tag: String) -> String {
    canonicalCatalogLanguageCode(tag)
  }
}
