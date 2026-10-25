import Foundation
import Glade
import GladeMOSS
import GladeMingTiny

public enum ToolError: Error, LocalizedError, Sendable {
  case invalid(String)
  public var errorDescription: String? {
    if case .invalid(let message) = self { message } else { nil }
  }
}

public enum ModelTask: String, Codable, Sendable, CaseIterable {
  case asr, liveASR, tts, alignment, diarization, vad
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
}

public struct ToolModel: Identifiable, Hashable, Codable, Sendable {
  public let id, name, repository, prefix: String
  public let task: ModelTask
  public let family: ModelFamily
  public init(
    _ id: String, _ name: String, _ repository: String, prefix: String = "", task: ModelTask,
    family: ModelFamily
  ) {
    self.id = id
    self.name = name
    self.repository = repository
    self.prefix = prefix
    self.task = task
    self.family = family
  }
  public var sourceURL: URL { URL(string: "https://huggingface.co/" + repository)! }
  public var supportsRecorder: Bool { task == .asr || task == .liveASR }

  /// Select one runtime distribution, excluding other profiles and archives.
  public func includes(_ path: String) -> Bool {
    let components = path.split(separator: "/").map(String.init)
    guard let first = components.first, !first.hasPrefix("."),
      !components.contains(where: { $0 == ".." || $0 == "." })
    else { return false }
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

  public func validate(at directory: URL) throws {
    switch family {
    case .granite: _ = try GraniteModelBundle(directory: directory)
    case .turboCTC: _ = try TurboCTCModelBundle(directory: directory)
    case .parakeet: _ = try ParakeetModelBundle(directory: directory)
    case .hybrid: _ = try ParakeetHybridModelBundle(directory: directory)
    case .hybridCoreML: _ = try CoreMLHybridModelBundle(directory: directory)
    case .cohere: _ = try CohereModelBundle(directory: directory)
    case .qwenASR: _ = try QwenASRModelBundle(directory: directory)
    case .nemotron: _ = try NemotronModelBundle(directory: directory)
    case .qwenAligner: _ = try QwenForcedAlignerBundle(directory: directory)
    case .mfa: _ = try MFAForcedAlignerBundle(directory: directory)
    case .diarizer: _ = try NemotronDiarizationModelBundle(directory: directory)
    case .silero:
      guard
        FileManager.default.fileExists(
          atPath: directory.appending(path: "silero.aimodel/main.mlirb").path)
      else {
        throw ToolError.invalid("Incomplete Silero bundle")
      }
    case .kokoro: _ = try KokoroModelBundle(directory: directory)
    case .paradee: _ = try ParadeeModelBundle(directory: directory)
    case .pocket: _ = try PocketModelBundle(directory: directory)
    case .moss:
      _ = try MOSSModelBundle(
        languageDirectory: directory.appending(path: "language"),
        codecDirectory: directory.appending(path: "codec"))
    case .mossLocal:
      _ = try MOSSLocalModelBundle(
        languageDirectory: directory.appending(path: "language"),
        codecDirectory: directory.appending(path: "codec"))
    case .mossNano: _ = try MOSSNanoModelBundle(directory: directory)
    case .mingTTS: _ = try MingTTSModelBundle(directory: directory)
    case .mingTiny: _ = try MingTinyModelBundle(directory: directory)
    }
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
  public static let models: [ToolModel] = [
    .init(
      "cohere", "Cohere Transcribe", "coder543/cohere-transcribe-glade", task: .asr, family: .cohere
    ),
    .init(
      "qwen-asr", "Qwen3-ASR 1.7B", "coder543/qwen3-asr-1.7b-glade", task: .asr, family: .qwenASR),
    .init(
      "parakeet-ultra", "Parakeet Ultra", "coder543/parakeet-ultra-glade", task: .asr,
      family: .parakeet),
    .init(
      "bark-plus", "Bark 3.0 Plus", "coder543/underdog-bark-3.0-plus-glade", task: .asr,
      family: .parakeet),
    .init(
      "bark-pro", "Bark 3.0 Pro", "coder543/underdog-bark-3.0-pro-glade", task: .asr,
      family: .parakeet),
    .init(
      "parakeet-v2-fast", "Parakeet V2 · Fast", "coder543/parakeet-v2-glade", prefix: "fast/",
      task: .asr, family: .parakeet),
    .init(
      "parakeet-v2-quality", "Parakeet V2 · Quality", "coder543/parakeet-v2-glade",
      prefix: "quality/", task: .asr, family: .parakeet),
    .init(
      "parakeet-v3-fast", "Parakeet V3 · Fast", "coder543/parakeet-v3-glade", prefix: "fast/",
      task: .asr, family: .parakeet),
    .init(
      "parakeet-v3-quality", "Parakeet V3 · Quality", "coder543/parakeet-v3-glade",
      prefix: "quality/", task: .asr, family: .parakeet),
    .init(
      "granite-5", "Granite 5.0 TurboCTC", "coder543/granite-speech-5.0-470m-turboctc-glade",
      task: .asr, family: .turboCTC),
    .init(
      "granite-4.1", "Granite 4.1 NAR", "coder543/granite-speech-4.1-2b-nar-glade", task: .asr,
      family: .granite),
    .init(
      "parakeet-110-fast", "Parakeet 110M · Fast", "coder543/parakeet-tdt-ctc-110m-glade",
      prefix: "fast/", task: .asr, family: .hybrid),
    .init(
      "parakeet-110-quality", "Parakeet 110M · Quality", "coder543/parakeet-tdt-ctc-110m-glade",
      prefix: "quality/", task: .asr, family: .hybrid),
    .init(
      "parakeet-110-coreml", "Parakeet 110M · Core ML",
      "coder543/parakeet-tdt-ctc-110m-glade", prefix: coreMLPrefix, task: .asr,
      family: .hybridCoreML),
    .init(
      "phonon-lut4", "Phonon-2 · Compact", "coder543/phonon-2-glade-experimental", prefix: "lut4/",
      task: .asr, family: .parakeet),
    .init(
      "phonon-lut6", "Phonon-2 · Fast", "coder543/phonon-2-glade-experimental", prefix: "lut6/",
      task: .asr, family: .parakeet),
    .init(
      "phonon-size", "Phonon-2 · Smallest", "coder543/phonon-2-glade-experimental", prefix: "size/",
      task: .asr, family: .parakeet),
    .init(
      "nemotron-en", "Nemotron English", "coder543/nemotron-speech-streaming-en-0.6b-glade",
      task: .liveASR, family: .nemotron),
    .init(
      "nemotron-multilingual", "Nemotron Multilingual",
      "coder543/nemotron-3.5-asr-streaming-0.6b-glade", task: .liveASR, family: .nemotron),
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
  public static func model(_ id: String) throws -> ToolModel {
    guard let model = models.first(where: { $0.id == id }) else {
      throw ToolError.invalid("Unknown model: \(id). Use 'glade models list'.")
    }
    return model
  }
}
