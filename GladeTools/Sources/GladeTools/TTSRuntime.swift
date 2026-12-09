import Foundation
import Glade
import GladeMOSS
import GladeMingTiny

public enum SynthesisMemory: String, CaseIterable, Codable, Sendable {
  case overlapped, phased
  public var execution: TTSExecutionPolicy { self == .phased ? .phased() : .overlapped }
}
public enum SynthesisDevice: String, CaseIterable, Codable, Sendable { case automatic, cpu, gpu }
public struct SynthesisOptions: Sendable {
  public var voice: String?
  public var language: String?
  public var speed: Float = 1
  public var seed: UInt64 = 42
  /// Explicit diagnostic override; normal synthesis uses the model scheduler.
  public var benchmarkBatchSize: Int?
  public var memory: SynthesisMemory = .phased
  public var maximumKVCacheBytes = 1024 * 1024 * 1024
  public var prefillChunkSize = 128
  public var referenceAudio, referenceEncoder, referenceCodes: URL?
  public var referenceTranscript: String?
  public var mingTask: MingTTSTask = .speech
  public var mingSpeaker: MingTTSSpeakerConditioning?
  public var mingTinyTask: MingTinyTask = .speech
  /// Ordered references for native multi-speaker Podcast generation.
  public var mingTinyReferences: [MingTinyVoiceReference] = []
  public var mfaDirectory: URL?
  public var phonemes = false
  public var device: SynthesisDevice = .automatic
  public init() {}

  func validateInput(for family: ModelFamily) throws {
    let hasReference = referenceAudio != nil || referenceCodes != nil || referenceEncoder != nil
    guard family.acceptsReferenceAudio || !hasReference else {
      throw GladeCatalogError.invalid("This bundle does not expose reference voice conditioning")
    }
    guard !phonemes || [.kokoro, .paradee].contains(family) else {
      throw GladeCatalogError.invalid("This model accepts ordinary text, not phonemes")
    }
    guard speed == 1 || [.kokoro, .paradee].contains(family) else {
      throw GladeCatalogError.invalid("This model does not expose speed control")
    }
    guard voice == nil || referenceAudio == nil else {
      throw GladeCatalogError.invalid("Choose a named voice or reference audio, not both")
    }
    guard referenceAudio != nil || (referenceCodes == nil && referenceEncoder == nil) else {
      throw GladeCatalogError.invalid("Voice conditioning needs its reference audio")
    }
    guard referenceCodes == nil || referenceEncoder == nil else {
      throw GladeCatalogError.invalid("Choose cached voice conditioning or a voice encoder")
    }
    guard
      family == .mingTTS
        || (mingTask == .speech && mingSpeaker == nil
          && (referenceTranscript == nil || family == .mingTiny))
    else {
      throw GladeCatalogError.invalid("Reference transcripts and Ming task controls require a Ming bundle")
    }
    guard family == .mingTiny || (mingTinyTask == .speech && mingTinyReferences.isEmpty) else {
      throw GladeCatalogError.invalid("Ming Tiny task controls require a Ming Tiny bundle")
    }
    if family == .mingTiny, !mingTinyReferences.isEmpty,
      voice != nil || referenceAudio != nil || referenceTranscript != nil
    {
      throw GladeCatalogError.invalid("Choose ordered Ming Tiny references or a single selected voice")
    }
    if family == .mingTTS, mingTask != .speech, let voice,
      !ExampleVoices.forModel(.mingTTS).contains(where: { $0.id == voice })
    {
      throw GladeCatalogError.invalid("Choose a Ming control task or a built-in voice")
    }
    if family == .mingTTS, mingSpeaker == .zero,
      referenceAudio != nil
        || ExampleVoices.forModel(.mingTTS).contains(where: { $0.id == voice })
    {
      throw GladeCatalogError.invalid("Ming zero-speaker conditioning cannot use an acoustic reference")
    }
    if case .instruction(let text) = mingTask,
      text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    {
      throw GladeCatalogError.invalid("Supply a Ming speaking instruction")
    }
    if case .voiceDesign(let text) = mingTask,
      text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    {
      throw GladeCatalogError.invalid("Describe the Ming voice to generate")
    }
    guard referenceTranscript == nil || referenceAudio != nil else {
      throw GladeCatalogError.invalid("Supply reference audio together with its transcript")
    }
    if family == .mingTTS, referenceAudio != nil,
      referenceTranscript?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ?? true
    {
      throw GladeCatalogError.invalid("Ming reference audio requires its transcript")
    }
    if [.pocket, .mingTTS, .mingTiny].contains(family),
      referenceCodes != nil || referenceEncoder != nil
    {
      throw GladeCatalogError.invalid(
        "This bundle includes its native voice encoder; supply reference audio directly")
    }
  }
}
public enum TTSRuntime {
  public static func family(at directory: URL) throws -> ModelFamily {
    let metadataURL = directory.appending(path: "metadata.json")
    let raw: [String: Any]?
    if FileManager.default.fileExists(atPath: metadataURL.path) {
      raw = try JSONSerialization.jsonObject(with: Data(contentsOf: metadataURL)) as? [String: Any]
      if raw?["model_family"] as? String == ModelFamily.mingTiny.rawValue { return .mingTiny }
    } else {
      raw = nil
    }
    if FileManager.default.fileExists(atPath: directory.appending(path: "language").path) {
      let config =
        try JSONSerialization.jsonObject(
          with: Data(contentsOf: directory.appending(path: "language/config.json")))
        as? [String: Any]
      return config?["model_type"] as? String == "moss_tts_local" ? .mossLocal : .moss
    }
    guard let value = raw?["model_family"] as? String, let family = ModelFamily(rawValue: value),
      [.kokoro, .paradee, .pocket, .mossNano, .mingTTS].contains(family)
    else {
      throw GladeCatalogError.invalid("Unknown synthesis bundle")
    }
    return family
  }
  public static func voices(at directory: URL) throws -> [String] {
    let family = try family(at: directory)
    return switch family {
    case .kokoro: try KokoroModelBundle(directory: directory).voices
    case .paradee: ["af_heart"]
    case .pocket: try PocketModelBundle(directory: directory).availableVoices
    case .mingTTS:
      try MingTTSModelBundle(directory: directory).voices.map(\.id)
        + ExampleVoices.forModel(.mingTTS).map(\.id)
    case .mingTiny:
      try MingTinyModelBundle(directory: directory).voices.map(\.id)
        + ExampleVoices.forModel(.mingTiny).map(\.id)
    case .moss, .mossLocal, .mossNano: ExampleVoices.forModel(family).map(\.id)
    default: []
    }
  }
  public struct Language: Sendable, Identifiable {
    public let id, name: String
    public let voices: [String]
    public init(id: String, name: String, voices: [String]) {
      self.id = id
      self.name = name
      self.voices = voices
    }
  }
  public static func languages(at directory: URL) throws -> [Language] {
    switch try family(at: directory) {
    case .kokoro:
      let bundle = try KokoroModelBundle(directory: directory)
      return bundle.languages.map { language in
        Language(
          id: language.rawValue, name: language.name,
          voices: bundle.voices.filter { bundle.voiceLanguages[$0] == language })
      }
    case .pocket:
      let names = [
        "en": "English", "fr": "French", "de": "German", "pt": "Portuguese",
        "it": "Italian", "es": "Spanish", "nl": "Dutch",
      ]
      return try PocketModelBundle(directory: directory).languages.map {
        Language(
          id: $0.id, name: $0.name == $0.id ? names[$0.id] ?? $0.name : $0.name,
          voices: $0.voices)
      }
    case .mingTTS:
      let bundle = try MingTTSModelBundle(directory: directory)
      let names = [
        "zh": "Chinese", "en": "English", "de": "German", "es": "Spanish",
        "fr": "French", "ko": "Korean", "ja": "Japanese",
      ]
      return bundle.languages.map { language in
        Language(
          id: language, name: names[language] ?? language,
          voices: bundle.voices.filter { $0.language == language }.map(\.id)
            + ExampleVoices.forModel(.mingTTS).map(\.id))
      }
    case .mingTiny:
      let names = [
        "zh": "Chinese", "en": "English", "de": "German", "es": "Spanish",
        "fr": "French", "ko": "Korean", "ja": "Japanese",
      ]
      let bundle = try MingTinyModelBundle(directory: directory)
      return bundle.languages.map { language in
        Language(
          id: language, name: names[language] ?? language,
          voices: bundle.voices.filter { $0.language == language }.map(\.id)
            + ExampleVoices.forModel(.mingTiny).map(\.id))
      }
    default: return []
    }
  }
  public static func makeSynthesizer(directory: URL, options: SynthesisOptions = .init())
    async throws -> any TTSSynthesizing
  {
    if let size = options.benchmarkBatchSize, !(1...64).contains(size) {
      throw GladeCatalogError.invalid("Choose a batch size between 1 and 64")
    }
    let family = try family(at: directory)
    try options.validateInput(for: family)
    let reference = try referenceInput(for: family, options: options)
    let mingReference = family == .mingTTS ? try mingReferenceInput(options: options) : nil
    #if canImport(CoreAI)
      let device = KokoroSynthesizer.ComputePolicy(rawValue: options.device.rawValue)!
      switch family {
      case .kokoro:
        let bundle = try KokoroModelBundle(directory: directory)
        let language: MisakiLanguage
        if let identifier = options.language {
          language = try MisakiLanguage(identifier: identifier)
        } else {
          guard let value = bundle.voiceLanguages[options.voice ?? bundle.defaultVoice] else {
            throw GladeCatalogError.invalid("Unknown Kokoro voice")
          }
          language = value
        }
        return try KokoroSynthesizer(
          bundle: bundle, computePolicy: device, frontendLanguage: language,
          maximumBatchSize: options.benchmarkBatchSize)
      case .paradee:
        guard options.benchmarkBatchSize == nil || options.benchmarkBatchSize == 1 else {
          throw GladeCatalogError.invalid("Paradee has one synthesis lane")
        }
        let bundle = try ParadeeModelBundle(directory: directory)
        return try ParadeeSynthesizer(bundle: bundle, computePolicy: device)
      case .pocket:
        guard options.benchmarkBatchSize == nil || options.benchmarkBatchSize == 1 else {
          throw GladeCatalogError.invalid("Pocket has one synthesis lane")
        }
        return try PocketSynthesizer(
          bundle: PocketModelBundle(directory: directory), computePolicy: device,
          language: options.language, voice: options.voice,
          referenceVoice: try options.referenceAudio.map(TTSVoiceReference.init(audioURL:)))
      case .mingTTS:
        let runtime = try MingTTSSynthesizer(
          bundle: MingTTSModelBundle(directory: directory), task: options.mingTask,
          speaker: options.mingSpeaker,
          computePolicy: options.device == .cpu ? .cpu : options.device == .gpu ? .gpu : nil,
          maximumBatchSize: options.benchmarkBatchSize)
        if let reference = mingReference {
          let voice = try await runtime.encodeVoice(
            TTSVoiceReference(audioURL: reference.audio), transcript: reference.transcript,
            seed: options.seed)
          try await runtime.setVoiceConditioning(voice)
        }
        return runtime
      case .mingTiny:
        guard options.benchmarkBatchSize == nil || options.benchmarkBatchSize == 1,
          options.device != .cpu
        else {
          throw GladeCatalogError.invalid(
            "Ming Tiny has one GPU synthesis lane; its audio networks can use ANE or GPU")
        }
        let bundle = try MingTinyModelBundle(directory: directory)
        let resolved = try tinyOptions(
          options,
          builtinVoices: Dictionary(
            uniqueKeysWithValues: bundle.voices.map {
              ($0.id, $0.language)
            }))
        return try MingTinySynthesizer(
          bundle: bundle, task: resolved.mingTinyTask,
          references: tinyReferences(resolved),
          audioComputePolicy: options.device == .gpu ? .gpu : nil,
          executionPolicy: options.memory.execution)
      case .moss:
        guard options.device == .automatic else {
          throw GladeCatalogError.invalid("MOSS uses its GPU language backend and ANE codec scheduling")
        }
        let codec = directory.appending(path: "codec")
        var voice: MOSSVoiceConditioning?
        if let reference {
          if let codes = reference.codes {
            voice = try loadVoice(audio: reference.audio, codes: codes, codec: codec)
          } else if let encoder = reference.encoder {
            voice = try await MOSSVoiceEncoder(encoderDirectory: encoder, codecDirectory: codec)
              .encodeVoice(
                TTSVoiceReference(audioURL: reference.audio),
                cacheDirectory: directory.appending(path: ".voice-cache"))
          } else {
            throw GladeCatalogError.invalid(
              "Reference audio requires encoded voice data or a voice encoder")
          }
        }
        let recovery = try options.mfaDirectory.map {
          try MFATTSPrefixRecovery(bundle: MFAForcedAlignerBundle(directory: $0))
        }
        return try MOSSSynthesizer(
          bundle: MOSSModelBundle(
            languageDirectory: directory.appending(path: "language"), codecDirectory: codec),
          maximumBatchSize: options.benchmarkBatchSize,
          maximumKVCacheBytes: options.maximumKVCacheBytes,
          voice: voice, recovery: recovery,
          weightResidency: options.memory == .phased ? .releaseForCodec : .resident,
          renderingPolicy: options.memory == .phased ? .serial : .overlap,
          prefillChunkSize: options.prefillChunkSize)
      case .mossNano:
        guard options.benchmarkBatchSize == nil || options.benchmarkBatchSize == 1 else {
          throw GladeCatalogError.invalid("Nano has one synthesis lane")
        }
        let codec = directory.appending(path: "codec")
        let codes = try await frameCodes(reference, codec: codec, family: family)
        return try MOSSNanoSynthesizer(
          bundle: MOSSNanoModelBundle(directory: directory),
          voiceConditioning: try MOSSNanoVoiceConditioning(codes: codes),
          computePolicy: options.device == .gpu ? .gpu : options.device == .cpu ? .cpu : nil)
      case .mossLocal:
        guard options.device != .cpu else {
          throw GladeCatalogError.invalid("Local Transformer requires GPU generation")
        }
        let codec = directory.appending(path: "codec")
        let codes = try await frameCodes(reference, codec: codec, family: family)
        return try MOSSLocalSynthesizer(
          bundle: MOSSLocalModelBundle(
            languageDirectory: directory.appending(path: "language"), codecDirectory: codec),
          maximumBatchSize: options.benchmarkBatchSize,
          maximumKVCacheBytes: options.maximumKVCacheBytes,
          voiceConditioning: try MOSSLocalVoiceConditioning(codes: codes),
          weightResidency: options.memory == .phased ? .releaseForCodec : .resident,
          codecComputePolicy: options.device == .gpu ? .gpu : nil)
      default: throw GladeCatalogError.invalid("This model does not synthesize speech")
      }
    #else
      throw STTError.unsupportedPlatform
    #endif
  }
  private struct EncodedVoice: Decodable {
    let schemaVersion: Int
    let audioFingerprint, codecRevision: String
    let audioSeconds: Double
    let codes: [Int32]
  }
  private struct ReferenceInput {
    let audio: URL
    let codes, encoder: URL?
  }
  struct MingReferenceInput {
    let audio: URL
    let transcript: String
  }
  /// A normal voice selection can name either reference audio or a native IP
  /// voice. Resolve that distinction before preparing either conditioning path.
  static func tinyOptions(_ options: SynthesisOptions, builtinVoices: [String: String]) throws
    -> SynthesisOptions
  {
    var result = options
    if let voice = options.voice,
      !ExampleVoices.forModel(.mingTiny).contains(where: { $0.id == voice })
    {
      guard options.mingTinyTask == .speech, let language = builtinVoices[voice],
        options.referenceAudio == nil, options.mingTinyReferences.isEmpty
      else {
        throw GladeCatalogError.invalid("Choose a known native voice or a reference-conditioned Tiny task")
      }
      if let selected = options.language {
        let normalized = selected.lowercased().replacingOccurrences(of: "_", with: "-")
        let expectedName = language == "en" ? "english" : "chinese"
        guard
          normalized == language || normalized.hasPrefix(language + "-")
            || normalized == expectedName
        else {
          throw GladeCatalogError.invalid("The selected native voice belongs to a different language")
        }
      }
      result.mingTinyTask = .voice(voice)
      result.voice = nil
      result.language = nil
    }
    if case .voice(let id) = result.mingTinyTask {
      guard builtinVoices[id] != nil, result.language == nil else {
        throw GladeCatalogError.invalid(
          "Choose a known Tiny built-in voice without a target-language prompt")
      }
    }
    return result
  }

  private static func tinySelectsNativeVoice(_ options: SynthesisOptions) -> Bool {
    guard options.mingTinyTask == .speech, let voice = options.voice else { return false }
    return !ExampleVoices.forModel(.mingTiny).contains(where: { $0.id == voice })
  }

  static func tinyReferences(_ options: SynthesisOptions) throws -> [MingTinyVoiceReference] {
    if !options.mingTinyReferences.isEmpty { return options.mingTinyReferences }
    let requiresReference: Bool
    switch options.mingTinyTask {
    case .voice, .voiceDesign: requiresReference = false
    case .instruction: requiresReference = options.voice != nil || options.referenceAudio != nil
    case .podcast:
      throw GladeCatalogError.invalid("Podcast requires ordered reference recordings and transcripts")
    default: requiresReference = true
    }
    guard requiresReference else {
      guard options.voice == nil, options.referenceAudio == nil else {
        throw GladeCatalogError.invalid("This Ming Tiny task does not accept a reference voice")
      }
      return []
    }
    if let audio = options.referenceAudio {
      return [
        MingTinyVoiceReference(
          audio: try TTSVoiceReference(audioURL: audio),
          transcript: options.referenceTranscript)
      ]
    }
    let id = options.voice ?? "example-reader-b"
    guard let sample = ExampleVoices.forModel(.mingTiny).first(where: { $0.id == id }),
      let audio = sample.audioURL
    else { throw GladeCatalogError.invalid("Unknown or missing Ming Tiny example voice") }
    return [
      MingTinyVoiceReference(
        audio: try TTSVoiceReference(audioURL: audio), transcript: sample.transcript)
    ]
  }
  static func mingReferenceInput(options: SynthesisOptions) throws -> MingReferenceInput? {
    if let id = options.voice,
      let voice = ExampleVoices.forModel(.mingTTS).first(where: { $0.id == id })
    {
      guard let audio = voice.audioURL, let transcript = voice.transcript,
        !transcript.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
      else { throw GladeCatalogError.invalid("The example voice audio or transcript is unavailable") }
      return MingReferenceInput(audio: audio, transcript: transcript)
    }
    guard let audio = options.referenceAudio else { return nil }
    guard let transcript = options.referenceTranscript,
      !transcript.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    else { throw GladeCatalogError.invalid("Ming reference audio requires its transcript") }
    return MingReferenceInput(audio: audio, transcript: transcript)
  }
  private static func referenceInput(for family: ModelFamily, options: SynthesisOptions) throws
    -> ReferenceInput?
  {
    guard [.moss, .mossLocal, .mossNano].contains(family) else { return nil }
    if let id = options.voice {
      guard let example = ExampleVoices.forModel(family).first(where: { $0.id == id }) else {
        throw GladeCatalogError.invalid("Unknown example voice for this model")
      }
      guard let audio = example.audioURL, let codes = example.codesURL(for: family) else {
        throw GladeCatalogError.invalid("The example voice resources are unavailable")
      }
      return ReferenceInput(audio: audio, codes: codes, encoder: nil)
    }
    return options.referenceAudio.map {
      ReferenceInput(audio: $0, codes: options.referenceCodes, encoder: options.referenceEncoder)
    }
  }
  private static func frameCodes(_ input: ReferenceInput?, codec: URL, family: ModelFamily)
    async throws -> [Int32]
  {
    guard let input else { return [] }
    let reference = try TTSVoiceReference(audioURL: input.audio)
    if let codes = input.codes {
      return try loadFrameCodes(audio: input.audio, codes: codes, codec: codec, family: family)
    }
    guard let encoder = input.encoder else {
      throw GladeCatalogError.invalid("Reference audio requires its voice encoder or encoded reference")
    }
    switch family {
    case .mossNano:
      return try await MOSSNanoVoiceEncoder(encoderDirectory: encoder, codecDirectory: codec)
        .encode(reference)
    case .mossLocal:
      return try await MOSSLocalVoiceEncoder(encoderDirectory: encoder, codecDirectory: codec)
        .encode(reference)
    default: throw GladeCatalogError.invalid("Unsupported reference codec")
    }
  }
  static func loadFrameCodes(audio: URL, codes: URL, codec: URL, family: ModelFamily) throws
    -> [Int32]
  {
    let schema: Int
    let books: Int
    let maximumFrames: Int
    let maximumSeconds: Double
    switch family {
    case .mossNano: (schema, books, maximumFrames, maximumSeconds) = (3, 16, 250, 20)
    case .mossLocal: (schema, books, maximumFrames, maximumSeconds) = (2, 12, 7500, 600)
    default: throw GladeCatalogError.invalid("Unsupported reference codec")
    }
    let stored = try JSONDecoder().decode(EncodedVoice.self, from: Data(contentsOf: codes))
    let reference = try TTSVoiceReference(audioURL: audio)
    let metadata =
      try JSONSerialization.jsonObject(
        with: Data(contentsOf: codec.appending(path: "metadata.json"))) as? [String: Any]
    guard stored.schemaVersion == schema, metadata?["schema_version"] as? Int == schema,
      stored.codecRevision == metadata?["revision"] as? String,
      !stored.codes.isEmpty, stored.codes.count.isMultiple(of: books),
      stored.codes.count <= books * maximumFrames,
      stored.codes.allSatisfy({ (0..<1024).contains($0) }), stored.audioSeconds.isFinite,
      (0.08...maximumSeconds).contains(stored.audioSeconds),
      stored.audioFingerprint == (try reference.audioFingerprint())
    else { throw GladeCatalogError.invalid("Encoded reference does not match its audio or codec") }
    return stored.codes
  }
  private static func loadVoice(audio: URL, codes: URL, codec: URL) throws -> MOSSVoiceConditioning
  {
    let cached = try JSONDecoder().decode(EncodedVoice.self, from: Data(contentsOf: codes))
    let reference = try TTSVoiceReference(audioURL: audio)
    let metadata =
      try JSONSerialization.jsonObject(
        with: Data(contentsOf: codec.appending(path: "metadata.json"))) as? [String: Any]
    guard cached.schemaVersion == 1, cached.audioFingerprint == (try reference.audioFingerprint()),
      cached.codecRevision == metadata?["revision"] as? String
    else { throw GladeCatalogError.invalid("The encoded example voice does not match this codec or audio") }
    return try MOSSVoiceConditioning(
      voice: reference, audioCodes: cached.codes, codecRevision: cached.codecRevision,
      audioSeconds: cached.audioSeconds)
  }
  public static func requests(_ texts: [String], options: SynthesisOptions, family: ModelFamily)
    -> [TTSRequest]
  {
    texts.map {
      TTSRequest(
        options.phonemes ? .phonemes($0) : .text($0),
        voice: [.moss, .mossLocal, .mossNano, .mingTiny].contains(family)
          || (family == .mingTTS
            && ExampleVoices.forModel(.mingTTS).contains(where: { $0.id == options.voice }))
          ? nil : options.voice,
        language: family == .mingTiny && tinySelectsNativeVoice(options) ? nil : options.language,
        speed: options.speed, seed: options.seed)
    }
  }
  public static func synthesize(
    directory: URL, texts: [String], options: SynthesisOptions = .init(),
    streaming: Bool = false, buffer: TTSPlaybackBuffer? = nil,
    progress: @escaping @Sendable (String) async -> Void = { _ in },
    wordTimings: @escaping @Sendable (TTSWordTimingUpdate) async throws -> Void = { _ in },
    receive: @escaping @Sendable (TTSAudio) async throws -> Void
  ) async throws -> TTSRunMetrics {
    guard !texts.isEmpty,
      texts.allSatisfy({ !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty })
    else { throw GladeCatalogError.invalid("Supply nonempty synthesis text") }
    await progress("Loading synthesis model")
    let preparationStart = ProcessInfo.processInfo.systemUptime
    let family = try family(at: directory)
    let backend = try await makeSynthesizer(directory: directory, options: options)
    let session = TTSSynthesisSession(backend)
    let alignment = try options.mfaDirectory.map {
      try TTSWordAlignment(mfa: MFAForcedAlignerBundle(directory: $0), receive: wordTimings)
    }
    do {
      try await backend.prepare()
      let preparationSeconds = ProcessInfo.processInfo.systemUptime - preparationStart
      await progress("Generating speech")
      let metrics: TTSRunMetrics
      if streaming {
        guard let buffer else {
          throw GladeCatalogError.invalid("Streaming synthesis needs a playback buffer")
        }
        metrics = try await session.online(
          requests(texts, options: options, family: family), buffer: buffer,
          execution: options.memory.execution, wordAlignment: alignment, receive: receive)
      } else {
        metrics = try await session.offline(
          requests(texts, options: options, family: family), execution: options.memory.execution,
          wordAlignment: alignment
        ) { try await receive($0.audio) }
      }
      try await backend.unload()
      return TTSRunMetrics(
        audioSeconds: metrics.audioSeconds, wallSeconds: metrics.wallSeconds,
        firstAudioSeconds: metrics.firstAudioSeconds,
        wordAlignmentSeconds: metrics.wordAlignmentSeconds,
        generationSeconds: metrics.generationSeconds, preparationSeconds: preparationSeconds,
        generationStatistics: metrics.generationStatistics)
    } catch {
      try? await backend.unload()
      throw error
    }
  }
}
