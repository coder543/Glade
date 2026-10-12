import Foundation
import Glade
import GladeMOSS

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
  public var batchSize = 1
  public var memory: SynthesisMemory = .phased
  public var maximumKVCacheBytes = 1024 * 1024 * 1024
  public var prefillChunkSize = 128
  public var referenceAudio, referenceEncoder, referenceCodes: URL?
  public var mfaDirectory: URL?
  public var phonemes = false
  public var device: SynthesisDevice = .automatic
  public init() {}

  func validateInput(for family: ModelFamily) throws {
    let hasReference = referenceAudio != nil || referenceCodes != nil || referenceEncoder != nil
    guard [.moss, .mossLocal, .mossNano].contains(family) || !hasReference else {
      throw ToolError.invalid("This bundle does not expose reference voice conditioning")
    }
    guard !phonemes || [.kokoro, .paradee].contains(family) else {
      throw ToolError.invalid("This model accepts ordinary text, not phonemes")
    }
    guard speed == 1 || [.kokoro, .paradee].contains(family) else {
      throw ToolError.invalid("This model does not expose speed control")
    }
    guard voice == nil || referenceAudio == nil else {
      throw ToolError.invalid("Choose a named voice or reference audio, not both")
    }
    guard referenceAudio != nil || (referenceCodes == nil && referenceEncoder == nil) else {
      throw ToolError.invalid("Voice conditioning needs its reference audio")
    }
    guard referenceCodes == nil || referenceEncoder == nil else {
      throw ToolError.invalid("Choose cached voice conditioning or a voice encoder")
    }
  }
}
public enum TTSRuntime {
  public static func family(at directory: URL) throws -> ModelFamily {
    if FileManager.default.fileExists(atPath: directory.appending(path: "language").path) {
      let config =
        try JSONSerialization.jsonObject(
          with: Data(contentsOf: directory.appending(path: "language/config.json")))
        as? [String: Any]
      return config?["model_type"] as? String == "moss_tts_local" ? .mossLocal : .moss
    }
    let raw =
      try JSONSerialization.jsonObject(
        with: Data(contentsOf: directory.appending(path: "metadata.json"))) as? [String: Any]
    guard let value = raw?["model_family"] as? String, let family = ModelFamily(rawValue: value),
      [.kokoro, .paradee, .pocket, .mossNano].contains(family)
    else {
      throw ToolError.invalid("Unknown synthesis bundle")
    }
    return family
  }
  public static func voices(at directory: URL) throws -> [String] {
    let family = try family(at: directory)
    return switch family {
    case .kokoro: try KokoroModelBundle(directory: directory).voices
    case .paradee: ["af_heart"]
    case .pocket: try PocketModelBundle(directory: directory).availableVoices
    case .moss, .mossLocal, .mossNano: ExampleVoices.forModel(family).map(\.id)
    default: []
    }
  }
  public struct Language: Sendable, Identifiable {
    public let id, name: String
    public let voices: [String]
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
      return try PocketModelBundle(directory: directory).languages.map {
        Language(id: $0.id, name: $0.name, voices: $0.voices)
      }
    default: return []
    }
  }
  public static func makeSynthesizer(directory: URL, options: SynthesisOptions = .init())
    async throws -> any TTSSynthesizing
  {
    guard (1...64).contains(options.batchSize) else {
      throw ToolError.invalid("Choose a batch size between 1 and 64")
    }
    let family = try family(at: directory)
    try options.validateInput(for: family)
    let reference = try referenceInput(for: family, options: options)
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
            throw ToolError.invalid("Unknown Kokoro voice")
          }
          language = value
        }
        return try KokoroSynthesizer(
          bundle: bundle, computePolicy: device, frontendLanguage: language,
          maximumBatchSize: options.batchSize)
      case .paradee:
        guard options.batchSize == 1 else {
          throw ToolError.invalid("Paradee has one synthesis lane")
        }
        let bundle = try ParadeeModelBundle(directory: directory)
        return try ParadeeSynthesizer(bundle: bundle, computePolicy: device)
      case .pocket:
        guard options.batchSize == 1 else {
          throw ToolError.invalid("Pocket has one synthesis lane")
        }
        return try PocketSynthesizer(
          bundle: PocketModelBundle(directory: directory), computePolicy: device,
          language: options.language, voice: options.voice)
      case .moss:
        guard options.device == .automatic else {
          throw ToolError.invalid("MOSS uses its GPU language backend and ANE codec scheduling")
        }
        let codec = directory.appending(path: "codec")
        var voice: MOSSVoiceConditioning?
        if let reference {
          if let codes = reference.codes {
            voice = try loadVoice(audio: reference.audio, codes: codes, codec: codec)
          } else if let encoder = reference.encoder {
            voice = try await MOSSVoiceEncoder(encoderDirectory: encoder, codecDirectory: codec)
              .prepare(
                TTSVoiceReference(audioURL: reference.audio),
                cacheDirectory: directory.appending(path: ".voice-cache"))
          } else {
            throw ToolError.invalid(
              "Reference audio requires encoded voice data or a voice encoder")
          }
        }
        let recovery = try options.mfaDirectory.map {
          try MFATTSPrefixRecovery(bundle: MFAForcedAlignerBundle(directory: $0))
        }
        return try MOSSSynthesizer(
          bundle: MOSSModelBundle(
            languageDirectory: directory.appending(path: "language"), codecDirectory: codec),
          maximumBatchSize: options.batchSize, maximumKVCacheBytes: options.maximumKVCacheBytes,
          voice: voice, recovery: recovery,
          weightResidency: options.memory == .phased ? .releaseForCodec : .resident,
          renderingPolicy: options.memory == .phased ? .serial : .overlap,
          prefillChunkSize: options.prefillChunkSize)
      case .mossNano:
        guard options.batchSize == 1 else {
          throw ToolError.invalid("Nano has one synthesis lane")
        }
        let codec = directory.appending(path: "codec")
        let codes = try await frameCodes(reference, codec: codec, family: family)
        return try MOSSNanoSynthesizer(
          bundle: MOSSNanoModelBundle(directory: directory), referenceCodes: codes,
          computePolicy: options.device == .gpu ? .gpu : options.device == .cpu ? .cpu : nil)
      case .mossLocal:
        guard options.device != .cpu else {
          throw ToolError.invalid("Local Transformer requires GPU generation")
        }
        let codec = directory.appending(path: "codec")
        let codes = try await frameCodes(reference, codec: codec, family: family)
        return try MOSSLocalSynthesizer(
          bundle: MOSSLocalModelBundle(
            languageDirectory: directory.appending(path: "language"), codecDirectory: codec),
          maximumBatchSize: options.batchSize, maximumKVCacheBytes: options.maximumKVCacheBytes,
          referenceCodes: codes,
          weightResidency: options.memory == .phased ? .releaseForCodec : .resident,
          codecComputePolicy: options.device == .gpu ? .gpu : nil)
      default: throw ToolError.invalid("This model does not synthesize speech")
      }
    #else
      throw GraniteError.unsupportedPlatform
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
  private static func referenceInput(for family: ModelFamily, options: SynthesisOptions) throws
    -> ReferenceInput?
  {
    guard family.acceptsReferenceAudio else { return nil }
    if let id = options.voice {
      guard let example = ExampleVoices.forModel(family).first(where: { $0.id == id }) else {
        throw ToolError.invalid("Unknown example voice for this model")
      }
      guard let audio = example.audioURL, let codes = example.codesURL(for: family) else {
        throw ToolError.invalid("The example voice resources are unavailable")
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
      throw ToolError.invalid("Reference audio requires its voice encoder or encoded reference")
    }
    switch family {
    case .mossNano:
      return try await MOSSNanoVoiceEncoder(encoderDirectory: encoder, codecDirectory: codec)
        .encode(reference)
    case .mossLocal:
      return try await MOSSLocalVoiceEncoder(encoderDirectory: encoder, codecDirectory: codec)
        .encode(reference)
    default: throw ToolError.invalid("Unsupported reference codec")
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
    default: throw ToolError.invalid("Unsupported reference codec")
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
    else { throw ToolError.invalid("Encoded reference does not match its audio or codec") }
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
    else { throw ToolError.invalid("The encoded example voice does not match this codec or audio") }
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
        voice: family.acceptsReferenceAudio ? nil : options.voice,
        language: options.language, speed: options.speed, seed: options.seed)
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
    else { throw ToolError.invalid("Supply nonempty synthesis text") }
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
          throw ToolError.invalid("Streaming synthesis needs a playback buffer")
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
        generationSeconds: metrics.generationSeconds, preparationSeconds: preparationSeconds)
    } catch {
      try? await backend.unload()
      throw error
    }
  }
}
