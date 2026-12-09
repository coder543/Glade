import Foundation

public enum NemotronStreamingMode: Sendable {
  case quality
  case lowLatency
}

struct NemotronStreamingGeometry: Decodable, Sendable {
  let query_positions: Int
  let chunk_milliseconds: Int
  let first_mel_frames: Int
  let subsequent_mel_frames: Int
  let encoder_function: String
  let first_function: String
  let subsequent_function: String
  let decoder_step_function: String
  let decoder_joint_function: String

  static let quality = Self(
    query_positions: 14, chunk_milliseconds: 1120,
    first_mel_frames: 105, subsequent_mel_frames: 112, encoder_function: "main",
    first_function: "first", subsequent_function: "subsequent",
    decoder_step_function: "step", decoder_joint_function: "joint")
}

/// Experimental streaming bundle. Family names are shared; checkpoint identity
/// and its separately qualified configuration live in the bundle metadata.
public struct NemotronModelBundle: Sendable {
  public let directory: URL
  public let repository: String
  public let revision: String
  public let chunkMilliseconds: Int
  public let promptDictionary: [String: Int]
  public let supportedLocales: [String]
  public let usesANEDecoder: Bool
  let historyPositions: Int
  let cacheHistoryPositions: Int
  let numberOfPrompts: Int
  let decoderJointBatchSize: Int
  let blankID: Int
  let vocabularySize: Int
  let maximumSymbols: Int
  let fusedSubsampling: Bool
  let preview: NemotronStreamingGeometry?
  public var supportsLowLatencyPreview: Bool { preview != nil }
  public var lowLatencyChunkMilliseconds: Int? { preview?.chunk_milliseconds }

  func geometry(for mode: NemotronStreamingMode) throws -> NemotronStreamingGeometry {
    switch mode {
    case .quality: return .quality
    case .lowLatency:
      guard let preview else {
        throw STTError.unsupportedConfiguration("Nemotron bundle has no low-latency entrypoints")
      }
      return preview
    }
  }

  public init(directory: URL) throws {
    struct Metadata: Decodable {
      let format: String
      let repository: String
      let revision: String
      let chunk_milliseconds: Int
      let query_positions: Int
      let history_positions: Int
      let first_mel_frames: Int
      let subsequent_mel_frames: Int
      let blank_id: Int
      let vocabulary_size: Int
      let decoder_hidden_size: Int
      let maximum_symbols_per_frame: Int
      let fused_subsampling: Bool?
      let prompt_dictionary: [String: Int]?
      let num_prompts: Int?
      let cache_history_positions: Int?
      let decoder_joint_batch_size: Int?
      let supported_locales: [String]?
      let decoder_backend: String?
      let preview: NemotronStreamingGeometry?
    }
    let metadata = try BundleJSON.decode(Metadata.self, directory: directory, file: "metadata.json")
    let multilingual = metadata.repository == "nvidia/nemotron-3.5-asr-streaming-0.6b"
    guard metadata.format == "nemotron-rnnt-streaming-coreai-v1",
      multilingual || metadata.repository == "nvidia/nemotron-speech-streaming-en-0.6b",
      metadata.chunk_milliseconds == 1120, metadata.query_positions == 14,
      metadata.history_positions == (multilingual ? 56 : 70), metadata.first_mel_frames == 105,
      metadata.subsequent_mel_frames == 112, metadata.decoder_hidden_size == 640,
      metadata.blank_id == (multilingual ? 13087 : 1024),
      metadata.vocabulary_size == (multilingual ? 13088 : 1025),
      metadata.maximum_symbols_per_frame == 10
    else {
      throw STTError.unsupportedConfiguration("unqualified Nemotron streaming configuration")
    }
    self.directory = directory
    repository = metadata.repository
    revision = metadata.revision
    chunkMilliseconds = metadata.chunk_milliseconds
    blankID = metadata.blank_id
    vocabularySize = metadata.vocabulary_size
    maximumSymbols = metadata.maximum_symbols_per_frame
    fusedSubsampling = metadata.fused_subsampling ?? false
    historyPositions = metadata.history_positions
    cacheHistoryPositions = metadata.cache_history_positions ?? historyPositions
    guard cacheHistoryPositions >= historyPositions, cacheHistoryPositions <= 70 else {
      throw STTError.unsupportedConfiguration("unsupported Nemotron cache storage shape")
    }
    numberOfPrompts = metadata.num_prompts ?? 0
    promptDictionary = metadata.prompt_dictionary ?? [:]
    supportedLocales = metadata.supported_locales ?? (multilingual ? [] : ["en"])
    guard ["cpu", "ane"].contains(metadata.decoder_backend ?? "cpu") else {
      throw STTError.unsupportedConfiguration("unsupported Nemotron decoder backend")
    }
    usesANEDecoder = metadata.decoder_backend == "ane"
    preview = metadata.preview
    if let preview {
      let names = [
        preview.encoder_function, preview.first_function, preview.subsequent_function,
        preview.decoder_step_function, preview.decoder_joint_function,
      ]
      guard !multilingual, !fusedSubsampling, usesANEDecoder,
        preview.query_positions == 2, preview.chunk_milliseconds == 160,
        preview.first_mel_frames == 9, preview.subsequent_mel_frames == 16,
        names.allSatisfy({
          !$0.isEmpty && $0.allSatisfy({ $0.isASCII && ($0.isLetter || $0.isNumber || $0 == "_") })
        }),
        Set(names).count == names.count,
        Set(names).isDisjoint(with: ["main", "first", "subsequent", "step", "joint"])
      else {
        throw STTError.unsupportedConfiguration("unqualified Nemotron preview configuration")
      }
    }
    decoderJointBatchSize = metadata.decoder_joint_batch_size ?? 1
    guard (1...14).contains(decoderJointBatchSize) else {
      throw STTError.unsupportedConfiguration("invalid Nemotron decoder scheduling")
    }
    guard
      multilingual
        ? (numberOfPrompts == 128 && promptDictionary["auto"] == 101
          && promptDictionary.values.allSatisfy({ (0..<128).contains($0) }))
        : (numberOfPrompts == 0 && promptDictionary.isEmpty)
    else {
      throw STTError.unsupportedConfiguration("invalid Nemotron language prompts")
    }
  }

  public var modelNames: [String] {
    (fusedSubsampling ? ["encoder"] : ["subsampling", "encoder"])
      + (usesANEDecoder ? ["decoder"] : [])
  }

  public var modelFiles: [String] {
    ["metadata.json", "vocabulary.json", "mel-filter.f32", "window.f32"]
      + (usesANEDecoder ? ["embeddings.f16"] : ["decoder.json", "decoder.f32"])
      + modelNames.flatMap { name in
        ["main.mlirb", "main.hash", "metadata.json"].map { "\(name).aimodel/\($0)" }
      }
  }
}

#if canImport(CoreAI)
  extension NemotronModelBundle {
    /// Creates the live transcriber for this bundle, resolving the
    /// requested language against the bundle's supported locales. A
    /// language with no matching supported tag is rejected here instead
    /// of failing later inside prompt validation; nil (or automatic)
    /// selects automatic detection where the runtime supports it.
    public func makeLiveTranscriber(
      language: GladeLanguage? = nil,
      wordTimings: STTWordTimingPolicy = .notRequested,
      lowLatencyPreview: Bool = true
    ) throws -> any STTLiveTranscribing<NemotronStreamingUpdate> {
      if promptDictionary.isEmpty, numberOfPrompts == 0 {
        // Single-language bundles carry no language prompts; the
        // language cannot select anything, so run automatic instead
        // of rejecting mismatched languages.
        return try NemotronLiveTranscriber(
          bundle: self, language: .automatic, wordTimings: wordTimings,
          lowLatencyPreview: lowLatencyPreview)
      }
      if let language, !language.isAutomatic,
        liveLanguageHint(for: language, supported: supportedLocales) == nil
      {
        throw STTError.unsupportedLanguage("Unsupported speech language")
      }
      return try NemotronLiveTranscriber(
        bundle: self, language: language ?? .automatic, wordTimings: wordTimings,
        lowLatencyPreview: lowLatencyPreview)
    }
  }
#endif
