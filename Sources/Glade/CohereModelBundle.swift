import Foundation

struct CohereDecoderGraphConfiguration: Decodable, Sendable {
  let batches: [Int]
  let frames: Int
  let cache: Int
  let precision: String
  let cacheLayout: String
  let cacheBuckets: [Int]?
  let scalarCacheBuckets: [Int]?
  let frameBuckets: [Int]?
  let frameBatches: [String: [Int]]?
  let frameCacheBuckets: [String: [Int]]?
  let selfCacheChannels: Int?
  let crossCacheChannels: Int?
  let ropeTheta: Double?
  let prefillTokens: Int?
  let perLaneControls: Bool?
  var selfChannels: Int { selfCacheChannels ?? 8192 }
  var sharedCacheBuckets: [Int] { cacheBuckets ?? [cache] }
  var supportedFrameBuckets: [Int] { frameBuckets ?? [frames] }
  var usesPerLaneControls: Bool { perLaneControls == true }

  func batches(for frameCapacity: Int) -> [Int] {
    frameBatches?[String(frameCapacity)] ?? batches
  }

  func cacheBuckets(for batch: Int, frames frameCapacity: Int? = nil) -> [Int] {
    if batch == 1 { return scalarCacheBuckets ?? sharedCacheBuckets }
    if let frameCapacity, let buckets = frameCacheBuckets?[String(frameCapacity)] {
      return buckets
    }
    return sharedCacheBuckets
  }

  func entryPrefix(for frameCapacity: Int) -> String {
    frameCapacity == frames ? "" : "frames_\(frameCapacity)_"
  }

  func recordingBatchSize(wideBatches: Bool) -> Int {
    // V2 requires a scalar entry. Always choose a width the bundle actually exports.
    wideBatches ? batches.last! : batches.last(where: { $0 <= 4 })!
  }

  init(directory: URL, layers: Int, maximumPositions: Int, isV2: Bool) throws {
    let decoder = JSONDecoder()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    self = try decoder.decode(
      Self.self, from: Data(contentsOf: directory.appendingPathComponent("decoder-graph.json")))
    guard cacheLayout == "time_contiguous", !batches.isEmpty, !isV2 || batches.first == 1,
      batches == Array(Set(batches)).sorted(),
      batches.allSatisfy({ (1...32).contains($0) }),
      (1...448).contains(frames), (16...maximumPositions).contains(cache),
      // V2 graphs size the cache at their largest bucket; published V1
      // graphs declare cache=256 with buckets up to the 1024-position
      // maximum, so V1 only requires the declared cache to be a bucket.
      isV2 ? sharedCacheBuckets.last == cache : sharedCacheBuckets.contains(cache),
      isV2
        ? selfCacheChannels == layers * 512
          && crossCacheChannels == layers * 1024
          && ropeTheta == 10000
        : selfCacheChannels == nil && crossCacheChannels == nil
          && ropeTheta == nil,
      !sharedCacheBuckets.isEmpty,
      sharedCacheBuckets == Array(Set(sharedCacheBuckets)).sorted(),
      sharedCacheBuckets.allSatisfy({ $0 >= 16 && $0 <= 1024 && $0 % 32 == 0 })
    else { throw STTError.invalidBundle("invalid Cohere graph decoder") }
    if let frameBuckets {
      guard isV2, !frameBuckets.isEmpty, frameBuckets == Array(Set(frameBuckets)).sorted(),
        frameBuckets.last == frames,
        frameBuckets.allSatisfy({ $0 > 0 && $0 <= 448 && $0 % 32 == 0 })
      else { throw STTError.invalidBundle("invalid Cohere decoder frame buckets") }
    }
    if let frameCacheBuckets {
      guard isV2,
        supportedFrameBuckets.allSatisfy({ bucket in
          guard let list = frameCacheBuckets[String(bucket)], !list.isEmpty else { return false }
          return list == Array(Set(list)).sorted() && list.last == cache
            && list.allSatisfy({ $0 >= 32 && $0 <= 1024 && $0 % 32 == 0 })
        })
      else { throw STTError.invalidBundle("invalid Cohere frame cache buckets") }
    }
    if let scalarCacheBuckets {
      guard isV2, cacheBuckets != nil,
        scalarCacheBuckets == Array(Set(scalarCacheBuckets)).sorted(),
        scalarCacheBuckets.last == cache, Set(sharedCacheBuckets).isSubset(of: scalarCacheBuckets),
        scalarCacheBuckets.allSatisfy({ $0 >= 32 && $0 % 32 == 0 })
      else { throw STTError.invalidBundle("invalid scalar Cohere cache capacities") }
    }
    if let prefillTokens {
      guard isV2, prefillTokens > 0, prefillTokens < cacheBuckets(for: 1)[0] else {
        throw STTError.invalidBundle("invalid Cohere prompt prefill length")
      }
    }
  }
}

public struct CohereModelBundle: Sendable {
  struct TimingConfiguration: Decodable, Sendable {
    let timestamp_stage, boundary_stage, classes, blank, window, minimum_duration: Int
    let penalty: Float
    let timestamp_output: String?
    let boundary_output: String?
    let timestamp_projection: String?
    var timestampOutputName: String { timestamp_output ?? "hidden" }
    var boundaryOutputName: String { boundary_output ?? "hidden" }
    var usesHostTimestampProjection: Bool { timestamp_projection == "host_f16" }
  }

  public static let languages: Set<String> = [
    "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh",
  ]
  public let directory: URL
  public let sourceRepository: String
  public let sourceRevision: String
  let decoderGraph: CohereDecoderGraphConfiguration?
  /// Number of independent recording chunks Glade schedules together by default.
  public var recordingBatchSize: Int {
    guard let decoderGraph else { return 8 }
    if usesHostTimestampProjection && decoderLayers <= 4 {
      return decoderGraph.recordingBatchSize(wideBatches: true)
    }
    #if os(macOS)
      return decoderGraph.recordingBatchSize(
        wideBatches: ProcessInfo.processInfo.physicalMemory >= 16 * 1024 * 1024 * 1024)
    #else
      return decoderGraph.recordingBatchSize(wideBatches: false)
    #endif
  }
  let encoderWidth: Int
  let decoderLayers: Int
  let decoderMaxPositions: Int
  let timing: TimingConfiguration?
  var isV2: Bool { timing != nil }
  var usesHostTimestampProjection: Bool { timing?.usesHostTimestampProjection == true }
  static let hostTimestampFiles = ["word-timestamp.f16", "word-timestamp-bias.f32"]
  public var supportsNativeWordTimings: Bool { isV2 }
  var encoderNames: [String] {
    ["subsampling"] + (0..<(stageBoundaries.count - 1)).map { "encoder_\($0)" }
      + (isV2
        ? (usesHostTimestampProjection ? ["word_boundary"] : ["word_timestamp", "word_boundary"])
        : [])
  }
  public var modelNames: [String] { encoderNames + ["decoder_cross", "decoder_step"] }
  public var alignmentModelNames: [String] {
    guard let timing else { return [] }
    return Array(encoderNames.prefix(timing.boundary_stage + 2))
      + (usesHostTimestampProjection ? ["word_boundary"] : ["word_timestamp", "word_boundary"])
  }
  public let frameBuckets: [Int]
  public let stageBoundaries: [Int]
  public let precision: String
  public let maximumAudioSeconds: Double
  public static let repository = "CohereLabs/cohere-transcribe-03-2026"
  public static let revision = "76b8b23e8607f35f0265a23d481b338fb0e26aea"

  public init(directory: URL) throws {
    struct Metadata: Decodable {
      let format: String
      let repository: String
      let revision: String
      let frame_buckets: [Int]
      let stage_boundaries: [Int]
      let precision: String
      let maximum_chunk_seconds: Double
      let dither: Double
      let encoder_width: Int
      let decoder_width: Int
      let decoder_layers: Int
      let vocabulary_size: Int
      let eos_id: Int
      let decoder_max_positions: Int
      let alignment: TimingConfiguration?
    }
    let m = try JSONDecoder().decode(
      Metadata.self, from: Data(contentsOf: directory.appendingPathComponent("metadata.json")))
    let isV2 = m.format == "cohere-transcribe-coreai-v2"
    let nano = m.repository == "CohereLabs/cohere-transcribe-2.0-nano"
    let stages = m.stage_boundaries
    guard
      isV2
        ? (nano || m.repository == "CohereLabs/cohere-transcribe-2.0")
          && m.revision.count == 40
          && m.revision.utf8.allSatisfy({ (48...57).contains($0) || (97...102).contains($0) })
        : m.format == "cohere-transcribe-coreai-v1" && m.repository == Self.repository
          && m.revision == Self.revision,
      !m.frame_buckets.isEmpty, m.frame_buckets == Array(Set(m.frame_buckets)).sorted(),
      m.frame_buckets.allSatisfy({ $0 > 0 && $0 <= 448 && $0 % 32 == 0 }),
      stages.first == 0, stages.last == (nano ? 24 : 48),
      stages == Array(Set(stages)).sorted(),
      ["w8a16", "fp16"].contains(m.precision), m.dither == 1e-5,
      m.encoder_width == (nano ? 768 : 1280),
      m.decoder_width == 1024, m.decoder_layers == (nano ? 4 : 8),
      m.vocabulary_size == 16384, m.eos_id == 3,
      m.decoder_max_positions == (isV2 ? 512 : 1024),
      m.maximum_chunk_seconds > 0, m.maximum_chunk_seconds <= 35,
      isV2 == (m.alignment != nil)
    else {
      throw STTError.invalidBundle("unsupported Cohere Transcribe configuration")
    }
    if let timing = m.alignment {
      let boundaryLayerEnd = nano ? 19 : 25
      let tsEndValid =
        timing.timestamp_output == nil
        ? stages[timing.timestamp_stage + 1] == 9
        : timing.timestamp_output == "timestamp_hidden"
          && stages[timing.timestamp_stage] < 9 && 9 < stages[timing.timestamp_stage + 1]
      let bdEndValid =
        timing.boundary_output == nil
        ? stages[timing.boundary_stage + 1] == boundaryLayerEnd
        : timing.boundary_output == "boundary_hidden"
          && stages[timing.boundary_stage] < boundaryLayerEnd
          && boundaryLayerEnd < stages[timing.boundary_stage + 1]
      let projValid =
        timing.timestamp_projection == nil || timing.timestamp_projection == "host_f16"
      guard timing.timestamp_stage >= 0, timing.boundary_stage >= timing.timestamp_stage,
        timing.boundary_stage < stages.count - 1,
        tsEndValid, bdEndValid, projValid,
        timing.classes == 14965, timing.blank == 14964,
        (1...128).contains(timing.window), timing.penalty.isFinite, timing.penalty >= 0,
        (1...32).contains(timing.minimum_duration)
      else { throw STTError.invalidBundle("invalid Cohere timing configuration") }
    }
    let hostTimingFiles =
      m.alignment?.usesHostTimestampProjection == true
      ? Self.hostTimestampFiles : []
    let sidecars =
      [
        "embeddings.f32", "embeddings.json", "vocabulary.json", "prompts.json", "mel-filter.f32",
        "window.f32",
      ] + (isV2 ? ["tokenizer.json", "alignment-tokenizer.json", "decoder-graph.json"] : [])
      + hostTimingFiles
    for name in sidecars {
      guard FileManager.default.fileExists(atPath: directory.appendingPathComponent(name).path)
      else { throw STTError.invalidBundle("missing Cohere asset \(name)") }
    }
    decoderGraph =
      isV2
      ? try CohereDecoderGraphConfiguration(
        directory: directory, layers: m.decoder_layers, maximumPositions: m.decoder_max_positions,
        isV2: true) : nil
    self.directory = directory
    sourceRepository = m.repository
    sourceRevision = m.revision
    encoderWidth = m.encoder_width
    decoderLayers = m.decoder_layers
    decoderMaxPositions = m.decoder_max_positions
    timing = m.alignment
    frameBuckets = m.frame_buckets
    stageBoundaries = m.stage_boundaries
    precision = m.precision
    maximumAudioSeconds = min(m.maximum_chunk_seconds, Double(m.frame_buckets.last! * 8 - 1) / 100)
    for name in isV2 ? modelNames : encoderNames {
      _ = try CoreAIModelAsset.required(in: directory, named: name)
    }
  }
  public func makeTranscriber(
    language: String = "en", style: SpeechTranscriptionStyle = .verbatim,
    includeWordTimings: Bool = true, encoderConcurrency: Int? = nil,
    preparationProgress: (@Sendable (STTPreparationProgress) async -> Void)? = nil
  ) throws -> any STTTranscribing {
    #if canImport(CoreAI)
      return try CohereTranscriber(
        bundle: self, language: language, style: style, includeWordTimings: includeWordTimings,
        encoderConcurrency: encoderConcurrency,
        preparationProgress: preparationProgress)
    #else
      throw STTError.unsupportedPlatform
    #endif
  }

  /// Align supplied text to a bounded audio window without loading the decoder.
  public func makeForcedAligner() throws -> any STTForcedAligning {
    guard supportsNativeWordTimings else {
      throw STTError.invalidBundle("Cohere bundle does not provide forced alignment")
    }
    #if canImport(CoreAI)
      return try CohereForcedAligner(runtime: CohereTranscriber(bundle: self))
    #else
      throw STTError.unsupportedPlatform
    #endif
  }

  public func alignment(language: String = "en") throws -> STTForcedAlignment {
    guard supportsNativeWordTimings else {
      throw STTError.invalidBundle("Cohere bundle does not provide forced alignment")
    }
    return STTForcedAlignment(language: language) { try makeForcedAligner() }
  }

  static func languageCode(_ language: String) -> String {
    if language == "auto" { return language }
    let code = Locale(identifier: language).language.languageCode?.identifier ?? language
    return code == "cmn" ? "zh" : code
  }
}

/// Channels-first projected features. Enables encoding and decoding in separate
/// phases without storing audio-sized intermediate states or dropping context.
public struct CohereEncodedChunk: Sendable {
  private let floatStorage: [Float]?
  let halfStorage: [Float16]?
  public var values: [Float] {
    if let floatStorage { return floatStorage }
    if let halfStorage { return halfStorage.map(Float.init) }
    return []
  }
  public let frames: Int
  public let capacity: Int
  public let sampleCount: Int
  let timingScores: CohereTimingScores?
  public init(values: [Float], frames: Int, capacity: Int, sampleCount: Int) {
    self.floatStorage = values
    self.halfStorage = nil
    self.frames = frames
    self.capacity = capacity
    self.sampleCount = sampleCount
    self.timingScores = nil
  }
  init(
    halfValues: [Float16], frames: Int, capacity: Int, sampleCount: Int,
    timingScores: CohereTimingScores?
  ) {
    self.floatStorage = nil
    self.halfStorage = halfValues
    self.frames = frames
    self.capacity = capacity
    self.sampleCount = sampleCount
    self.timingScores = timingScores
  }
  init(
    values: [Float], frames: Int, capacity: Int, sampleCount: Int, timingScores: CohereTimingScores?
  ) {
    self.floatStorage = values
    self.halfStorage = nil
    self.frames = frames
    self.capacity = capacity
    self.sampleCount = sampleCount
    self.timingScores = timingScores
  }
}
