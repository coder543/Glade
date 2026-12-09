import Foundation

/// Nemotron 3 Diarization has its own graph and streaming-state contract.
public struct NemotronDiarizationModelBundle: Sendable {
  public let directory: URL
  public let profile: String
  public let repository: String
  public let revision: String
  public let chunkFrames: Int
  public let rightContextFrames: Int
  public let encoderCapacity: Int
  let embeddingCapacity: Int
  let cacheFrames: Int
  let fifoFrames: Int
  let updateFrames: Int

  public init(directory: URL) throws {
    struct Metadata: Decodable {
      let format, repository, revision, profile, precision: String
      let chunk_frames, right_context_frames, speaker_cache_frames, fifo_frames,
        cache_update_frames: Int
      let encoder_capacity, embedding_capacity, hidden_size, speakers, subsampling_factor: Int
      let sample_rate, hop_samples, silence_frames_per_speaker: Int
      let prediction_score_threshold, latest_frames_score_boost: Float
      let strong_boost_rate, weak_boost_rate, min_positive_scores_rate: Float
    }
    let m = try BundleJSON.decode(Metadata.self, directory: directory, file: "metadata.json")
    guard m.format == "nemotron3-diarization-coreai-v1",
      m.repository == "nvidia/Nemotron-3-Diarization",
      ["fp16", "w8a16"].contains(m.precision),
      ["fast32", "fast128"].contains(m.profile),
      m.chunk_frames == (m.profile == "fast32" ? 32 : 128),
      m.right_context_frames == 4, m.speaker_cache_frames == 264,
      m.fifo_frames == 40, m.cache_update_frames == 40,
      m.embedding_capacity == m.chunk_frames + m.right_context_frames,
      m.encoder_capacity >= m.speaker_cache_frames + m.fifo_frames + m.embedding_capacity,
      m.encoder_capacity <= 512, m.hidden_size == 512, m.speakers == 8,
      m.subsampling_factor == 8, m.sample_rate == 16000, m.hop_samples == 160,
      m.prediction_score_threshold == 0.25, m.latest_frames_score_boost == 0.05,
      m.strong_boost_rate == 0.75, m.weak_boost_rate == 1.5,
      m.min_positive_scores_rate == 0.5, m.silence_frames_per_speaker == 1
    else {
      throw STTError.unsupportedConfiguration("unsupported Nemotron 3 Diarization contract")
    }
    self.directory = directory
    profile = m.profile
    repository = m.repository
    revision = m.revision
    chunkFrames = m.chunk_frames
    rightContextFrames = m.right_context_frames
    encoderCapacity = m.encoder_capacity
    embeddingCapacity = m.embedding_capacity
    cacheFrames = m.speaker_cache_frames
    fifoFrames = m.fifo_frames
    updateFrames = m.cache_update_frames
  }

  public var modelNames: [String] { Self.preparationModelNames }

  /// Graph asset names every diarization bundle carries, available
  /// without loading bundle metadata (preparation inventories are
  /// enumerated before bundles are downloaded).
  public static let preparationModelNames = ["embedding", "encoder"]
  public var modelFiles: [String] {
    ["metadata.json", "silence.f32", "mel-filter.f32", "window.f32"]
      + modelNames.flatMap { name in
        ["main.mlirb", "main.hash", "metadata.json"].map { "\(name).aimodel/\($0)" }
      }
  }
}
