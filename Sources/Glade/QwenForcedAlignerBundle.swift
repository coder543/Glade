import Foundation

/// Runtime shapes and conventions come from the distributed model metadata.
public struct QwenForcedAlignerBundle: Sendable {
    public let directory: URL
    public let repository: String
    public let revision: String
    public let precision: String
    public let supportedLocales: [String]
    public let qualifiedAdditionalLocales: [String]
    public let maximumAudioSeconds: Double
    public let textCapacities: [Int]
    public let prefillCapacity: Int
    public let contextCapacity: Int
    let cnnBatch: Int
    let audioCapacity: Int
    let stageBoundaries: [Int]
    let headCapacity: Int
    let timestampClasses: Int
    let timestampMilliseconds: Int
    let timestampToken: Int
    let audioToken: Int
    let audioStartToken: Int
    let audioEndToken: Int
    let vocabularySize: Int
    let ropeTheta: Double
    public var modelNames: [String] {
        ["subsampling", "audio"] + (0..<(stageBoundaries.count - 1)).map { "text_\($0)" } + ["head"]
    }

    public var modelFiles: [String] {
        ["metadata.json", "embeddings.f16", "tokenizer.json", "mel-filter.f32", "window.f32"] +
        modelNames.flatMap { name in ["main.mlirb", "main.hash", "metadata.json"].map { "\(name).aimodel/\($0)" } }
    }

    public func alignment(language: String = "en") -> STTForcedAlignment {
        STTForcedAlignment(language: language) {
            #if canImport(CoreAI)
            return try QwenForcedAligner(bundle: self)
            #else
            throw GraniteError.unsupportedPlatform
            #endif
        }
    }

    public init(directory: URL) throws {
        struct Metadata: Decodable {
            let format, repository, revision, precision: String
            let sample_rate, minimum_audio_samples, mel_bins, fft_size, hop_samples, mel_chunk_frames: Int
            let cnn_positions_per_chunk, cnn_batch, audio_window_positions, audio_capacity, hidden_size: Int
            let text_capacities, text_stage_boundaries: [Int]
            let text_prefill_capacity, text_context_capacity: Int?
            let head_capacity, timestamp_classes, timestamp_milliseconds: Int
            let timestamp_token_id, audio_token_id, audio_start_token_id, audio_end_token_id: Int
            let vocabulary_size, head_dimension: Int
            let supported_locales: [String]
            let qualified_additional_locales: [String]?
            let maximum_audio_seconds, rope_theta: Double
            let causal_text_attention: Bool
        }
        let m = try JSONDecoder().decode(Metadata.self, from: Data(contentsOf: directory.appendingPathComponent("metadata.json")))
        guard m.format == "qwen3-forced-aligner-coreai-v1", ["fp16", "w8a16"].contains(m.precision),
              m.sample_rate == 16000, m.minimum_audio_samples == 8000, m.mel_bins == 128,
              m.fft_size == 400, m.hop_samples == 160, m.mel_chunk_frames == 100,
              m.cnn_positions_per_chunk == 13, [1, 2, 4, 8].contains(m.cnn_batch),
              m.audio_window_positions == 104, m.audio_capacity >= 104, m.audio_capacity <= 256,
              m.hidden_size == 1024, m.head_dimension == 128, m.causal_text_attention,
              !m.text_capacities.isEmpty, m.text_capacities == Array(Set(m.text_capacities)).sorted(),
              m.text_capacities.allSatisfy({ (32...8192).contains($0) && $0 % 32 == 0 }),
              m.text_stage_boundaries.first == 0, m.text_stage_boundaries.last == 28,
              zip(m.text_stage_boundaries, m.text_stage_boundaries.dropFirst()).allSatisfy({ $0 < $1 }),
              (1...1024).contains(m.head_capacity), m.timestamp_classes == 5000,
              m.timestamp_milliseconds == 80, m.vocabulary_size == 152064,
              [m.timestamp_token_id, m.audio_token_id, m.audio_start_token_id, m.audio_end_token_id].allSatisfy({ (0..<m.vocabulary_size).contains($0) }),
              m.maximum_audio_seconds.isFinite, m.maximum_audio_seconds > 0, m.maximum_audio_seconds <= 300,
              m.rope_theta.isFinite, m.rope_theta > 1, !m.supported_locales.isEmpty else {
            throw GraniteError.invalidBundle("unsupported Qwen forced-aligner metadata")
        }
        self.directory = directory; repository = m.repository; revision = m.revision; precision = m.precision
        supportedLocales = m.supported_locales; maximumAudioSeconds = m.maximum_audio_seconds
        qualifiedAdditionalLocales = m.qualified_additional_locales ?? []
        prefillCapacity = m.text_prefill_capacity ?? 0
        contextCapacity = m.text_context_capacity ?? m.text_capacities.last!
        guard (prefillCapacity == 0 && contextCapacity == m.text_capacities.last!) ||
              (prefillCapacity >= 128 && prefillCapacity % 128 == 0 && contextCapacity <= 8192 &&
               contextCapacity > prefillCapacity && contextCapacity % prefillCapacity == 0 && contextCapacity >= m.text_capacities.last!) else {
            throw GraniteError.invalidBundle("invalid Qwen causal-prefill geometry")
        }
        textCapacities = m.text_capacities; cnnBatch = m.cnn_batch; audioCapacity = m.audio_capacity
        stageBoundaries = m.text_stage_boundaries; headCapacity = m.head_capacity
        timestampClasses = m.timestamp_classes; timestampMilliseconds = m.timestamp_milliseconds
        timestampToken = m.timestamp_token_id; audioToken = m.audio_token_id
        audioStartToken = m.audio_start_token_id; audioEndToken = m.audio_end_token_id
        vocabularySize = m.vocabulary_size; ropeTheta = m.rope_theta
        for name in ["subsampling", "audio", "head"] + (0..<(stageBoundaries.count - 1)).map({ "text_\($0)" }) {
            _ = try CoreAIModelAsset.required(in: directory, named: name)
        }
    }
}
