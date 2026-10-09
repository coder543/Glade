import Foundation

/// Qwen's decoder-heavy recognizer has its own cache and generation conventions.
public struct QwenASRModelBundle: Sendable {
    public let directory: URL
    public let repository: String
    public let revision: String
    public let precision: String
    public let maximumAudioSeconds: Double
    public let decoderBatches: [Int]
    public let prefillCapacity: Int
    public let contextCapacity: Int
    public let decoderContextBuckets: [Int]
    let compactCache: Bool
    let gpuSDPADecoder: Bool
    let stageBoundaries: [Int]
    let cnnBatch: Int
    let audioCapacity: Int
    let vocabularySize: Int
    let audioToken: Int
    let transcriptToken: Int
    let eosTokens: Set<Int>
    let ropeTheta: Double
    let headPartitions: Int
    let decoderAssetNames: [String]
    let textBlockSize: Int?
    var textAssetNames: [String] { (0..<(stageBoundaries.count-1)).map { "text_\($0)" } }
    public var modelNames: [String] {
        ["subsampling", "audio"] + textAssetNames + decoderAssetNames.filter { !textAssetNames.contains($0) } + ["head"]
    }

    public init(directory: URL) throws {
        struct Spec: Decodable {
            let format, repository, revision, precision: String
            let sample_rate, minimum_audio_samples, mel_bins, fft_size, hop_samples, mel_chunk_frames: Int
            let cnn_batch, cnn_positions_per_chunk, audio_window_positions, audio_capacity: Int
            let hidden_size, audio_hidden_size, vocabulary_size, prefill_capacity, context_capacity: Int
            let text_stage_boundaries, decoder_batches, eos_token_ids: [Int]
            let key_value_channels_per_layer, head_dimension, audio_token_id, asr_text_token_id: Int
            let head_partition_size, head_partitions: Int
            let maximum_audio_seconds, rope_theta: Double
            let decoder_cache_layout: String
            let decoder_context_buckets: [Int]?
            let compact_cache: Bool?
            let gpu_sdpa_decoder: Bool?
            let text_decoder_assets: [String]?
            let text_block_size: Int?
        }
        let m = try JSONDecoder().decode(Spec.self, from: Data(contentsOf: directory.appendingPathComponent("metadata.json")))
        let contexts = m.decoder_context_buckets ?? [m.context_capacity]
        let textNames = (0..<max(0,m.text_stage_boundaries.count-1)).map { "text_\($0)" }
        let decoderNames = m.text_decoder_assets ?? textNames
        guard m.format == "qwen3-asr-coreai-v1", m.repository == "Qwen/Qwen3-ASR-1.7B",
              ["fp16", "w8a16"].contains(m.precision), m.sample_rate == 16000,
              m.minimum_audio_samples == 8000, m.mel_bins == 128, m.fft_size == 400,
              m.hop_samples == 160, m.mel_chunk_frames == 100, m.cnn_batch == 8,
              m.cnn_positions_per_chunk == 13, m.audio_window_positions == 104, m.audio_capacity == 128,
              m.hidden_size == 2048, m.audio_hidden_size == 1024, m.vocabulary_size == 151936,
              m.key_value_channels_per_layer == 1024, m.head_dimension == 128,
              m.text_stage_boundaries.first == 0, m.text_stage_boundaries.last == 28,
              zip(m.text_stage_boundaries, m.text_stage_boundaries.dropFirst()).allSatisfy({ $0 < $1 }),
              decoderNames.count == textNames.count, Set(decoderNames).count == decoderNames.count,
              zip(decoderNames,textNames).allSatisfy({ name,text in
                  !name.isEmpty && name.range(of: "^[A-Za-z0-9_]+$", options: .regularExpression) != nil &&
                  !["subsampling","audio","head"].contains(name) && (!textNames.contains(name) || name == text)
              }),
              m.prefill_capacity >= 128, m.prefill_capacity % 128 == 0,
              m.context_capacity > m.prefill_capacity, m.context_capacity <= 65536, m.context_capacity % 128 == 0,
              contexts == Array(Set(contexts)).sorted(), contexts.last == m.context_capacity,
              contexts.allSatisfy({ $0 >= m.prefill_capacity && $0 % 128 == 0 }),
              contexts.count == 1 || m.compact_cache == true,
              m.text_block_size == nil || ([32,64,128].contains(m.text_block_size!) &&
                  m.decoder_batches.allSatisfy({ $0 <= m.text_block_size! }) && m.compact_cache == true &&
                  m.gpu_sdpa_decoder != true && m.text_decoder_assets == nil),
              m.decoder_batches.first == 1, m.decoder_batches == Array(Set(m.decoder_batches)).sorted(),
              m.decoder_batches.allSatisfy({ [1,2,4,5,8,16,32].contains($0) }),
              m.head_partition_size == 2048, m.head_partitions == 75,
              m.decoder_cache_layout == "layer_channels_lane_time", m.rope_theta == 1000000,
              m.maximum_audio_seconds.isFinite, m.maximum_audio_seconds > 0, m.maximum_audio_seconds <= 1200,
              Int(ceil(m.maximum_audio_seconds))*13+32 <= m.prefill_capacity,
              m.eos_token_ids == [151643,151645], m.audio_token_id == 151676, m.asr_text_token_id == 151704 else {
            throw GraniteError.invalidBundle("unsupported Qwen3-ASR configuration")
        }
        self.directory = directory; repository = m.repository; revision = m.revision; precision = m.precision
        maximumAudioSeconds = m.maximum_audio_seconds; decoderBatches = m.decoder_batches
        prefillCapacity = m.prefill_capacity; contextCapacity = m.context_capacity
        decoderContextBuckets = contexts; compactCache = m.compact_cache ?? false
        gpuSDPADecoder = m.gpu_sdpa_decoder ?? false
        decoderAssetNames = decoderNames
        textBlockSize = m.text_block_size
        stageBoundaries = m.text_stage_boundaries; cnnBatch = m.cnn_batch; audioCapacity = m.audio_capacity
        vocabularySize = m.vocabulary_size; audioToken = m.audio_token_id; transcriptToken = m.asr_text_token_id
        eosTokens = Set(m.eos_token_ids); ropeTheta = m.rope_theta; headPartitions = m.head_partitions
        for name in modelNames { _ = try CoreAIModelAsset.required(in: directory, named: name) }
        for name in ["embeddings.f16", "tokenizer.json", "prompts.json", "mel-filter.f32", "window.f32"] {
            guard FileManager.default.fileExists(atPath: directory.appendingPathComponent(name).path) else {
                throw GraniteError.invalidBundle("missing Qwen3-ASR \(name)")
            }
        }
    }

    func decodeEntry(batch: Int, context: Int) -> String {
        if textBlockSize != nil && batch == 1 { return "context_\(context)" }
        return "decode_\(batch)" + (context == contextCapacity ? "" : "_context_\(context)")
    }

    public func makeTranscriber(language: String? = nil, decoderPlacement: QwenASRDecoderPlacement = .ane,
        preparationProgress: (@Sendable (GranitePreparationProgress) async -> Void)? = nil) throws -> any GraniteTranscribing {
        #if canImport(CoreAI)
        return try QwenASRTranscriber(bundle: self, language: language, decoderPlacement: decoderPlacement,
            preparationProgress: preparationProgress)
        #else
        throw GraniteError.unsupportedPlatform
        #endif
    }
}

public enum QwenASRDecoderPlacement: String, Sendable { case ane, gpu }
