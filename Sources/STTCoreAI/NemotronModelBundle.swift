import Foundation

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

    public init(directory: URL) throws {
        struct Metadata: Decodable {
            let format: String; let repository: String; let revision: String
            let chunk_milliseconds: Int; let query_positions: Int; let history_positions: Int
            let first_mel_frames: Int; let subsequent_mel_frames: Int
            let blank_id: Int; let vocabulary_size: Int; let decoder_hidden_size: Int
            let maximum_symbols_per_frame: Int
            let fused_subsampling: Bool?
            let prompt_dictionary: [String: Int]?
            let num_prompts: Int?
            let cache_history_positions: Int?
            let decoder_joint_batch_size: Int?
            let supported_locales: [String]?
            let decoder_backend: String?
        }
        let metadata = try JSONDecoder().decode(Metadata.self,
            from: Data(contentsOf: directory.appendingPathComponent("metadata.json")))
        let multilingual = metadata.repository == "nvidia/nemotron-3.5-asr-streaming-0.6b"
        guard metadata.format == "nemotron-rnnt-streaming-coreai-v1",
              multilingual || metadata.repository == "nvidia/nemotron-speech-streaming-en-0.6b",
              metadata.chunk_milliseconds == 1120, metadata.query_positions == 14,
              metadata.history_positions == (multilingual ? 56 : 70), metadata.first_mel_frames == 105,
              metadata.subsequent_mel_frames == 112, metadata.decoder_hidden_size == 640,
              metadata.blank_id == (multilingual ? 13087 : 1024),
              metadata.vocabulary_size == (multilingual ? 13088 : 1025),
              metadata.maximum_symbols_per_frame == 10 else {
            throw GraniteError.invalidBundle("unqualified Nemotron streaming configuration")
        }
        self.directory = directory; repository = metadata.repository; revision = metadata.revision
        chunkMilliseconds = metadata.chunk_milliseconds; blankID = metadata.blank_id
        vocabularySize = metadata.vocabulary_size; maximumSymbols = metadata.maximum_symbols_per_frame
        fusedSubsampling = metadata.fused_subsampling ?? false
        historyPositions = metadata.history_positions
        cacheHistoryPositions = metadata.cache_history_positions ?? historyPositions
        guard cacheHistoryPositions >= historyPositions, cacheHistoryPositions <= 70 else {
            throw GraniteError.invalidBundle("unsupported Nemotron cache storage shape")
        }
        numberOfPrompts = metadata.num_prompts ?? 0
        promptDictionary = metadata.prompt_dictionary ?? [:]
        supportedLocales = metadata.supported_locales ?? (multilingual ? [] : ["en"])
        guard ["cpu", "ane"].contains(metadata.decoder_backend ?? "cpu") else {
            throw GraniteError.invalidBundle("unsupported Nemotron decoder backend")
        }
        usesANEDecoder = metadata.decoder_backend == "ane"
        decoderJointBatchSize = metadata.decoder_joint_batch_size ?? 1
        guard (1...14).contains(decoderJointBatchSize) else {
            throw GraniteError.invalidBundle("invalid Nemotron decoder scheduling")
        }
        guard multilingual ? (numberOfPrompts == 128 && promptDictionary["auto"] == 101
                && promptDictionary.values.allSatisfy({ (0..<128).contains($0) }))
            : (numberOfPrompts == 0 && promptDictionary.isEmpty) else {
            throw GraniteError.invalidBundle("invalid Nemotron language prompts")
        }
    }

    public var modelNames: [String] {
        (fusedSubsampling ? ["encoder"] : ["subsampling", "encoder"]) + (usesANEDecoder ? ["decoder"] : [])
    }

    public var modelFiles: [String] {
        ["metadata.json", "vocabulary.json", "mel-filter.f32", "window.f32"]
            + (usesANEDecoder ? ["embeddings.f16"] : ["decoder.json", "decoder.f32"])
            + modelNames.flatMap { name in
                ["main.mlirb", "main.hash", "metadata.json"].map { "\(name).aimodel/\($0)" }
            }
    }
}
