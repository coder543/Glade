import Foundation

public struct CohereModelBundle: Sendable {
    public let directory: URL
    public let frameBuckets: [Int]
    public let stageBoundaries: [Int]
    public let precision: String
    public let maximumAudioSeconds: Double
    public static let repository = "CohereLabs/cohere-transcribe-03-2026"
    public static let revision = "76b8b23e8607f35f0265a23d481b338fb0e26aea"

    public init(directory: URL) throws {
        struct Metadata: Decodable {
            let format: String; let repository: String; let revision: String
            let frame_buckets: [Int]; let stage_boundaries: [Int]; let precision: String
            let maximum_chunk_seconds: Double; let dither: Double
            let encoder_width: Int; let decoder_width: Int; let decoder_layers: Int
            let vocabulary_size: Int; let eos_id: Int; let decoder_max_positions: Int
        }
        let m = try JSONDecoder().decode(Metadata.self, from: Data(contentsOf: directory.appendingPathComponent("metadata.json")))
        guard m.format == "cohere-transcribe-coreai-v1", m.repository == Self.repository, m.revision == Self.revision,
              !m.frame_buckets.isEmpty, m.frame_buckets == Array(Set(m.frame_buckets)).sorted(),
              m.frame_buckets.allSatisfy({ $0 > 0 && $0 <= 448 && $0 % 32 == 0 }),
              m.stage_boundaries.first == 0, m.stage_boundaries.last == 48,
              m.stage_boundaries == Array(Set(m.stage_boundaries)).sorted(),
              ["w8a16","fp16"].contains(m.precision), m.dither == 1e-5,
              m.encoder_width == 1280, m.decoder_width == 1024, m.decoder_layers == 8,
              m.vocabulary_size == 16384, m.eos_id == 3, m.decoder_max_positions == 1024,
              m.maximum_chunk_seconds > 0, m.maximum_chunk_seconds <= 35 else {
            throw GraniteError.invalidBundle("unsupported Cohere Transcribe configuration")
        }
        for name in ["subsampling"] + (0..<(m.stage_boundaries.count-1)).map({ "encoder_\($0)" }) {
            _ = try CoreAIModelAsset.required(in: directory, named: name)
        }
        for name in ["embeddings.f32", "embeddings.json", "vocabulary.json", "prompts.json", "mel-filter.f32", "window.f32"] {
            guard FileManager.default.fileExists(atPath: directory.appendingPathComponent(name).path) else {
                throw GraniteError.invalidBundle("missing Cohere asset \(name)")
            }
        }
        self.directory = directory; frameBuckets = m.frame_buckets
        stageBoundaries = m.stage_boundaries; precision = m.precision
        maximumAudioSeconds = min(m.maximum_chunk_seconds, Double(m.frame_buckets.last!*8-1)/100)
    }
    public func makeTranscriber(language: String = "en", preparationProgress: (@Sendable (GranitePreparationProgress) async -> Void)? = nil) throws -> any GraniteTranscribing {
        #if canImport(CoreAI)
        return try CohereTranscriber(bundle: self, language: language, preparationProgress: preparationProgress)
        #else
        throw GraniteError.unsupportedPlatform
        #endif
    }
}

/// Channels-first projected features. Enables encoding and decoding in separate
/// phases without storing audio-sized intermediate states or dropping context.
public struct CohereEncodedChunk: Sendable {
    public let values: [Float]
    public let frames: Int
    public let capacity: Int
    public let sampleCount: Int
    public init(values: [Float], frames: Int, capacity: Int, sampleCount: Int) {
        self.values = values; self.frames = frames; self.capacity = capacity; self.sampleCount = sampleCount
    }
}
