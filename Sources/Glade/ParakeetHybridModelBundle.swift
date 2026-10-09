import Foundation

public enum ParakeetDecodingMode: String, Sendable, Codable { case tdt, ctc }

/// The 110M checkpoint's shared encoder, CTC head and single-layer TDT predictor.
public struct ParakeetHybridModelBundle: Sendable {
    public let directory: URL
    public let frames: Int
    public let precision: String
    public let revision: String
    public let profile: String?
    public let chunkSeconds: Double
    public let encoderConcurrency: Int
    public let decoderBatchSize: Int
    public let cpuDecoderMaxBatchSize: Int
    public let defaultDecodingMode: ParakeetDecodingMode
    public var maximumAudioSeconds: Double { Double(frames * 8 - 1) / 100 }
    public var modelNames: [String] { ["subsampling", "encoder", "decoder_batch"] }

    public init(directory: URL) throws {
        struct Metadata: Decodable {
            let format, repository, revision, precision: String
            let frame_buckets: [Int]
            let mel_bins, encoder_width, encoder_layers, decoder_layers, decoder_width: Int
            let vocabulary_size, blank_id, maximum_symbols_per_frame: Int
            let durations, decoder_batches: [Int]
            let frame_seconds: Double
        }
        struct Policy: Decodable {
            let profile: String?
            let chunk_seconds: Double
            let encoder_concurrency, decoder_batch_size, cpu_decoder_max_batch_size: Int
            let mode: ParakeetDecodingMode
        }
        let m = try JSONDecoder().decode(Metadata.self, from: Data(contentsOf: directory.appendingPathComponent("metadata.json")))
        guard m.format == "parakeet-hybrid-coreai-v1", m.repository == "nvidia/parakeet-tdt_ctc-110m",
              m.frame_buckets.count == 1, let frames = m.frame_buckets.first,
              frames > 0, frames <= 4096, frames % 32 == 0,
              m.mel_bins == 80, m.encoder_width == 512, m.encoder_layers == 17,
              m.decoder_layers == 1, m.decoder_width == 640,
              m.vocabulary_size == 1025, m.blank_id == 1024,
              m.maximum_symbols_per_frame == 10, m.durations == [0,1,2,3,4],
              m.decoder_batches == [16,32,64,128], m.frame_seconds == 0.08,
              ["fp16","w8a16"].contains(m.precision) else {
            throw GraniteError.invalidBundle("unsupported Parakeet 110M configuration")
        }
        let policy = try JSONDecoder().decode(Policy.self, from: Data(contentsOf: directory.appendingPathComponent("runtime.json")))
        guard policy.chunk_seconds.isFinite, policy.chunk_seconds >= 1,
              policy.chunk_seconds <= Double(frames*8-1)/100,
              (1...4).contains(policy.encoder_concurrency), (1...128).contains(policy.decoder_batch_size), (0...32).contains(policy.cpu_decoder_max_batch_size) else {
            throw GraniteError.invalidBundle("invalid Parakeet 110M scheduling")
        }
        if let profile = policy.profile, !["fast", "quality"].contains(profile) {
            throw GraniteError.invalidBundle("unsupported Parakeet 110M profile")
        }
        for name in ["subsampling", "encoder", "decoder_batch"] { _ = try CoreAIModelAsset.required(in: directory, named: name) }
        for name in ["mel-filter.f32", "window.f32", "vocabulary.json", "decoder.json", "decoder.f32"] {
            guard FileManager.default.fileExists(atPath: directory.appendingPathComponent(name).path) else { throw GraniteError.invalidBundle("missing \(name)") }
        }
        self.directory = directory; self.frames = frames; precision = m.precision; revision = m.revision
        profile = policy.profile
        chunkSeconds = policy.chunk_seconds; encoderConcurrency = policy.encoder_concurrency
        decoderBatchSize = policy.decoder_batch_size
        cpuDecoderMaxBatchSize = policy.cpu_decoder_max_batch_size
        defaultDecodingMode = policy.mode
    }

    public func makeTranscriber(mode: ParakeetDecodingMode? = nil,
        encoderConcurrency: Int? = nil,
        preparationProgress: (@Sendable (GranitePreparationProgress) async -> Void)? = nil) throws -> any GraniteTranscribing {
        #if canImport(CoreAI)
        return try ParakeetHybridTranscriber(bundle: self, mode: mode ?? defaultDecodingMode,
            encoderConcurrency: encoderConcurrency, preparationProgress: preparationProgress)
        #else
        throw GraniteError.unsupportedPlatform
        #endif
    }
}
