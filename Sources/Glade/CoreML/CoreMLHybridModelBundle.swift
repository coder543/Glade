import Foundation

/// Compiled Core ML Parakeet 110M encoder with native TDT or CTC decoding.
public struct CoreMLHybridModelBundle: Sendable {
    public let directory: URL
    public let frames, concurrency, batchSize: Int
    public let chunkSeconds: Double
    public let graphs: [String]
    public init(directory: URL) throws {
        struct Metadata: Decodable {
            let format, repository, revision, precision, relative_attention, encoder_output, ctc_output, frontend: String
            let frame_buckets, durations: [Int]
            let mel_bins, encoder_width, encoder_layers, decoder_width, decoder_layers, vocabulary_size, blank_id, maximum_symbols_per_frame: Int
            let frame_seconds: Double
            let accurate_silu: Bool
            let graphs: [String]
        }
        struct Policy: Decodable {
            let chunk_seconds: Double
            let encoder_concurrency, recording_batch_size: Int
            let compute_units, prediction_api, specialization_strategy: String
        }
        let metadata = try JSONDecoder().decode(Metadata.self, from: Data(contentsOf: directory.appending(path: "metadata.json")))
        let policy = try JSONDecoder().decode(Policy.self, from: Data(contentsOf: directory.appending(path: "runtime.json")))
        try CoreMLBundleValidation.requireRevision(metadata.revision)
        guard metadata.format == "parakeet-hybrid-coreml-v1", metadata.repository == "nvidia/parakeet-tdt_ctc-110m",
            metadata.graphs == ["subsampling.mlmodelc", "encoder.mlmodelc"],
            metadata.frame_buckets == [192], metadata.mel_bins == 80, metadata.encoder_width == 512,
            metadata.encoder_layers == 17,
            metadata.decoder_layers == 1, metadata.decoder_width == 640,
            metadata.vocabulary_size == 1025, metadata.blank_id == 1024,
            metadata.durations == [0, 1, 2, 3, 4], metadata.maximum_symbols_per_frame == 10,
            metadata.frame_seconds == 0.08,
            metadata.relative_attention == "full-fourier", metadata.accurate_silu,
            metadata.encoder_output == "encoded",
              metadata.ctc_output == "ctc_tokens", metadata.frontend == "parakeet-80-mel-v1", ["fp16","w8a16"].contains(metadata.precision),
              policy.chunk_seconds == 15, (1...8).contains(policy.encoder_concurrency), (1...32).contains(policy.recording_batch_size),
              policy.compute_units == "cpuAndNeuralEngine", policy.prediction_api == "async", policy.specialization_strategy == "fastPrediction",
              (metadata.graphs + ["vocabulary.json","decoder.f32","decoder.json","window.f32","mel-filter.f32"]).allSatisfy({ FileManager.default.fileExists(atPath: directory.appending(path: $0).path) }) else {
            throw GraniteError.invalidBundle("Unsupported or incomplete Core ML 110M bundle")
        }
        self.directory = directory; frames = 192; graphs = metadata.graphs
        chunkSeconds = policy.chunk_seconds; concurrency = policy.encoder_concurrency; batchSize = policy.recording_batch_size
    }
    public var maximumAudioSeconds: Double { Double(frames*8-1)/100 }
}
