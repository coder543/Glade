import Foundation

/// Specialized offline Parakeet TDT V2 bundle, independent of Granite graphs.
public struct ParakeetModelBundle: Sendable {
    public let directory: URL
    public let frameBuckets: [Int]
    public let precision: String
    public let fusedSubsampling: Bool
    public let encoderBatchSize: Int
    public let encoderBatchLayout: String
    public var maximumAudioSeconds: Double { Double(frameBuckets.last! * 8 - 1) / 100 }

    public init(directory: URL) throws {
        struct Metadata: Decodable {
            let format: String
            let repository: String
            let frame_buckets: [Int]
            let precision: String
            let blank_id: Int
            let vocabulary_size: Int
            let durations: [Int]
            let maximum_symbols_per_frame: Int
            let fused_subsampling: Bool?
            let encoder_batch_size: Int?
            let encoder_batch_layout: String?
        }
        let m = try JSONDecoder().decode(Metadata.self,
            from: Data(contentsOf: directory.appendingPathComponent("metadata.json")))
        guard m.format == "parakeet-tdt-coreai-v1", m.repository == "nvidia/parakeet-tdt-0.6b-v2",
              !m.frame_buckets.isEmpty, m.frame_buckets == Array(Set(m.frame_buckets)).sorted(),
              m.frame_buckets.allSatisfy({ $0 > 0 && $0 <= 1536 && $0 % 32 == 0 }),
              ["w8a16", "fp16"].contains(m.precision), m.blank_id == 1024,
              m.vocabulary_size == 1025, m.durations == [0, 1, 2, 3, 4], m.maximum_symbols_per_frame == 10 else {
            throw GraniteError.invalidBundle("unsupported Parakeet V2 configuration")
        }
        let fused = m.fused_subsampling ?? false
        let batchSize = m.encoder_batch_size ?? 1
        let batchLayout = m.encoder_batch_layout ?? "height"
        guard [1, 2, 4, 8, 16].contains(batchSize), ["height", "batch"].contains(batchLayout), !fused || batchSize == 1 else {
            throw GraniteError.invalidBundle("unsupported Parakeet encoder batch")
        }
        let assets = ["encoder.aimodel", "decoder.f32", "decoder.json",
                      "vocabulary.json", "mel-filter.f32", "window.f32"] + (fused ? [] : ["subsampling.aimodel"])
        for name in assets {
            guard FileManager.default.fileExists(atPath: directory.appendingPathComponent(name).path) else {
                throw GraniteError.invalidBundle("missing \(name)")
            }
        }
        self.directory = directory
        frameBuckets = m.frame_buckets
        precision = m.precision
        fusedSubsampling = fused
        encoderBatchSize = batchSize
        encoderBatchLayout = batchLayout
    }

    public func makeTranscriber(preparationProgress: (@Sendable (GranitePreparationProgress) async -> Void)? = nil) throws -> any GraniteTranscribing {
        #if canImport(CoreAI)
        return try ParakeetTranscriber(bundle: self, preparationProgress: preparationProgress)
        #else
        throw GraniteError.unsupportedPlatform
        #endif
    }
}
