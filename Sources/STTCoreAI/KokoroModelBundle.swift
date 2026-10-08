import Foundation

public enum KokoroError: LocalizedError, Sendable {
    case invalidBundle(String), unsupportedPhoneme(String), inputTooLong, audioTooLong, nonfiniteOutput
    public var errorDescription: String? {
        switch self {
        case .invalidBundle(let reason): "Invalid Kokoro bundle: \(reason)"
        case .unsupportedPhoneme(let symbol): "Kokoro does not recognize phoneme \(symbol)."
        case .inputTooLong: "The phoneme sequence exceeds this bundle’s token capacity."
        case .audioTooLong: "The predicted speech exceeds this bundle’s acoustic capacity."
        case .nonfiniteOutput: "Kokoro produced a nonfinite value."
        }
    }
}

/// Metadata and original voice styles for an exported Kokoro v1.0 pipeline.
/// Callers supply phonemes, as the upstream KModel does; G2P is independent.
public struct KokoroModelBundle: Sendable {
    public let directory: URL
    public let tokenCapacity: Int
    public let frameCapacity: Int
    public let vocoderBatchCapacity: Int
    public var spectrumCapacity: Int { (frameCapacity*120+32)/32*32 }
    public let voices: [String]
    public let vocabulary: [String: Int]
    public let modelNames: [String]
    public let computeUnits: [String: String]
    struct Metadata: Decodable {
        let model_family: String
        let schema_version: Int
        let sample_rate, token_capacity, frame_capacity, style_dimension: Int
        let vocoder_batch_capacity: Int?
        let voices, model_names: [String]
        let vocabulary: [String: Int]
        let normalization: String
        let compute_units: [String: String]
    }
    public init(directory: URL) throws {
        let metadata = try JSONDecoder().decode(Metadata.self, from: Data(contentsOf: directory.appendingPathComponent("metadata.json")))
        guard metadata.schema_version == 1, metadata.model_family == "kokoro", metadata.sample_rate == 24000, metadata.style_dimension == 256,
              metadata.normalization == "masked_full_utterance", (4...512).contains(metadata.token_capacity),
              (16...4096).contains(metadata.frame_capacity), !metadata.voices.isEmpty,
              [1,2,4,8].contains(metadata.vocoder_batch_capacity ?? 1),
              metadata.voices.allSatisfy({ !$0.isEmpty && !$0.contains("/") && !$0.contains("..") }),
              metadata.vocabulary.values.allSatisfy({ (1..<178).contains($0) }),
              metadata.model_names == ["text", "prosody", "acoustic", "vocoder"],
              Set(metadata.compute_units.keys) == Set(metadata.model_names),
              metadata.compute_units.values.allSatisfy({ ["neural_engine", "gpu", "cpu"].contains($0) }) else {
            throw KokoroError.invalidBundle("unsupported architecture or shape metadata")
        }
        for file in ["cpu.f32", "cpu.json"] + metadata.voices.map({ $0 + ".f32" }) {
            guard FileManager.default.fileExists(atPath: directory.appendingPathComponent(file).path) else {
                throw KokoroError.invalidBundle("missing \(file)")
            }
        }
        for name in metadata.model_names { _ = try CoreAIModelAsset.required(in: directory, named: name) }
        self.directory = directory; tokenCapacity = metadata.token_capacity; frameCapacity = metadata.frame_capacity
        vocoderBatchCapacity = metadata.vocoder_batch_capacity ?? 1
        voices = metadata.voices; vocabulary = metadata.vocabulary; modelNames = metadata.model_names
        computeUnits = metadata.compute_units
    }

    public func tokens(for phonemes: String) throws -> [Int32] {
        let scalars = phonemes.unicodeScalars
        guard !scalars.isEmpty, scalars.count + 2 <= tokenCapacity else { throw KokoroError.inputTooLong }
        return [0] + (try scalars.map { scalar in
            guard let id = vocabulary[String(scalar)] else { throw KokoroError.unsupportedPhoneme(String(scalar)) }
            return Int32(id)
        }) + [0]
    }
}

public struct KokoroSynthesis: Sendable {
    public let pcm: [Float]
    public let tokenDurations: [Int]
    public var sampleRate: Int { 24000 }
    public var audioSeconds: Double { Double(pcm.count) / 24000 }
}
