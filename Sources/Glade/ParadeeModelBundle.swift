import Foundation

/// Single-voice Paradee v1.0 layout. Runtime shapes and phase-filter semantics
/// are supplied by the bundle rather than inferred from a model filename.
public struct ParadeeModelBundle: Sendable {
    public let directory: URL
    public let tokenCapacity: Int
    public let frameCapacity: Int
    public let vocabulary: [String: Int]
    public let computeUnits: [String: String]
    public let cpuFloat16Storage: Bool
    public let frontendDirectory: URL
    public let modelNames = ["text", "prosody", "acoustic", "vocoder"]
    public var spectrumCapacity: Int { (frameCapacity*120+32)/32*32 }
    private struct PhaseLock: Decodable {
        let fft_size, hop_size, smoothing_frames, lower_bin, upper_bin_exclusive, voiced_threshold: Int
    }
    private struct Metadata: Decodable {
        let schema_version, sample_rate, token_capacity, frame_capacity: Int
        let text_width, text_style_width, decoder_style_width, acoustic_channels: Int
        let model_family, normalization: String
        let cpu_storage: String
        let vocabulary: [String: Int]
        let compute_units: [String: String]
        let model_names: [String]
        let phase_lock: PhaseLock
        let frontend: MisakiFrontendReference
    }
    public init(directory: URL) throws {
        let m = try JSONDecoder().decode(Metadata.self, from: Data(contentsOf: directory.appendingPathComponent("metadata.json")))
        guard m.schema_version == 1, m.model_family == "paradee", m.sample_rate == 24000,
              m.normalization == "masked_full_utterance", (4...512).contains(m.token_capacity),
              (16...4096).contains(m.frame_capacity), m.text_width == 192, m.text_style_width == 32,
              m.decoder_style_width == 16, m.acoustic_channels == 128, m.model_names == modelNames,
              ["float16","float32"].contains(m.cpu_storage), m.frontend.languages == ["en-US"],
              m.phase_lock.fft_size == 1024, m.phase_lock.hop_size == 256, m.phase_lock.smoothing_frames == 33,
              m.phase_lock.lower_bin == 86, m.phase_lock.upper_bin_exclusive == 342, m.phase_lock.voiced_threshold == 60,
              m.vocabulary.values.allSatisfy({ (1..<178).contains($0) }),
              Set(m.compute_units.keys) == Set(modelNames),
              m.compute_units.values.allSatisfy({ ["neural_engine","gpu","cpu"].contains($0) }) else {
            throw KokoroError.invalidBundle("unsupported Paradee architecture or metadata")
        }
        for name in modelNames { _ = try CoreAIModelAsset.required(in: directory, named: name) }
        for name in [m.cpu_storage == "float16" ? "cpu.f16" : "cpu.f32","cpu.json"] {
            guard FileManager.default.fileExists(atPath: directory.appendingPathComponent(name).path) else {
                throw KokoroError.invalidBundle("missing \(name)")
            }
        }
        self.directory = directory; tokenCapacity = m.token_capacity; frameCapacity = m.frame_capacity
        vocabulary = m.vocabulary; computeUnits = m.compute_units
        cpuFloat16Storage = m.cpu_storage == "float16"
        guard try m.frontend.availableLanguages(in:directory).contains(.americanEnglish) else { throw KokoroError.invalidBundle("missing American English frontend") }
        frontendDirectory = try m.frontend.resolve(in:directory)
    }
    public func tokens(for phonemes: String) throws -> [Int32] {
        guard !phonemes.isEmpty, phonemes.unicodeScalars.count+2 <= tokenCapacity else { throw KokoroError.inputTooLong }
        return [0] + (try phonemes.unicodeScalars.map { scalar in
            guard let value = vocabulary[String(scalar)] else { throw KokoroError.unsupportedPhoneme(String(scalar)) }
            return Int32(value)
        }) + [0]
    }
}
