import Foundation

/// Specialized offline Parakeet TDT bundle, including Ultra and Phonon-2 weights.
public struct ParakeetModelBundle: Sendable {
    public let directory: URL
    public let frameBuckets: [Int]
    public let precision: String
    public let repository: String
    public let revision: String
    public let vocabularySize: Int
    public let profile: String?
    public let runtimePolicy: ParakeetRuntimePolicy?
    public let fusedSubsampling: Bool
    public let encoderBatchSize: Int
    public let encoderBatchLayout: String
    /// Magnitude restored after the subsampling graph, before encoder input.
    public let subsamplingOutputScale: Float16
    public let subsamplingValidMask: Bool
    public let nativeVAD: ParakeetUltraVADConfiguration?
    public let decoderStorage: String
    public let externalEncoderWeights: Bool
    public let batchedDecoderOnly: Bool
    public let encoderAssetNames: [String]
    public let phononChunking: PhononChunkingConfiguration?
    public var maximumAudioSeconds: Double {
        min(Double(frameBuckets.last! * 8 - 1) / 100, repository == "moondream/parakeet-ultra" ? 30 : .infinity)
    }
    public var modelNames: [String] {
        (fusedSubsampling ? [] : ["subsampling"]) + encoderAssetNames
            + (runtimePolicy?.decoder == "ane" ? (batchedDecoderOnly ? ["decoder_batch"] : ["decoder", "decoder_batch"]) : [])
    }

    public init(directory: URL) throws {
        struct Metadata: Decodable {
            let format: String
            let repository: String
            let revision: String
            let frame_buckets: [Int]
            let precision: String
            let blank_id: Int
            let vocabulary_size: Int
            let durations: [Int]
            let maximum_symbols_per_frame: Int
            let fused_subsampling: Bool?
            let encoder_batch_size: Int?
            let encoder_batch_layout: String?
            let subsampling_output_scale: Int?
            let subsampling_valid_mask: Bool?
            let vad: ParakeetUltraVADConfiguration?
            let decoder_storage: String?
            let encoder_weight_storage: String?
            let decoder_graph_layout: String?
            let encoder_stage_boundaries: [Int]?
            let phonon_chunking: PhononChunkingConfiguration?
        }
        let m = try JSONDecoder().decode(Metadata.self,
            from: Data(contentsOf: directory.appendingPathComponent("metadata.json")))
        guard m.format == "parakeet-tdt-coreai-v1", ["nvidia/parakeet-tdt-0.6b-v2": 1025, "nvidia/parakeet-tdt-0.6b-v3": 8193, "moondream/parakeet-ultra": 8193, "FermionResearch/Phonon-2": 8193][m.repository] == m.vocabulary_size,
              !m.frame_buckets.isEmpty, m.frame_buckets == Array(Set(m.frame_buckets)).sorted(),
              m.frame_buckets.allSatisfy({ $0 > 0 && $0 <= 4096 && $0 % 32 == 0 }),
              ["w8a16", "fp16", "lut4a16", "lut6a16"].contains(m.precision), m.blank_id == m.vocabulary_size-1, m.durations == [0, 1, 2, 3, 4], m.maximum_symbols_per_frame == 10 else {
            throw GraniteError.invalidBundle("unsupported Parakeet configuration")
        }
        guard !m.precision.hasPrefix("lut") || m.repository == "FermionResearch/Phonon-2",
              m.repository != "FermionResearch/Phonon-2" || m.subsampling_valid_mask == true else {
            throw GraniteError.invalidBundle("unsupported Phonon-2 compression or subsampling mask")
        }
        let fused = m.fused_subsampling ?? false
        let batchSize = m.encoder_batch_size ?? 1
        let batchLayout = m.encoder_batch_layout ?? "height"
        let outputScale = m.subsampling_output_scale ?? 1
        guard [1, 2, 4, 8, 16, 32, 64, 128, 256].contains(outputScale), !fused || outputScale == 1 else {
            throw GraniteError.invalidBundle("unsupported Parakeet subsampling output scale")
        }
        guard [1, 2, 4, 8, 16].contains(batchSize), ["height", "batch"].contains(batchLayout), !fused || batchSize == 1 else {
            throw GraniteError.invalidBundle("unsupported Parakeet encoder batch")
        }
        let encoderNames: [String]
        if let boundaries = m.encoder_stage_boundaries {
            guard !fused, boundaries.first == 0, boundaries.last == 24,
                  boundaries.count >= 2, boundaries.count <= 25,
                  boundaries.allSatisfy({ (0...24).contains($0) }),
                  boundaries == Array(Set(boundaries)).sorted() else {
                throw GraniteError.invalidBundle("unsupported Parakeet encoder stages")
            }
            encoderNames = (0..<boundaries.count-1).map { "encoder_\($0)" }
        } else { encoderNames = ["encoder"] }
        for name in encoderNames + (fused ? [] : ["subsampling"]) {
            _ = try CoreAIModelAsset.required(in: directory, named: name)
        }
        let storage = m.decoder_storage ?? "float32"
        guard m.decoder_graph_layout == nil || m.decoder_graph_layout == "batched-only" else {
            throw GraniteError.invalidBundle("unsupported Parakeet decoder graph layout")
        }
        if let encoderStorage = m.encoder_weight_storage {
            guard encoderStorage == "phonon-five-value-v1", m.repository == "FermionResearch/Phonon-2",
                  batchSize == 1, !fused, m.encoder_stage_boundaries != nil,
                  ["encoder.fv","encoder-packed.json"].allSatisfy({ FileManager.default.fileExists(atPath: directory.appendingPathComponent($0).path) }) else {
                throw GraniteError.invalidBundle("unsupported external encoder weights")
            }
        }
        guard storage == "float32" || (storage == "phonon-int6-v1" && m.repository == "FermionResearch/Phonon-2") else {
            throw GraniteError.invalidBundle("unsupported Parakeet decoder storage")
        }
        let decoderAssets = storage == "float32" ? ["decoder.f32", "decoder.json"] : ["decoder.i6", "decoder-packed.json"]
        let assets = decoderAssets + ["vocabulary.json", "mel-filter.f32", "window.f32"]
        for name in assets {
            guard FileManager.default.fileExists(atPath: directory.appendingPathComponent(name).path) else {
                throw GraniteError.invalidBundle("missing \(name)")
            }
        }
        let policyURL = directory.appendingPathComponent("runtime.json")
        let policy: ParakeetRuntimePolicy?
        if FileManager.default.fileExists(atPath: policyURL.path) {
            let loaded = try JSONDecoder().decode(ParakeetRuntimePolicy.self, from: Data(contentsOf: policyURL))
            try loaded.validate(maximumAudioSeconds: Double(m.frame_buckets.last! * 8 - 1)/100)
            if loaded.decoder == "ane" {
                if m.decoder_graph_layout != "batched-only" {
                    _ = try CoreAIModelAsset.required(in: directory, named: "decoder")
                }
                _ = try CoreAIModelAsset.required(in: directory, named: "decoder_batch")
            }
            policy = loaded
        } else { policy = nil }
        runtimePolicy = policy
        profile = policy?.profile
        self.directory = directory
        frameBuckets = m.frame_buckets
        precision = m.precision
        decoderStorage = storage
        externalEncoderWeights = m.encoder_weight_storage != nil
        batchedDecoderOnly = m.decoder_graph_layout == "batched-only"
        encoderAssetNames = encoderNames
        repository = m.repository
        revision = m.revision
        vocabularySize = m.vocabulary_size
        fusedSubsampling = fused
        encoderBatchSize = batchSize
        encoderBatchLayout = batchLayout
        subsamplingOutputScale = Float16(outputScale)
        subsamplingValidMask = m.subsampling_valid_mask ?? false
        nativeVAD = m.vad
        phononChunking = m.phonon_chunking
        if let configuration = phononChunking {
            guard repository == "FermionResearch/Phonon-2", encoderBatchSize == 1 else {
                throw GraniteError.invalidBundle("Phonon pause policy requires Phonon weights")
            }
            try configuration.validate(capacity: maximumAudioSeconds)
        }
        if policy?.chunkPolicy == "phonon", phononChunking == nil || policy?.chunkSeconds != phononChunking?.maximumSeconds {
            throw GraniteError.invalidBundle("missing or inconsistent Phonon pause policy")
        }
        if policy?.chunkPolicy == "learned", nativeVAD == nil {
            throw GraniteError.invalidBundle("learned chunking requires the checkpoint's speech head")
        }
        if let vad = m.vad {
            guard m.repository == "moondream/parakeet-ultra", !fused, batchSize == 1, subsamplingValidMask,
                  vad.blockSeconds == 120, vad.hiddenSize == 128, vad.contextKernel == 5,
                  vad.threshold == 0.5, vad.minimumSpeechSeconds == 0.1, vad.minimumGapSeconds == 0.1,
                  vad.minimumPauseSeconds == 0.2, vad.minimumSegmentSeconds == 1, vad.maximumSegmentSeconds == 30,
                  ["vad.f32","vad.json"].allSatisfy({ FileManager.default.fileExists(atPath:directory.appendingPathComponent($0).path) }) else {
                throw GraniteError.invalidBundle("unsupported Parakeet Ultra speech head")
            }
        }
    }

    public func makeTranscriber(preparationProgress: (@Sendable (GranitePreparationProgress) async -> Void)? = nil) throws -> any GraniteTranscribing {
        #if canImport(CoreAI)
        var options: ParakeetDecoderOptions = []
        if runtimePolicy?.decoderReuseOutputs == true { options.insert(.reuseOutputs) }
        if runtimePolicy?.decoderCacheFeatures == true { options.insert(.cachedFeatures) }
        return try ParakeetTranscriber(bundle: self,
            decoderPlacement: runtimePolicy?.decoder == "ane" ? .ane : .cpu,
            decoderOptions: options,
            encoderConcurrency: runtimePolicy?.encoderConcurrency ?? 1, preparationProgress: preparationProgress)
        #else
        throw GraniteError.unsupportedPlatform
        #endif
    }
}

public struct ParakeetUltraVADConfiguration: Decodable, Sendable {
    let blockSeconds, hiddenSize, contextKernel: Int
    let threshold, minimumSpeechSeconds, minimumGapSeconds, minimumPauseSeconds, minimumSegmentSeconds, maximumSegmentSeconds: Double
    enum CodingKeys: String, CodingKey {
        case blockSeconds = "block_seconds", hiddenSize = "hidden_size", contextKernel = "context_kernel"
        case threshold, minimumSpeechSeconds = "minimum_speech_seconds", minimumGapSeconds = "minimum_gap_seconds"
        case minimumPauseSeconds = "minimum_pause_seconds", minimumSegmentSeconds = "minimum_segment_seconds", maximumSegmentSeconds = "maximum_segment_seconds"
    }
}

/// Scheduling settings distributed alongside the model, independent of its UI label.
public struct ParakeetRuntimePolicy: Decodable, Sendable {
    public let profile: String
    public let chunkPolicy: String
    public let chunkSeconds: Double
    public let encoderConcurrency: Int
    public let decoder: String
    public let decoderBatchSize: Int
    public let decoderReuseOutputs: Bool
    public let decoderCacheFeatures: Bool

    enum CodingKeys: String, CodingKey {
        case profile, decoder
        case chunkPolicy = "chunk_policy", chunkSeconds = "chunk_seconds"
        case encoderConcurrency = "encoder_concurrency", decoderBatchSize = "decoder_batch_size"
        case decoderReuseOutputs = "decoder_reuse_outputs", decoderCacheFeatures = "decoder_cache_features"
    }

    func validate(maximumAudioSeconds: Double) throws {
        guard ["fast", "quality"].contains(profile), ["fixed", "quiet", "learned", "phonon"].contains(chunkPolicy),
              chunkSeconds.isFinite, chunkSeconds >= 1, chunkSeconds <= maximumAudioSeconds,
              (1...4).contains(encoderConcurrency), ["cpu", "ane"].contains(decoder),
              (1...(decoder == "cpu" ? 32 : 128)).contains(decoderBatchSize),
              decoder != "cpu" || (!decoderReuseOutputs && !decoderCacheFeatures) else {
            throw GraniteError.invalidBundle("unsupported Parakeet runtime policy")
        }
    }
}
