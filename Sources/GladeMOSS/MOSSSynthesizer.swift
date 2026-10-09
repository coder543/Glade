import Foundation
import MLX
import Glade

public struct MOSSModelBundle: Sendable {
    public let languageDirectory, codecDirectory: URL
    public init(languageDirectory: URL, codecDirectory: URL) throws {
        for (directory, names) in [(languageDirectory,["config.json","tokenizer.json"]),
                                   (codecDirectory,["metadata.json","boundary.json","boundary.f32"])] {
            for name in names where !FileManager.default.fileExists(atPath: directory.appending(path: name).path) {
                throw MOSSError.invalidBundle("missing \(name)")
            }
        }
        guard FileManager.default.fileExists(atPath: languageDirectory.appending(path: "packing.json").path)
            || FileManager.default.fileExists(atPath: languageDirectory.appending(path: MOSSMappedWeights.manifestName).path) else {
            throw MOSSError.invalidBundle("missing language packing metadata")
        }
        self.languageDirectory = languageDirectory; self.codecDirectory = codecDirectory
    }
}

public struct MOSSProgress: Sendable {
    public enum Stage: String, Sendable { case preparing, generating, decoding, recovering, loadingTransformer }
    public let stage: Stage
    public let completedUnits, pendingUnits, activeLanes, generatedPositions: Int
}

public struct MOSSUnitMeasurement: Codable, Sendable {
    public let order: [Int]
    public let characters, generatedPositions: Int
    public let audioSeconds, codecSeconds: Double
    public let estimate: MOSSSpeechEstimate
    public let recovered: Bool
}
public struct MOSSBatchMeasurement: Codable, Sendable {
    public let lanes: Int
    public let promptPositions, generationLimits: [Int]
    public let cacheUpperBoundBytes: Int
    public let seconds: Double
}
public struct MOSSDecodeMeasurement: Codable, Sendable {
    public let lanes, steps: Int
    public let seconds: Double
}
public enum MOSSAudioDelivery: String, Sendable { case sourceOrder, completionOrder }
public enum MOSSWeightResidency: String, Sendable { case resident, releaseForCodec }
/// Overlap requires resident transformer weights. One codec job runs alongside
/// generation, with bounded buffering and the same ordered delivery contract.
public enum MOSSRenderingPolicy: String, Sendable { case serial, overlap }
public struct MOSSPhaseMeasurement: Codable, Sendable {
    public let queuedUnits, liveLanes: Int
    public let releasedGPUBytes: UInt64
    public let unloadSeconds: Double
    public internal(set) var reloadSeconds: Double
    public let renderSeconds: Double
    /// Includes any admissions and the first language step after remapping;
    /// mapping time alone does not include deferred file-page faults.
    public internal(set) var resumeToFirstStepSeconds: Double? = nil
    public internal(set) var overlappedLanguageSeconds: Double = 0
}
public struct MOSSSynthesisStatistics: Sendable {
    public let units: [MOSSUnitMeasurement]
    public let batches: [MOSSBatchMeasurement]
    public let decode: [MOSSDecodeMeasurement]
    public let phases: [MOSSPhaseMeasurement]
    public let synthesisSeconds: Double
    public let firstAudioSeconds: Double?
}
public struct MOSSAudioChunk: Sendable {
    public let order: [Int]
    public let text: String
    public let audio: TTSAudio
}
public struct MOSSSynthesis: Sendable {
    public let audio: TTSAudio
    public let units: [MOSSUnitMeasurement]
    public let batches: [MOSSBatchMeasurement]
    public let synthesisSeconds: Double
    public let firstAudioSeconds: Double?
    public let decode: [MOSSDecodeMeasurement]
    public let phases: [MOSSPhaseMeasurement]
    public var statistics: MOSSSynthesisStatistics {
        MOSSSynthesisStatistics(units: units, batches: batches, decode: decode, phases: phases,
                                synthesisSeconds: synthesisSeconds, firstAudioSeconds: firstAudioSeconds)
    }
}

/// Experimental native MOSS runtime: GPU language generation and ANE Core AI
/// waveform decoding. Python is used only to export/qualify the bundle.
public actor MOSSSynthesizer: TTSSynthesizing {
    /// MLX's reusable-buffer pool is process-wide. An application can opt into a
    /// smaller pool before loading its models; this does not cap active tensors.
    public static func limitReusableGPUMemory(to bytes: Int) throws {
        guard bytes >= 0 else { throw TTSError.invalidRequest("Invalid GPU buffer-pool limit") }
        Memory.cacheLimit = bytes; Memory.clearCache()
    }
    package static var gpuMemory: [String: UInt64] {
        ["mlx_active_bytes": UInt64(Memory.activeMemory), "mlx_cached_bytes": UInt64(Memory.cacheMemory),
         "mlx_peak_active_bytes": UInt64(Memory.peakMemory)]
    }
    public let bundle: MOSSModelBundle
    public let budget: MOSSGenerationBudget
    public let maximumBatchSize, maximumKVCacheBytes: Int
    /// Bounded GPU prefill preserves the complete prompt and causal KV history.
    public let prefillChunkSize: Int
    /// Measurements for the most recent common-interface session, separated by
    /// its compatible request groups. Resets before the next session starts.
    public internal(set) var lastSessionStatistics: [MOSSSynthesisStatistics] = []
    let processor: MOSSTextProcessor
    let decoder: MOSSAudioDecoder
    let voice: MOSSVoiceConditioning?
    let recovery: MFATTSPrefixRecovery?
    var language: MOSSLanguage?
    var busy = false
    var weightResidency: MOSSWeightResidency
    var renderingPolicy: MOSSRenderingPolicy
    var minimumPhaseFrames: Int
    let maximumBufferedAudioChunks: Int
    var savedPrompt: MOSSLanguage.PromptState?
    private var codecPrepared = false
    var generationCapture: (@Sendable (Int, MOSSTextUnit, [Int32], Int, Bool) throws -> Void)?
    var firstGenerationTestLimit: Int?

    package func limitFirstGenerationForRecoveryTest(to positions: Int) throws {
        guard !busy, (128...budget.maximumGeneratedPositions).contains(positions) else {
            throw TTSError.invalidRequest("Invalid recovery-test generation limit")
        }
        firstGenerationTestLimit = positions
    }

    /// Explicit benchmark diagnostics; applications do not persist token traces.
    package func captureGenerations(_ receiver: @escaping @Sendable (Int, MOSSTextUnit, [Int32], Int, Bool) throws -> Void) throws {
        guard !busy else { throw TTSError.busy }; generationCapture = receiver
    }

    public init(bundle: MOSSModelBundle, budget: MOSSGenerationBudget = .standard,
                maximumBatchSize: Int = 2, maximumKVCacheBytes: Int = 2 * 1024 * 1024 * 1024,
                voice: MOSSVoiceConditioning? = nil, recovery: MFATTSPrefixRecovery? = nil,
                codecResidency: MOSSCodecResidency = .resident,
                weightResidency: MOSSWeightResidency = .resident,
                renderingPolicy: MOSSRenderingPolicy = .serial,
                maximumBufferedAudioChunks: Int = 2, minimumPhaseFrames: Int = 128, prefillChunkSize: Int = 128) throws {
        guard (1...64).contains(maximumBatchSize), maximumKVCacheBytes > 0, (1...128).contains(prefillChunkSize),
              (1...64).contains(maximumBufferedAudioChunks), (1...4096).contains(minimumPhaseFrames),
              renderingPolicy != .overlap || weightResidency == .resident else {
            throw TTSError.invalidRequest("Invalid MOSS batching configuration")
        }
        self.bundle = bundle; self.budget = budget; self.maximumBatchSize = maximumBatchSize
        self.maximumKVCacheBytes = maximumKVCacheBytes
        self.voice = voice; self.recovery = recovery; self.weightResidency = weightResidency
        self.renderingPolicy = renderingPolicy; self.maximumBufferedAudioChunks = maximumBufferedAudioChunks
        self.minimumPhaseFrames = minimumPhaseFrames; self.prefillChunkSize = prefillChunkSize
        processor = try MOSSTextProcessor(tokenizerURL: bundle.languageDirectory.appending(path: "tokenizer.json"))
        decoder = try MOSSAudioDecoder(directory: bundle.codecDirectory, residency: codecResidency)
    }
    public func prepare() async throws {
        guard !busy else { throw TTSError.busy }; busy = true; defer { busy = false }
        try await load()
    }
    func loadLanguage() throws {
        if language == nil {
            language = try MOSSLanguage(directory: bundle.languageDirectory, prefillChunkSize: prefillChunkSize)
            if let savedPrompt { language!.restorePrompt(savedPrompt); self.savedPrompt = nil }
        }
    }
    func load() async throws {
        if weightResidency == .releaseForCodec {
            if !codecPrepared {
                try await decoder.prepare(); try await decoder.unload(); codecPrepared = true
            }
            try await decoder.releaseWeights()
            try loadLanguage()
        } else {
            try loadLanguage(); try await decoder.prepare(); codecPrepared = true
        }
    }
    public func unload() async throws {
        guard !busy else { throw TTSError.busy }
        language = nil; savedPrompt = nil
        try await decoder.unload(); await recovery?.unload(); Memory.clearCache()
    }
    public func synthesize(_ request: TTSRequest) async throws -> TTSAudio {
        guard case .text(let text) = request.input else { throw TTSError.unsupportedInput("MOSS requires text.") }
        guard request.voice == nil, request.speed == 1 else {
            throw TTSError.invalidRequest("Choose a MOSS reference voice when constructing the synthesizer; speed control is not supported.")
        }
        return try await synthesize(texts: [text], language: request.language ?? "English", seed: request.seed).audio
    }

    /// Convenience API collecting the complete waveform. Streaming callbacks
    /// use source order by default, regardless of generation completion order.
    package func synthesize(texts: [String], language: String = "English", seed: UInt64 = 42,
                           delivery: MOSSAudioDelivery = .sourceOrder,
                           progress: (@Sendable (MOSSProgress) -> Void)? = nil,
                           audioChunk: (@Sendable (MOSSAudioChunk) async throws -> Void)? = nil) async throws -> MOSSSynthesis {
        try await run(texts: texts, language: language, seed: seed, delivery: delivery,
                      collectingAudio: true, progress: progress, audioChunk: audioChunk)
    }

    /// Does not accumulate the complete waveform. Awaiting the receiver provides
    /// backpressure for disk writers/players. `order` is a stable source path;
    /// lexicographic order reconstructs the input when completion-order delivery
    /// is explicitly requested.
    package func synthesizeStreaming(texts: [String], language: String = "English", seed: UInt64 = 42,
                                    delivery: MOSSAudioDelivery = .sourceOrder,
                                    progress: (@Sendable (MOSSProgress) -> Void)? = nil,
                                    audioChunk: @escaping @Sendable (MOSSAudioChunk) async throws -> Void) async throws -> MOSSSynthesisStatistics {
        try await run(texts: texts, language: language, seed: seed, delivery: delivery,
                      collectingAudio: false, progress: progress, audioChunk: audioChunk).statistics
    }

}
