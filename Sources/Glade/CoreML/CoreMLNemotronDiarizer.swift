import CoreML
import Foundation

/// Public Core ML backend with the qualified source frontend
/// and arrival-order speaker cache. The graph is independent of Core AI assets.
public actor CoreMLNemotronDiarizer {
    private struct Bundle: Decodable, Sendable {
        let format, repository, revision, profile, precision: String
        let chunk_frames, right_context_frames, speaker_cache_frames, fifo_frames, cache_update_frames: Int
        let encoder_capacity, embedding_capacity, hidden_size, speakers, subsampling_factor: Int
        let sample_rate, hop_samples, silence_frames_per_speaker: Int
        let prediction_score_threshold, latest_frames_score_boost: Float
        let strong_boost_rate, weak_boost_rate, min_positive_scores_rate: Float
        let frontend: String
        let query_tile: Int
        let fused_qkv: Bool
        let graphs: [String]

        func validate() throws {
            guard format == "nemotron3-diarization-coreml-v1", repository == "nvidia/Nemotron-3-Diarization",
                  ["fp16", "w8a16"].contains(precision), ["fast32", "fast128"].contains(profile),
                  chunk_frames == (profile == "fast32" ? 32 : 128), right_context_frames == 4,
                  speaker_cache_frames == 264, fifo_frames == 40, cache_update_frames == 40,
                  embedding_capacity == chunk_frames+right_context_frames,
                  encoder_capacity == (profile == "fast32" ? 352 : 448),
                  hidden_size == 512, speakers == 8, subsampling_factor == 8,
                  sample_rate == 16000, hop_samples == 160, prediction_score_threshold == 0.25,
                  latest_frames_score_boost == 0.05, strong_boost_rate == 0.75,
                  weak_boost_rate == 1.5, min_positive_scores_rate == 0.5,
                  silence_frames_per_speaker == 1, frontend == "nemotron-128-mel-v1",
                  query_tile == 0, !fused_qkv else {
                throw GraniteError.invalidBundle("unsupported Core ML Nemotron 3 Diarization contract")
            }
            try CoreMLBundleValidation.requireRevision(revision)
            try CoreMLBundleValidation.requireGraphs(graphs, names: ["embedding", "encoder"])
        }
    }

    private struct Policy: Decodable {
        let profile, compute_units, prediction_api, specialization_strategy, state: String
        let encoder_concurrency: Int
    }

    private let bundle: Bundle
    private let directory: URL
    private let cpuOnly: Bool
    private let policy: Policy
    private var frontend: NemotronFeatures
    private var cache: NemotronDiarizationCache
    private var pending: [Float] = []
    private var graphs: CoreMLDiarizationGraphs?
    private var emittedFrames = 0
    private var finished = false
    private var failed = false
    private var busy = false
    private let timing: (@Sendable (String, Double) -> Void)?
    private let preparationProgress: (@Sendable (GranitePreparationProgress) async -> Void)?

    public init(directory: URL, cpuOnly: Bool = false,
         stageTiming: (@Sendable (String, Double) -> Void)? = nil,
         preparationProgress: (@Sendable (GranitePreparationProgress) async -> Void)? = nil) throws {
        let bundle = try JSONDecoder().decode(Bundle.self,
            from: Data(contentsOf: directory.appendingPathComponent("metadata.json")))
        try bundle.validate()
        let policy = try JSONDecoder().decode(Policy.self,
            from: Data(contentsOf: directory.appendingPathComponent("runtime.json")))
        guard policy.profile == "coreml", policy.compute_units == "cpuAndNeuralEngine",
              policy.prediction_api == "async", ["default", "fastPrediction"].contains(policy.specialization_strategy),
              policy.encoder_concurrency == 1, policy.state == "source-arrival-order-speaker-cache-and-fifo" else {
            throw GraniteError.invalidBundle("unsupported Core ML diarization scheduling")
        }
        for name in ["embedding", "encoder"] {
            guard FileManager.default.fileExists(atPath: directory.appendingPathComponent(name+".mlmodelc").path) else {
                throw GraniteError.invalidBundle("missing compiled Core ML graph \(name)")
            }
        }
        self.bundle = bundle; self.directory = directory; self.cpuOnly = cpuOnly; self.policy = policy
        timing = stageTiming; self.preparationProgress = preparationProgress
        frontend = try NemotronFeatures(directory: directory)
        let silence = try ParakeetFeatures.floats(directory.appendingPathComponent("silence.f32"))
        guard silence.count == 512, silence.allSatisfy(\.isFinite) else {
            throw GraniteError.invalidBundle("invalid diarization silence embedding")
        }
        cache = NemotronDiarizationCache(capacity: bundle.speaker_cache_frames,
            fifoCapacity: bundle.fifo_frames, updatePeriod: bundle.cache_update_frames, silence: silence)
    }

    public func prepare() async throws {
        guard !busy else { throw GraniteError.invalidBundle("diarizer is busy") }
        busy = true; defer { busy = false }
        try await loadGraphs()
    }

    private func loadGraphs() async throws {
        guard graphs == nil else { return }
        var models: [String: MLModel] = [:]
        for (index, name) in ["embedding", "encoder"].enumerated() {
            try Task.checkCancellation()
            await preparationProgress?(.init(asset: name, completedAssets: index, totalAssets: 2,
                functionCount: 1, phase: .starting, seconds: 0))
            try Task.checkCancellation()
            let start = ProcessInfo.processInfo.systemUptime
            let configuration = MLModelConfiguration()
            configuration.computeUnits = cpuOnly ? .cpuOnly : .cpuAndNeuralEngine
            configuration.optimizationHints.specializationStrategy = policy.specialization_strategy == "default" ? .default : .fastPrediction
            models[name] = try MLModel(contentsOf: directory.appendingPathComponent(name+".mlmodelc"), configuration: configuration)
            let elapsed = ProcessInfo.processInfo.systemUptime-start
            timing?("prepare_\(name)", elapsed)
            await preparationProgress?(.init(asset: name, completedAssets: index+1, totalAssets: 2,
                functionCount: 1, phase: .ready, seconds: elapsed))
        }
        try Task.checkCancellation()
        graphs = try CoreMLDiarizationGraphs(embedding: models["embedding"]!, encoder: models["encoder"]!,
            embeddingCapacity: bundle.embedding_capacity, encoderCapacity: bundle.encoder_capacity)
    }

    /// Releases model handles. Arrival-order speaker state survives until reset.
    public func unload() throws {
        guard !busy else { throw GraniteError.invalidBundle("diarizer is busy") }
        graphs = nil
    }

    /// Pause model work while preserving frontend history, speaker cache and
    /// pending look-ahead. Callers must stop PCM delivery until prepare resumes.
    public func suspend() throws { try unload() }

    public func reset() throws {
        guard !busy else { throw GraniteError.invalidBundle("diarizer is busy") }
        frontend.reset(); cache.reset(); pending.removeAll(keepingCapacity: true)
        emittedFrames = 0; finished = false; failed = false
    }

    public func process(pcm: [Float]) async throws -> [NemotronDiarizationUpdate] {
        guard !busy, !finished, !failed else { throw GraniteError.invalidBundle("diarizer requires reset") }
        busy = true; defer { busy = false }
        do {
            try await loadGraphs()
            var result: [NemotronDiarizationUpdate] = []
            for first in stride(from: 0, to: pcm.count, by: 40960) {
                try Task.checkCancellation()
                let start = ProcessInfo.processInfo.systemUptime
                pending.append(contentsOf: try frontend.append(pcm[first..<min(pcm.count, first+40960)]))
                timing?("frontend", ProcessInfo.processInfo.systemUptime-start)
                result.append(contentsOf: try await drain(final: false))
            }
            return result
        } catch { failed = true; throw error }
    }

    public func finish() async throws -> [NemotronDiarizationUpdate] {
        guard !busy, !failed else { throw GraniteError.invalidBundle("diarizer requires reset") }
        if finished { return [] }
        busy = true; defer { busy = false }
        do {
            try await loadGraphs()
            let start = ProcessInfo.processInfo.systemUptime
            let mel = try frontend.append([], final: true)
            // Match the source's centered-first / uncentered-following window
            // extent before stacking; do not emit the ASR masked tail frame.
            let totalFrames = emittedFrames == 0 ? frontend.sampleCount/160
                : max(0, (frontend.sampleCount-256)/160+1)
            let remaining = max(0, totalFrames-emittedFrames)*128
            if pending.count > remaining { pending.removeLast(pending.count-remaining) }
            let valid = max(0, remaining-pending.count)
            guard valid <= mel.count else { throw GraniteError.invalidBundle("diarization frontend length") }
            pending.append(contentsOf: mel.prefix(valid))
            timing?("frontend", ProcessInfo.processInfo.systemUptime-start)
            let updates = try await drain(final: true)
            finished = true
            return updates
        } catch { failed = true; throw error }
    }

    private func drain(final: Bool) async throws -> [NemotronDiarizationUpdate] {
        guard let graphs else { throw GraniteError.missingOutput("Core ML diarization graphs") }
        var result: [NemotronDiarizationUpdate] = []
        let target = bundle.embedding_capacity*8
        while pending.count/128 >= target || (final && !pending.isEmpty) {
            try Task.checkCancellation()
            let melFrames = min(target, pending.count/128)
            let isLast = final && pending.count/128 <= target
            let newFrames = (melFrames+7)/8
            let chunkFrames = isLast ? newFrames : bundle.chunk_frames
            let cached = cache.cachedFrames
            var packed = [Float16](repeating: 0, count: 1024*bundle.embedding_capacity)
            for t in 0..<melFrames { for m in 0..<128 {
                packed[(t%8*128+m)*bundle.embedding_capacity+t/8] = Float16(pending[t*128+m])
            } }
            var start = ProcessInfo.processInfo.systemUptime
            let values = try await graphs.project(packed, positions: newFrames)
            timing?("embedding", ProcessInfo.processInfo.systemUptime-start)
            let input = cache.inputs + values
            start = ProcessInfo.processInfo.systemUptime
            let logits = try await graphs.evaluate(input)
            timing?("encoder", ProcessInfo.processInfo.systemUptime-start)
            start = ProcessInfo.processInfo.systemUptime
            try cache.update(input: input, logits: logits, chunkFrames: chunkFrames)
            timing?("cache", ProcessInfo.processInfo.systemUptime-start)
            let frames = isLast ? melFrames : chunkFrames*8
            let first = cached*8*8
            result.append(NemotronDiarizationUpdate(startFrame: emittedFrames,
                probabilities: logits[first..<first+frames*8].map { 1/(1+exp(-$0)) }))
            emittedFrames += frames
            pending.removeFirst(frames*128)
        }
        return result
    }

    /// Numerical fixture replay without altering the recording's cache state.
    func evaluateEmbeddings(_ input: [Float]) async throws -> [Float] {
        guard !busy else { throw GraniteError.invalidBundle("diarizer is busy") }
        busy = true; defer { busy = false }
        try await loadGraphs()
        return try await graphs!.evaluate(input)
    }
}

/// Immutable model handles use only public async prediction. Each serial
/// diarization request owns its arrays and returns copied Sendable values.
private final class CoreMLDiarizationGraphs: @unchecked Sendable {
    private let embedding: MLModel
    private let encoder: MLModel
    private let embeddingCapacity: Int
    private let encoderCapacity: Int

    init(embedding: MLModel, encoder: MLModel, embeddingCapacity: Int, encoderCapacity: Int) throws {
        self.embedding = embedding; self.encoder = encoder
        self.embeddingCapacity = embeddingCapacity; self.encoderCapacity = encoderCapacity
        try Self.validate(embedding, inputs: ["stacked": [1,1024,1,embeddingCapacity]],
            outputs: ["hidden": [1,512,1,embeddingCapacity]])
        try Self.validate(encoder, inputs: ["hidden": [1,512,1,encoderCapacity], "valid": [1,1,1,encoderCapacity]],
            outputs: ["logits": [1,8,8,encoderCapacity]])
    }

    func project(_ values: [Float16], positions: Int) async throws -> [Float] {
        guard (1...embeddingCapacity).contains(positions), values.count == 1024*embeddingCapacity else {
            throw GraniteError.invalidBundle("invalid diarization stacked features")
        }
        let array = try Self.array(values, shape: [1,1024,1,embeddingCapacity])
        let result = try await embedding.prediction(from: MLDictionaryFeatureProvider(dictionary: ["stacked": array]))
        guard let hidden = result.featureValue(for: "hidden")?.multiArrayValue else {
            throw GraniteError.missingOutput("diarization embedding")
        }
        return try Self.timeMajor(hidden, shape: [1,512,1,embeddingCapacity], positions: positions)
    }

    func evaluate(_ input: [Float]) async throws -> [Float] {
        let count = input.count/512, capacity = encoderCapacity
        guard input.count.isMultiple(of: 512), (1...capacity).contains(count), input.allSatisfy(\.isFinite) else {
            throw GraniteError.invalidBundle("invalid diarization embeddings")
        }
        var packed = [Float16](repeating: 0, count: 512*capacity)
        for t in 0..<count { for c in 0..<512 { packed[c*capacity+t] = Float16(input[t*512+c]) } }
        var mask = [Float16](repeating: 0, count: capacity)
        for t in 0..<count { mask[t] = 1 }
        let result = try await encoder.prediction(from: MLDictionaryFeatureProvider(dictionary: [
            "hidden": Self.array(packed, shape: [1,512,1,capacity]),
            "valid": Self.array(mask, shape: [1,1,1,capacity])]))
        guard let logits = result.featureValue(for: "logits")?.multiArrayValue else {
            throw GraniteError.missingOutput("diarization logits")
        }
        return try Self.timeMajor(logits, shape: [1,8,8,capacity], positions: count)
    }

    private static func validate(_ model: MLModel, inputs: [String: [Int]], outputs: [String: [Int]]) throws {
        for (features, expected) in [(model.modelDescription.inputDescriptionsByName, inputs),
                                     (model.modelDescription.outputDescriptionsByName, outputs)] {
            guard Set(features.keys) == Set(expected.keys) else {
                throw GraniteError.invalidBundle("unexpected Core ML diarization features")
            }
            for (name, shape) in expected {
                guard let constraint = features[name]?.multiArrayConstraint,
                      constraint.dataType == .float16, constraint.shape.map(\.intValue) == shape else {
                    throw GraniteError.invalidBundle("unexpected Core ML diarization shape/type for \(name)")
                }
            }
        }
    }

    private static func array(_ values: [Float16], shape: [Int]) throws -> MLMultiArray {
        let result = try MLMultiArray(shape: shape.map(NSNumber.init), dataType: .float16)
        let strides = result.strides.map(\.intValue)
        let pointer = result.dataPointer.assumingMemoryBound(to: Float16.self)
        var index = 0
        for n in 0..<shape[0] { for c in 0..<shape[1] { for h in 0..<shape[2] { for t in 0..<shape[3] {
            pointer[n*strides[0]+c*strides[1]+h*strides[2]+t*strides[3]] = values[index]
            index += 1
        } } } }
        return result
    }

    private static func timeMajor(_ array: MLMultiArray, shape: [Int], positions: Int) throws -> [Float] {
        guard array.dataType == .float16, array.shape.map(\.intValue) == shape else {
            throw GraniteError.invalidBundle("unexpected Core ML diarization output layout")
        }
        let strides = array.strides.map(\.intValue)
        let pointer = array.dataPointer.assumingMemoryBound(to: Float16.self)
        var result: [Float] = []; result.reserveCapacity(positions*shape[2]*shape[1])
        for t in 0..<positions { for subframe in 0..<shape[2] { for channel in 0..<shape[1] {
            result.append(Float(pointer[channel*strides[1]+subframe*strides[2]+t*strides[3]]))
        } } }
        guard result.allSatisfy(\.isFinite) else { throw GraniteError.nonfiniteOutput }
        return result
    }
}
