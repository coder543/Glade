import CoreML
import Foundation

/// Public Core ML runtime for the qualified 0.6B TDT encoder/predictor weights.
/// Stage boundaries bound loaded weights, without cutting attention context.
public actor CoreMLParakeetTDTTranscriber: STTBatchTranscribing {
    private struct Metadata: Decodable {
        let format, repository, revision, precision: String
        let frame_buckets, encoder_stage_boundaries: [Int]
        let encoder_stage_names: [String]
        let mel_bins, encoder_width, encoder_layers, decoder_width, decoder_layers: Int
        let vocabulary_size, blank_id, maximum_symbols_per_frame: Int
        let durations: [Int]
        let frame_seconds: Double
        let subsampling_valid_mask: Bool
        let relative_attention, encoder_output, frontend, decoder_storage: String
        let accurate_silu: Bool
        let graphs: [String]
        let vad: ParakeetUltraVADConfiguration?
    }
    private struct Policy: Decodable {
        let chunk_seconds: Double
        let encoder_concurrency, recording_batch_size: Int
        let encoder_loading, decoder, compute_units, prediction_api, specialization_strategy: String
    }
    private let directory: URL
    private let metadata: Metadata
    private let policy: Policy
    private let cpuOnly: Bool
    private let concurrency: Int
    private let features: ParakeetFeatures
    private var decoder: ParakeetCPUDecoder?
    private let progress: (@Sendable (GranitePreparationProgress) async -> Void)?
    private let timing: (@Sendable (String, Double) -> Void)?
    private var resident: [String: CoreMLTDTGraph] = [:]
    private var vadGraph: CoreMLTDTGraph?
    private var prepared = false
    private var busy = false
    private var unloadRequested = false

    public var maximumAudioSeconds: Double { Double(metadata.frame_buckets[0]*8-1)/100 }
    public var maximumChunkSeconds: Double { policy.chunk_seconds }
    public var recordingFixedChunks: Bool { metadata.vad == nil }
    public var recordingBatchSize: Int { policy.recording_batch_size }
    var hasLoadedCPUDecoder: Bool { decoder != nil }

    public init(directory: URL, cpuOnly: Bool = false, concurrency: Int = 1,
         preparationProgress: (@Sendable (GranitePreparationProgress) async -> Void)? = nil,
         stageTiming: (@Sendable (String, Double) -> Void)? = nil) throws {
        let metadata = try JSONDecoder().decode(Metadata.self,
            from: Data(contentsOf: directory.appendingPathComponent("metadata.json")))
        let expectedVocabulary = ["nvidia/parakeet-tdt-0.6b-v2": 1025, "moondream/parakeet-ultra": 8193]
        guard metadata.format == "parakeet-tdt-coreml-v1",
              expectedVocabulary[metadata.repository] == metadata.vocabulary_size,
              metadata.frame_buckets.count == 1, let capacity = metadata.frame_buckets.first,
              capacity > 0, capacity <= 4096, capacity % 32 == 0,
              metadata.mel_bins == 128, metadata.encoder_width == 1024, metadata.encoder_layers == 24,
              metadata.decoder_width == 640, metadata.decoder_layers == 2,
              metadata.blank_id == metadata.vocabulary_size-1, metadata.durations == [0,1,2,3,4],
              metadata.maximum_symbols_per_frame == 10, metadata.frame_seconds == 0.08,
              metadata.relative_attention == "full-fourier", metadata.accurate_silu,
              metadata.encoder_output == "encoded", metadata.frontend == "parakeet-128-mel-v1",
              metadata.decoder_storage == "float32",
              ["fp16", "w8a16"].contains(metadata.precision),
              metadata.encoder_stage_boundaries.first == 0, metadata.encoder_stage_boundaries.last == 24,
              metadata.encoder_stage_boundaries.count >= 2, metadata.encoder_stage_boundaries.count <= 25,
              metadata.encoder_stage_boundaries == Array(Set(metadata.encoder_stage_boundaries)).sorted(),
              metadata.encoder_stage_boundaries.allSatisfy({ (0...24).contains($0) }),
              metadata.encoder_stage_names == (0..<metadata.encoder_stage_boundaries.count-1).map({ "encoder_\($0)" }) else {
            throw GraniteError.invalidBundle("unsupported Parakeet TDT Core ML configuration")
        }
        try CoreMLBundleValidation.requireRevision(metadata.revision)
        if metadata.repository == "moondream/parakeet-ultra" {
            guard let vad = metadata.vad, capacity >= 384, metadata.subsampling_valid_mask else {
                throw GraniteError.invalidBundle("Ultra Core ML requires its native speech head")
            }
            try vad.validate()
        } else if metadata.vad != nil {
            throw GraniteError.invalidBundle("unexpected native speech head")
        }
        try CoreMLBundleValidation.requireGraphs(metadata.graphs, names: ["subsampling"] + metadata.encoder_stage_names + (metadata.vad == nil ? [] : ["vad"]))
        let policy = try JSONDecoder().decode(Policy.self,
            from: Data(contentsOf: directory.appendingPathComponent("runtime.json")))
        guard policy.chunk_seconds.isFinite, policy.chunk_seconds >= 1,
              policy.chunk_seconds <= Double(capacity*8-1)/100,
              (1...4).contains(policy.encoder_concurrency), (1...4).contains(concurrency),
              (1...8).contains(policy.recording_batch_size), policy.decoder == "cpu",
              policy.compute_units == "cpuAndNeuralEngine", policy.prediction_api == "async",
              ["default", "fastPrediction"].contains(policy.specialization_strategy),
              ["resident", "one_stage_at_a_time"].contains(policy.encoder_loading) else {
            throw GraniteError.invalidBundle("unsupported Parakeet Core ML scheduling")
        }
        for name in ["subsampling"] + metadata.encoder_stage_names + (metadata.vad == nil ? [] : ["vad"]) {
            guard FileManager.default.fileExists(atPath: directory.appendingPathComponent(name+".mlmodelc").path) else {
                throw GraniteError.invalidBundle("missing compiled Core ML graph \(name)")
            }
        }
        self.directory = directory; self.metadata = metadata; self.policy = policy
        self.cpuOnly = cpuOnly; self.concurrency = concurrency
        progress = preparationProgress; timing = stageTiming
        features = try ParakeetFeatures(directory: directory, melBins: metadata.mel_bins)
        let decoder = try ParakeetCPUDecoder(directory: directory, layerCount: metadata.decoder_layers)
        guard decoder.vocabularySize == metadata.vocabulary_size, decoder.blankID == metadata.blank_id else {
            throw GraniteError.invalidBundle("Parakeet decoder vocabulary does not match metadata")
        }
        self.decoder = decoder
    }

    public func prepare() async throws {
        guard !busy else { throw GraniteError.invalidBundle("Parakeet is already processing") }
        busy = true; defer { finishOperation() }
        try await prepareGraphs()
    }

    private func prepareGraphs() async throws {
        guard !prepared else { return }
        if decoder == nil {
            let loaded = try ParakeetCPUDecoder(directory: directory, layerCount: metadata.decoder_layers)
            guard loaded.vocabularySize == metadata.vocabulary_size, loaded.blankID == metadata.blank_id else {
                throw GraniteError.invalidBundle("Parakeet decoder vocabulary does not match metadata")
            }
            decoder = loaded
        }
        let names = ["subsampling"] + metadata.encoder_stage_names + (metadata.vad == nil ? [] : ["vad"])
        for (index, name) in names.enumerated() {
            try Task.checkCancellation()
            await progress?(.init(asset: name, completedAssets: index, totalAssets: names.count,
                functionCount: 1, phase: .starting, seconds: 0))
            try Task.checkCancellation()
            let start = ProcessInfo.processInfo.systemUptime
            let graph = try load(name)
            if name == "vad" { vadGraph = graph }
            else if policy.encoder_loading == "resident" { resident[name] = graph }
            await progress?(.init(asset: name, completedAssets: index+1, totalAssets: names.count,
                functionCount: 1, phase: .ready, seconds: ProcessInfo.processInfo.systemUptime-start))
        }
        try Task.checkCancellation()
        prepared = true
    }

    public func makeRecordingChunker(maximumSeconds: Double) async throws -> (any STTModelChunking)? {
        guard metadata.vad != nil else { return nil }
        try await prepare()
        guard let vadGraph else { throw GraniteError.missingOutput("Ultra Core ML speech head") }
        return try CoreMLParakeetUltraChunker(directory: directory, capacity: metadata.frame_buckets[0],
            graph: vadGraph, maximumSeconds: min(maximumSeconds, maximumChunkSeconds))
    }

    /// An active request completes or cancels before retained handles are freed.
    public func unload() {
        if busy { unloadRequested = true; return }
        resident.removeAll(); vadGraph = nil; decoder = nil; prepared = false
    }

    /// TDT predictor state is private to each chunk; no recording state remains.
    public func reset() throws {
        guard !busy else { throw GraniteError.invalidBundle("cannot reset active Parakeet transcription") }
    }

    private func finishOperation() {
        busy = false
        if unloadRequested {
            resident.removeAll(); vadGraph = nil; decoder = nil; prepared = false; unloadRequested = false
        }
    }

    public func transcribe(pcm: [Float]) async throws -> GraniteTranscript {
        try await transcribeBatch(pcm: [pcm])[0]
    }

    public func transcribeBatch(pcm: [[Float]]) async throws -> [GraniteTranscript] {
        guard !busy, !pcm.isEmpty, pcm.count <= recordingBatchSize,
              pcm.allSatisfy({ !$0.isEmpty && $0.count <= Int(maximumAudioSeconds*16000) }) else {
            throw GraniteError.invalidBundle("invalid or overlapping Core ML TDT batch")
        }
        busy = true; defer { finishOperation() }
        try await prepareGraphs()
        let capacity = metadata.frame_buckets[0]
        let frontendStart = ProcessInfo.processInfo.systemUptime
        let mels = try pcm.map(features.extract)
        let valid = pcm.map { ($0.count/160+7)/8 }
        timing?("frontend", ProcessInfo.processInfo.systemUptime-frontendStart)
        // Empty frontend results retain their batch indices and bypass graphs.
        let active = mels.indices.filter { !mels[$0].isEmpty }
        var hidden = [[Float]](repeating: [], count: pcm.count)
        if !active.isEmpty {
            let graph = try graph("subsampling")
            let masksUseValidMel = metadata.subsampling_valid_mask
            let melBins = metadata.mel_bins
            let results = try await ordered(active) { index in
                try await graph.subsample(mel: mels[index], validMelFrames: masksUseValidMel ? pcm[index].count/160 : mels[index].count/melBins,
                    melBins: melBins, capacity: capacity)
            }
            for (index, result) in results { hidden[index] = result }
        }
        for name in metadata.encoder_stage_names where !active.isEmpty {
            // Only this graph and a bounded batch of activations are retained.
            let graph = try graph(name)
            let inputs = hidden
            let results = try await ordered(active) { index in
                try await graph.encode(hidden: inputs[index], valid: valid[index], capacity: capacity)
            }
            for (index, result) in results { hidden[index] = result }
        }
        let decoderStart = ProcessInfo.processInfo.systemUptime
        guard let decoder else { throw GraniteError.invalidBundle("Parakeet decoder is unloaded") }
        var transcripts: [GraniteTranscript] = []
        for index in pcm.indices {
            if hidden[index].isEmpty {
                transcripts.append(GraniteTranscript(text: "", tokenIDs: [], audioSeconds: Double(pcm[index].count)/16000))
            } else {
                let result = try decoder.decode(encoded: hidden[index], frames: valid[index], capacity: capacity)
                transcripts.append(try decoder.transcript(result, sampleCount: pcm[index].count))
            }
        }
        timing?("decoder", ProcessInfo.processInfo.systemUptime-decoderStart)
        return transcripts
    }

    private func ordered(_ indices: [Int], operation: @escaping @Sendable (Int) async throws -> [Float]) async throws -> [(Int, [Float])] {
        try await withThrowingTaskGroup(of: (Int, [Float]).self) { group in
            var next = 0
            for _ in 0..<min(concurrency, indices.count) {
                let index = indices[next]; next += 1
                group.addTask { (index, try await operation(index)) }
            }
            var output: [(Int, [Float])] = []
            while let result = try await group.next() {
                output.append(result)
                if next < indices.count {
                    let index = indices[next]; next += 1
                    group.addTask { (index, try await operation(index)) }
                }
            }
            return output.sorted { $0.0 < $1.0 }
        }
    }

    private func graph(_ name: String) throws -> CoreMLTDTGraph {
        try Task.checkCancellation()
        if let graph = resident[name] { return graph }
        let start = ProcessInfo.processInfo.systemUptime
        defer { timing?("load_"+name, ProcessInfo.processInfo.systemUptime-start) }
        return try load(name)
    }

    private func load(_ name: String) throws -> CoreMLTDTGraph {
        let configuration = MLModelConfiguration()
        configuration.computeUnits = cpuOnly ? .cpuOnly : .cpuAndNeuralEngine
        configuration.optimizationHints.specializationStrategy = policy.specialization_strategy == "default" ? .default : .fastPrediction
        let model = try autoreleasepool {
            try MLModel(contentsOf: directory.appendingPathComponent(name+".mlmodelc"), configuration: configuration)
        }
        let capacity = metadata.frame_buckets[0]
        let inputShapes: [String: [Int]], outputName: String, outputShape: [Int]
        if name == "subsampling" {
            inputShapes = ["mel": [1,1,128,capacity*8], "mask1": [1,1,capacity*4,1],
                "mask2": [1,1,capacity*2,1], "mask3": [1,1,capacity,1]]
            outputName = "hidden"; outputShape = [1,1024,1,capacity]
        } else if name == "vad", metadata.vad != nil {
            inputShapes = ["mel": [1,1,128,capacity*8], "mask1": [1,1,capacity*4,1],
                "mask2": [1,1,capacity*2,1], "mask3": [1,1,capacity,1], "valid": [1,1,1,capacity]]
            outputName = "probabilities"; outputShape = [1,1,1,capacity]
        } else if let index = metadata.encoder_stage_names.firstIndex(of: name) {
            inputShapes = ["hidden": [1,1024,1,capacity], "valid": [1,1,1,capacity]]
            outputName = "encoded"
            outputShape = [1,index == metadata.encoder_stage_names.count-1 ? 640 : 1024,1,capacity]
        } else { throw GraniteError.invalidBundle("unknown Parakeet Core ML graph") }
        return try CoreMLTDTGraph(name: name, model: model, inputShapes: inputShapes,
            outputName: outputName, outputShape: outputShape, timing: timing)
    }
}

/// Async prediction shares an immutable MLModel. Each request privately owns
/// its provider/arrays and copies outputs before leaving the task boundary.
final class CoreMLTDTGraph: @unchecked Sendable {
    private let name: String
    private let model: MLModel
    private let inputShapes: [String: [Int]]
    private let outputName: String
    private let outputShape: [Int]
    private let timing: (@Sendable (String, Double) -> Void)?

    init(name: String, model: MLModel, inputShapes: [String: [Int]], outputName: String,
         outputShape: [Int], timing: (@Sendable (String, Double) -> Void)?) throws {
        for (features, expected) in [(model.modelDescription.inputDescriptionsByName,inputShapes),
                                     (model.modelDescription.outputDescriptionsByName,[outputName: outputShape])] {
            guard Set(features.keys) == Set(expected.keys) else { throw GraniteError.invalidBundle("unexpected Parakeet Core ML features") }
            for (key,shape) in expected {
                guard let constraint = features[key]?.multiArrayConstraint,
                      constraint.dataType == .float16, constraint.shape.map(\.intValue) == shape else {
                    throw GraniteError.invalidBundle("unexpected Parakeet Core ML graph shape/type")
                }
            }
        }
        self.name = name; self.model = model; self.inputShapes = inputShapes
        self.outputName = outputName; self.outputShape = outputShape; self.timing = timing
    }

    func subsample(mel: [Float], validMelFrames: Int, melBins: Int, capacity: Int) async throws -> [Float] {
        let inputs = try Self.subsamplingInputs(mel: mel, validMelFrames: validMelFrames, melBins: melBins, capacity: capacity)
        return try await run(inputs, output: "hidden")
    }

    func speechProbabilities(mel: [Float], validMelFrames: Int, physicalFrames: Int, capacity: Int) async throws -> [Float] {
        var inputs = try Self.subsamplingInputs(mel: mel, validMelFrames: validMelFrames, melBins: 128, capacity: capacity)
        inputs["valid"] = try Self.array((0..<capacity).map { $0 < physicalFrames ? 1 : 0 }, shape: [1,1,1,capacity])
        return try await run(inputs, output: "probabilities")
    }

    private static func subsamplingInputs(mel: [Float], validMelFrames: Int, melBins: Int, capacity: Int) throws -> [String: MLMultiArray] {
        let physical = mel.count/melBins
        guard mel.count % melBins == 0, physical <= capacity*8, validMelFrames >= 0 else { throw GraniteError.inputTooLong }
        let array = try MLMultiArray(shape: [1,1,NSNumber(value: melBins),NSNumber(value: capacity*8)], dataType: .float16)
        let p = array.dataPointer.assumingMemoryBound(to: Float16.self), strides = array.strides.map(\.intValue)
        for channel in 0..<melBins { for time in 0..<capacity*8 {
            p[channel*strides[2]+time*strides[3]] = time < physical ? Float16(mel[time*melBins+channel]) : 0
        } }
        var inputs = ["mel": array]
        for (index, divisor) in [2,4,8].enumerated() {
            let count = (validMelFrames+divisor-1)/divisor, length = capacity*8/divisor
            inputs["mask\(index+1)"] = try Self.array((0..<length).map { $0 < count ? 1 : 0 }, shape: [1,1,length,1])
        }
        return inputs
    }

    func encode(hidden: [Float], valid: Int, capacity: Int) async throws -> [Float] {
        guard hidden.count == 1024*capacity else { throw GraniteError.invalidBundle("unexpected TDT stage input") }
        return try await run(["hidden": Self.array(hidden, shape: [1,1024,1,capacity]),
            "valid": Self.array((0..<capacity).map { $0 < valid ? 1 : 0 }, shape: [1,1,1,capacity])], output: "encoded")
    }

    private func run(_ inputs: [String: MLMultiArray], output outputName: String) async throws -> [Float] {
        try Task.checkCancellation()
        guard outputName == self.outputName, Set(inputs.keys) == Set(inputShapes.keys), inputs.allSatisfy({
            $0.value.dataType == .float16 && $0.value.shape.map(\.intValue) == inputShapes[$0.key]
        }) else { throw GraniteError.invalidBundle("unexpected Parakeet Core ML input layout") }
        let provider = try MLDictionaryFeatureProvider(dictionary: inputs)
        let start = ProcessInfo.processInfo.systemUptime
        defer { timing?(name, ProcessInfo.processInfo.systemUptime-start) }
        let result = try await model.prediction(from: provider)
        guard let value = result.featureValue(for: outputName)?.multiArrayValue,
              value.dataType == .float16, value.shape.map(\.intValue) == outputShape,
              result.featureNames == Set([outputName]) else {
            throw GraniteError.missingOutput("Core ML TDT hidden")
        }
        let shape = value.shape.map(\.intValue), strides = value.strides.map(\.intValue)
        let p = value.dataPointer.assumingMemoryBound(to: Float16.self)
        var output: [Float] = []; output.reserveCapacity(value.count)
        for n in 0..<shape[0] { for c in 0..<shape[1] { for h in 0..<shape[2] { for t in 0..<shape[3] {
            output.append(Float(p[n*strides[0]+c*strides[1]+h*strides[2]+t*strides[3]]))
        } } } }
        guard output.allSatisfy(\.isFinite) else { throw GraniteError.nonfiniteOutput }
        return output
    }

    private static func array(_ values: [Float], shape: [Int]) throws -> MLMultiArray {
        guard values.count == shape.reduce(1, *) else { throw GraniteError.invalidBundle("invalid TDT array size") }
        let result = try MLMultiArray(shape: shape.map(NSNumber.init), dataType: .float16)
        let p = result.dataPointer.assumingMemoryBound(to: Float16.self), strides = result.strides.map(\.intValue)
        var index = 0
        for n in 0..<shape[0] { for c in 0..<shape[1] { for h in 0..<shape[2] { for t in 0..<shape[3] {
            p[n*strides[0]+c*strides[1]+h*strides[2]+t*strides[3]] = Float16(values[index]); index += 1
        } } } }
        return result
    }
}
