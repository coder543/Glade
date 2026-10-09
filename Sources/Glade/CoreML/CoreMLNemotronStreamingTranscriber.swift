import CoreML
import Foundation

/// Public Core ML backend for the qualified English 1.12-s tier.
/// All streaming caches persist across updates; graph cuts only bound weights.
public actor CoreMLNemotronStreamingTranscriber {
    private struct Metadata: Decodable {
        let format, repository, revision, precision, decoder_backend: String
        let chunk_milliseconds, query_positions, history_positions, cache_history_positions: Int
        let first_mel_frames, subsequent_mel_frames, encoder_width, encoder_layers: Int
        let decoder_hidden_size, decoder_layers, blank_id, vocabulary_size, maximum_symbols_per_frame: Int
        let decoder_joint_batch_size: Int
        let encoder_stage_boundaries: [Int]
        let encoder_stage_names: [String]
        let subsampling_cache_layout: String
        let relative_attention: String
        let accurate_silu: Bool
        let supported_locales, graphs: [String]
    }
    private struct Policy: Decodable {
        let encoder_loading, decoder, compute_units, prediction_api, specialization_strategy: String
        let decoder_joint_batch_size, streaming_cadence_milliseconds: Int
    }
    private let directory: URL
    private let metadata: Metadata
    private let policy: Policy
    private let cpuOnly: Bool
    private var features: NemotronFeatures
    private var decoder: NemotronCPUDecoder?
    private let vocabulary: [[UInt8]]
    private let wordTimingPolicy: STTWordTimingPolicy
    private let progress: (@Sendable (GranitePreparationProgress) async -> Void)?
    private let timing: (@Sendable (String, Double) -> Void)?
    private var resident: [String: CoreMLStreamingGraph] = [:]
    private var prepared = false
    private var keys: [CoreMLStreamingTensor] = []
    private var values: [CoreMLStreamingTensor] = []
    private var convolutions: [CoreMLStreamingTensor] = []
    private var subsampling: [CoreMLStreamingTensor] = []
    private var pendingMel: [Float] = []
    private var updates = 0
    private var positionsProcessed = 0
    private var ended = false
    private var failed = false
    private var busy = false

    public var updateIntervalSeconds: Double { Double(metadata.chunk_milliseconds)/1000 }
    var hasLoadedCPUDecoder: Bool { decoder != nil }

    public init(directory: URL, cpuOnly: Bool = false,
         wordTimings: STTWordTimingPolicy = .notRequested,
         stageTiming: (@Sendable (String, Double) -> Void)? = nil,
         preparationProgress: (@Sendable (GranitePreparationProgress) async -> Void)? = nil) throws {
        let metadata = try JSONDecoder().decode(Metadata.self,
            from: Data(contentsOf: directory.appendingPathComponent("metadata.json")))
        guard metadata.format == "nemotron-rnnt-streaming-coreml-v1",
              metadata.repository == "nvidia/nemotron-speech-streaming-en-0.6b",
              ["fp16", "w8a16"].contains(metadata.precision), metadata.decoder_backend == "cpu",
              metadata.chunk_milliseconds == 1120, metadata.query_positions == 14,
              metadata.history_positions == 70, metadata.cache_history_positions == 70,
              metadata.first_mel_frames == 105, metadata.subsequent_mel_frames == 112,
              metadata.encoder_width == 1024, metadata.encoder_layers == 24,
              metadata.decoder_hidden_size == 640, metadata.decoder_layers == 2,
              metadata.blank_id == 1024, metadata.vocabulary_size == 1025,
              metadata.maximum_symbols_per_frame == 10, (1...14).contains(metadata.decoder_joint_batch_size),
              metadata.subsampling_cache_layout == "frequency-last", metadata.relative_attention == "full-fourier",
              metadata.accurate_silu, metadata.supported_locales == ["en"],
              metadata.encoder_stage_boundaries.first == 0, metadata.encoder_stage_boundaries.last == 24,
              metadata.encoder_stage_boundaries.count >= 2, metadata.encoder_stage_boundaries.count <= 25,
              metadata.encoder_stage_boundaries == Array(Set(metadata.encoder_stage_boundaries)).sorted(),
              metadata.encoder_stage_boundaries.allSatisfy({ (0...24).contains($0) }),
              metadata.encoder_stage_names == (0..<metadata.encoder_stage_boundaries.count-1).map({ "encoder_\($0)" }) else {
            throw GraniteError.invalidBundle("unsupported Core ML English Nemotron streaming contract")
        }
        try CoreMLBundleValidation.requireRevision(metadata.revision)
        try CoreMLBundleValidation.requireGraphs(metadata.graphs,
            names: ["subsampling_first", "subsampling_subsequent"] + metadata.encoder_stage_names)
        guard wordTimings != .highQuality else { throw GraniteError.invalidBundle("streaming does not support forced alignment") }
        let policy = try JSONDecoder().decode(Policy.self,
            from: Data(contentsOf: directory.appendingPathComponent("runtime.json")))
        guard ["resident", "one_stage_at_a_time"].contains(policy.encoder_loading),
              policy.decoder == "cpu", policy.compute_units == "cpuAndNeuralEngine", policy.prediction_api == "async",
              ["default", "fastPrediction"].contains(policy.specialization_strategy),
              policy.decoder_joint_batch_size == metadata.decoder_joint_batch_size,
              policy.streaming_cadence_milliseconds == metadata.chunk_milliseconds else {
            throw GraniteError.invalidBundle("unsupported Core ML streaming scheduling")
        }
        for name in ["subsampling_first", "subsampling_subsequent"] + metadata.encoder_stage_names {
            guard FileManager.default.fileExists(atPath: directory.appendingPathComponent(name+".mlmodelc").path) else {
                throw GraniteError.invalidBundle("missing compiled Core ML graph \(name)")
            }
        }
        self.directory = directory; self.metadata = metadata; self.policy = policy; self.cpuOnly = cpuOnly
        wordTimingPolicy = wordTimings
        let pieces = try JSONDecoder().decode([String].self,
            from: Data(contentsOf: directory.appendingPathComponent("vocabulary.json")))
        guard pieces.count == metadata.vocabulary_size else { throw GraniteError.invalidBundle("invalid Nemotron vocabulary") }
        vocabulary = pieces.map { Array($0.replacingOccurrences(of: "▁", with: " ").utf8) }
        timing = stageTiming; progress = preparationProgress
        features = try NemotronFeatures(directory: directory)
        decoder = try NemotronCPUDecoder(directory: directory, blank: metadata.blank_id,
            vocabularySize: metadata.vocabulary_size, maximumSymbols: metadata.maximum_symbols_per_frame,
            jointBatchSize: metadata.decoder_joint_batch_size)
    }

    public func prepare() async throws {
        guard !busy else { throw GraniteError.invalidBundle("streaming ASR is busy") }
        busy = true; defer { busy = false }
        try await prepareGraphs()
    }

    private func prepareGraphs() async throws {
        guard !prepared else { return }
        try prepareDecoder()
        let names = ["subsampling_first", "subsampling_subsequent"] + metadata.encoder_stage_names
        for (index, name) in names.enumerated() {
            try Task.checkCancellation()
            await progress?(.init(asset: name, completedAssets: index, totalAssets: names.count,
                functionCount: 1, phase: .starting, seconds: 0))
            try Task.checkCancellation()
            let start = ProcessInfo.processInfo.systemUptime
            let graph = try load(name)
            if name.hasPrefix("subsampling") || policy.encoder_loading == "resident" { resident[name] = graph }
            await progress?(.init(asset: name, completedAssets: index+1, totalAssets: names.count,
                functionCount: 1, phase: .ready, seconds: ProcessInfo.processInfo.systemUptime-start))
        }
        try Task.checkCancellation()
        if keys.isEmpty { try resetState() }
        prepared = true
    }

    private func load(_ name: String) throws -> CoreMLStreamingGraph {
        let start = ProcessInfo.processInfo.systemUptime
        defer { timing?("load_"+name, ProcessInfo.processInfo.systemUptime-start) }
        let configuration = MLModelConfiguration()
        configuration.computeUnits = cpuOnly ? .cpuOnly : .cpuAndNeuralEngine
        configuration.optimizationHints.specializationStrategy = policy.specialization_strategy == "default" ? .default : .fastPrediction
        let model = try autoreleasepool {
            try MLModel(contentsOf: directory.appendingPathComponent(name+".mlmodelc"), configuration: configuration)
        }
        let inputShapes: [String: [Int]], outputShapes: [String: [Int]]
        if name == "subsampling_first" || name == "subsampling_subsequent" {
            let frames = name == "subsampling_first" ? 105 : 112
            inputShapes = ["mel": [1,1,128,frames], "cache0": [1,1,1,131],
                "cache1": [1,256,1,68], "cache2": [1,256,1,36]]
            outputShapes = ["hidden": [1,1024,1,14], "next0": [1,1,1,131],
                "next1": [1,256,1,68], "next2": [1,256,1,36]]
        } else if let index = metadata.encoder_stage_names.firstIndex(of: name) {
            let layers = metadata.encoder_stage_boundaries[index+1]-metadata.encoder_stage_boundaries[index]
            inputShapes = ["hidden": [1,1024,1,14], "keys": [layers,1024,1,70],
                "values": [layers,1024,1,70], "convolutions": [layers,1024,1,8], "mask": [1,84,1,1]]
            outputShapes = ["encoded": [1,index == metadata.encoder_stage_names.count-1 ? 640 : 1024,1,14],
                "next_keys": [layers,1024,1,70], "next_values": [layers,1024,1,70],
                "next_convolutions": [layers,1024,1,8]]
        } else { throw GraniteError.invalidBundle("unknown Core ML streaming graph \(name)") }
        return try CoreMLStreamingGraph(name: name, model: model, inputShapes: inputShapes,
            outputShapes: outputShapes, timing: timing)
    }

    private func graph(_ name: String) throws -> CoreMLStreamingGraph {
        try Task.checkCancellation()
        if let graph = resident[name] { return graph }
        return try load(name)
    }

    public func reset() throws {
        guard !busy else { throw GraniteError.invalidBundle("cannot reset active streaming ASR") }
        try resetState()
    }

    private func resetState() throws {
        try prepareDecoder()
        let counts = zip(metadata.encoder_stage_boundaries, metadata.encoder_stage_boundaries.dropFirst()).map { $0.1-$0.0 }
        let nextKeys = try counts.map { try CoreMLStreamingTensor.zeros(shape: [$0,1024,1,70]) }
        let nextValues = try counts.map { try CoreMLStreamingTensor.zeros(shape: [$0,1024,1,70]) }
        let nextConvolutions = try counts.map { try CoreMLStreamingTensor.zeros(shape: [$0,1024,1,8]) }
        let nextSubsampling = try [[1,1,1,131],[1,256,1,68],[1,256,1,36]].map {
            try CoreMLStreamingTensor.zeros(shape: $0)
        }
        features.reset(); decoder?.reset(); pendingMel.removeAll(keepingCapacity: true)
        updates = 0; positionsProcessed = 0; ended = false; failed = false
        keys = nextKeys; values = nextValues; convolutions = nextConvolutions; subsampling = nextSubsampling
    }

    public func unload() throws {
        guard !busy else { throw GraniteError.invalidBundle("cannot unload active streaming ASR") }
        resident.removeAll(); prepared = false
        keys.removeAll(); values.removeAll(); convolutions.removeAll(); subsampling.removeAll()
        pendingMel.removeAll(); features.reset(); decoder = nil
        updates = 0; positionsProcessed = 0; ended = false; failed = false
    }

    /// Releases Core ML handles without restarting the recording. Host-owned
    /// FP16 caches, frontend history and predictor state survive. The CPU
    /// decoder's immutable weights remain resident until a full unload.
    /// Callers must stop delivering PCM while suspended; prepare resumes loading.
    public func suspend() throws {
        guard !busy else { throw GraniteError.invalidBundle("cannot suspend active streaming ASR") }
        let nextKeys = try keys.map { try $0.detached() }
        let nextValues = try values.map { try $0.detached() }
        let nextConvolutions = try convolutions.map { try $0.detached() }
        let nextSubsampling = try subsampling.map { try $0.detached() }
        keys = nextKeys; values = nextValues; convolutions = nextConvolutions; subsampling = nextSubsampling
        resident.removeAll(); prepared = false
    }

    public func process(pcm: [Float]) async throws -> NemotronStreamingUpdate {
        guard !busy, !ended, !failed else { throw GraniteError.invalidBundle("stream is busy, finished or failed; reset before reuse") }
        guard pcm.allSatisfy(\.isFinite) else { throw GraniteError.nonfiniteOutput }
        busy = true; defer { busy = false }
        do {
            try await prepareGraphs()
            for first in stride(from: 0, to: pcm.count, by: 17920) {
                try Task.checkCancellation()
                let start = ProcessInfo.processInfo.systemUptime
                pendingMel.append(contentsOf: try features.append(pcm[first..<min(first+17920,pcm.count)]))
                timing?("features", ProcessInfo.processInfo.systemUptime-start)
                try await drain(final: false)
            }
        } catch { failed = true; throw error }
        return snapshot()
    }

    public func finish() async throws -> NemotronStreamingUpdate {
        guard !busy, !failed else { throw GraniteError.invalidBundle("stream is busy or failed; reset before reuse") }
        busy = true; defer { busy = false }
        if ended { return snapshot() }
        do {
            try await prepareGraphs()
            pendingMel.append(contentsOf: try features.append([], final: true))
            try await drain(final: true); ended = true
        } catch { failed = true; throw error }
        return snapshot()
    }

    private func snapshot() -> NemotronStreamingUpdate {
        let ids = decoder?.tokenIDs ?? [], frames = decoder?.tokenFrames ?? []
        return NemotronStreamingUpdate(text: decoder?.text ?? "", tokenIDs: ids, tokenFrames: frames,
            samplesReceived: features.sampleCount, encoderUpdates: updates,
            wordTimings: wordTimings(ids: ids, frames: frames))
    }

    private func prepareDecoder() throws {
        if decoder == nil {
            decoder = try NemotronCPUDecoder(directory: directory, blank: metadata.blank_id,
                vocabularySize: metadata.vocabulary_size, maximumSymbols: metadata.maximum_symbols_per_frame,
                jointBatchSize: metadata.decoder_joint_batch_size)
        }
    }

    private func wordTimings(ids: [Int], frames: [Int]) -> [STTWordTiming]? {
        guard wordTimingPolicy != .notRequested, ids.allSatisfy({ vocabulary.indices.contains($0) }),
              let tokens = try? STTWordAlignment.tokens(ids: ids, starts: frames, ends: frames.map { $0+1 },
                frameSeconds: 0.08, audioSeconds: Double(features.sampleCount)/16000) else { return nil }
        return try? STTWordAlignment.words(pieces: ids.map { vocabulary[$0] }, timings: tokens)
    }

    private func drain(final: Bool) async throws {
        while pendingMel.count >= (positionsProcessed == 0 ? 105 : 112)*128 || (final && !pendingMel.isEmpty) {
            try Task.checkCancellation()
            let frames = positionsProcessed == 0 ? 105 : 112
            let count = min(frames*128,pendingMel.count)
            var mel = [Float16](repeating: 0,count: frames*128)
            for time in 0..<(count/128) { for channel in 0..<128 { mel[channel*frames+time] = Float16(pendingMel[time*128+channel]) } }
            pendingMel.removeFirst(count)
            let prefix = try graph(positionsProcessed == 0 ? "subsampling_first" : "subsampling_subsequent")
            let subsamplingOutput = try await prefix.run(inputs: ["mel": CoreMLStreamingTensor(values: mel, shape: [1,1,128,frames]), "cache0": subsampling[0],
                "cache1": subsampling[1], "cache2": subsampling[2]])
            guard var hidden = subsamplingOutput["hidden"], let next0 = subsamplingOutput["next0"],
                  let next1 = subsamplingOutput["next1"], let next2 = subsamplingOutput["next2"] else {
                throw GraniteError.missingOutput("streaming subsampling state")
            }
            subsampling = [next0,next1,next2]
            var mask = [Float16](repeating: 0,count: 84)
            for index in 0..<(70-min(70,positionsProcessed)) { mask[index] = -40000 }
            let maskTensor = try CoreMLStreamingTensor(values: mask, shape: [1,84,1,1])
            let encoderStart = ProcessInfo.processInfo.systemUptime
            for (index,name) in metadata.encoder_stage_names.enumerated() {
                let stage = try graph(name)
                let output = try await stage.run(inputs: ["hidden": hidden,"keys": keys[index],
                    "values": values[index],"convolutions": convolutions[index],"mask": maskTensor])
                guard let encoded = output["encoded"], let nextKeys = output["next_keys"],
                      let nextValues = output["next_values"], let nextConvolutions = output["next_convolutions"] else {
                    throw GraniteError.missingOutput("streaming encoder cache")
                }
                hidden = encoded; keys[index] = nextKeys; values[index] = nextValues; convolutions[index] = nextConvolutions
            }
            timing?("encoder", ProcessInfo.processInfo.systemUptime-encoderStart)
            let decodeStart = ProcessInfo.processInfo.systemUptime
            guard decoder != nil else { throw GraniteError.invalidBundle("streaming decoder is unloaded") }
            try decoder?.decode(hidden.floats(expectedShape: [1,640,1,14]), frames: 14)
            timing?("decoder", ProcessInfo.processInfo.systemUptime-decodeStart)
            updates += 1; positionsProcessed += 14
        }
    }

}

/// The backing array is private and immutable after construction. Retaining a
/// tensor retains its Core ML output storage, including its actual strides.
/// Requests only read tensors; no output backing is reused for a new write.
private final class CoreMLStreamingTensor: @unchecked Sendable {
    private let array: MLMultiArray
    let shape: [Int]
    let strides: [Int]
    private let contiguous: Bool

    private init(array: MLMultiArray, expectedShape: [Int], validateFinite: Bool) throws {
        let shape = array.shape.map(\.intValue), strides = array.strides.map(\.intValue)
        guard array.dataType == .float16, shape.count == 4, shape == expectedShape,
              shape.allSatisfy({ $0 > 0 }), strides.count == 4, strides.allSatisfy({ $0 >= 0 }),
              shape.reduce(1,*) == array.count else {
            throw GraniteError.invalidBundle("unexpected Core ML streaming FP16 tensor layout")
        }
        // Check that the largest logical offset is representable before any
        // pointer access. Singleton/broadcast dimensions may have zero stride.
        var span = 0
        for axis in shape.indices {
            let (extent, multiplyOverflow) = (shape[axis]-1).multipliedReportingOverflow(by: strides[axis])
            let (next, addOverflow) = span.addingReportingOverflow(extent)
            guard !multiplyOverflow, !addOverflow, next < Int.max else {
                throw GraniteError.invalidBundle("invalid Core ML streaming strides")
            }
            span = next
        }
        self.array = array; self.shape = shape; self.strides = strides
        var expectedStride = 1, contiguous = true
        for axis in shape.indices.reversed() {
            if shape[axis] > 1 && strides[axis] != expectedStride { contiguous = false }
            expectedStride *= shape[axis]
        }
        self.contiguous = contiguous
        if validateFinite { try checkFinite() }
    }

    convenience init(output: MLMultiArray, expectedShape: [Int]) throws {
        try self.init(array: output, expectedShape: expectedShape, validateFinite: true)
    }

    convenience init(values: [Float16], shape: [Int]) throws {
        guard shape.count == 4, shape.allSatisfy({ $0 > 0 }), shape.reduce(1,*) == values.count else {
            throw GraniteError.invalidBundle("invalid Core ML streaming input tensor")
        }
        guard values.allSatisfy(\.isFinite) else { throw GraniteError.nonfiniteOutput }
        let array = try MLMultiArray(shape: shape.map(NSNumber.init), dataType: .float16)
        try self.init(array: array, expectedShape: shape, validateFinite: false)
        let pointer = array.dataPointer.assumingMemoryBound(to: Float16.self)
        if contiguous {
            values.withUnsafeBufferPointer { pointer.update(from: $0.baseAddress!,count: values.count) }
        } else {
            var index = 0
            visitOffsets { offset in pointer[offset] = values[index]; index += 1 }
        }
    }

    static func zeros(shape: [Int]) throws -> CoreMLStreamingTensor {
        let array = try MLMultiArray(shape: shape.map(NSNumber.init), dataType: .float16)
        let tensor = try CoreMLStreamingTensor(array: array, expectedShape: shape, validateFinite: false)
        let pointer = array.dataPointer.assumingMemoryBound(to: Float16.self)
        if tensor.contiguous { pointer.update(repeating: 0,count: array.count) }
        else { tensor.visitOffsets { pointer[$0] = 0 } }
        return tensor
    }

    // The only exposure of Core ML feature values is to a private, request-owned
    // provider. Callers never receive a mutable MLMultiArray or pointer.
    static func provider(inputs: [String: CoreMLStreamingTensor]) throws -> MLDictionaryFeatureProvider {
        try MLDictionaryFeatureProvider(dictionary: inputs.mapValues { MLFeatureValue(multiArray: $0.array) })
    }

    private func checkFinite() throws {
        let pointer = array.dataPointer.assumingMemoryBound(to: Float16.self)
        if contiguous {
            guard UnsafeBufferPointer(start: pointer,count: array.count).allSatisfy(\.isFinite) else {
                throw GraniteError.nonfiniteOutput
            }
        } else {
            try visitOffsets { offset in
                guard pointer[offset].isFinite else { throw GraniteError.nonfiniteOutput }
            }
        }
    }

    func floats(expectedShape: [Int]) throws -> [Float] {
        guard shape == expectedShape else { throw GraniteError.invalidBundle("unexpected final Core ML streaming encoder shape") }
        let pointer = array.dataPointer.assumingMemoryBound(to: Float16.self)
        if contiguous { return UnsafeBufferPointer(start: pointer,count: array.count).map(Float.init) }
        var values = [Float](); values.reserveCapacity(array.count)
        visitOffsets { values.append(Float(pointer[$0])) }
        return values
    }

    /// Copy into a new host-owned array at suspension, preserving every FP16 bit
    /// while dropping any ownership of backend-provided output allocations.
    func detached() throws -> CoreMLStreamingTensor {
        let copy = try MLMultiArray(shape: shape.map(NSNumber.init), dataType: .float16)
        let tensor = try CoreMLStreamingTensor(array: copy, expectedShape: shape, validateFinite: false)
        let source = array.dataPointer.assumingMemoryBound(to: Float16.self)
        let destination = copy.dataPointer.assumingMemoryBound(to: Float16.self)
        if contiguous && tensor.contiguous { destination.update(from: source,count: array.count) }
        else {
            let target = tensor.strides
            for n in 0..<shape[0] { for c in 0..<shape[1] { for h in 0..<shape[2] { for t in 0..<shape[3] {
                destination[n*target[0]+c*target[1]+h*target[2]+t*target[3]] =
                    source[n*strides[0]+c*strides[1]+h*strides[2]+t*strides[3]]
            } } } }
        }
        return tensor
    }

    private func visitOffsets(_ body: (Int) throws -> Void) rethrows {
        let s0 = strides[0], s1 = strides[1], s2 = strides[2], s3 = strides[3]
        for n in 0..<shape[0] { for c in 0..<shape[1] { for h in 0..<shape[2] {
            let base = n*s0+c*s1+h*s2
            for t in 0..<shape[3] { try body(base+t*s3) }
        } } }
    }
}

/// Model handles are immutable. The actor serializes requests and keeps all
/// tensor storage read-only across each awaited public prediction call.
private final class CoreMLStreamingGraph: @unchecked Sendable {
    let name: String
    private let model: MLModel
    private let inputShapes: [String: [Int]]
    private let outputShapes: [String: [Int]]
    private let timing: (@Sendable (String, Double) -> Void)?
    init(name: String, model: MLModel, inputShapes: [String: [Int]], outputShapes: [String: [Int]],
         timing: (@Sendable (String, Double) -> Void)?) throws {
        for (descriptions, shapes) in [(model.modelDescription.inputDescriptionsByName,inputShapes),
                                      (model.modelDescription.outputDescriptionsByName,outputShapes)] {
            guard Set(descriptions.keys) == Set(shapes.keys) else {
                throw GraniteError.invalidBundle("Core ML streaming graph features \(name)")
            }
            for (key,shape) in shapes {
                guard let constraint = descriptions[key]?.multiArrayConstraint,
                      constraint.dataType == .float16, constraint.shape.map(\.intValue) == shape else {
                    throw GraniteError.invalidBundle("Core ML streaming graph contract \(name)/\(key)")
                }
            }
        }
        self.name = name; self.model = model; self.inputShapes = inputShapes
        self.outputShapes = outputShapes; self.timing = timing
    }
    func run(inputs: [String: CoreMLStreamingTensor]) async throws -> [String: CoreMLStreamingTensor] {
        try Task.checkCancellation()
        guard Set(inputs.keys) == Set(inputShapes.keys) else {
            throw GraniteError.invalidBundle("Core ML streaming input features \(name)")
        }
        for (key,tensor) in inputs {
            guard tensor.shape == inputShapes[key] else {
                throw GraniteError.invalidBundle("Core ML streaming input shape \(name)/\(key)")
            }
        }
        let provider = try CoreMLStreamingTensor.provider(inputs: inputs)
        let start = ProcessInfo.processInfo.systemUptime
        let result = try await model.prediction(from: provider)
        timing?(name.hasPrefix("subsampling") ? "subsampling" : name, ProcessInfo.processInfo.systemUptime-start)
        guard result.featureNames == Set(outputShapes.keys) else {
            throw GraniteError.invalidBundle("Core ML streaming output features \(name)")
        }
        var outputs: [String: CoreMLStreamingTensor] = [:]
        for (key,shape) in outputShapes {
            guard let array = result.featureValue(for: key)?.multiArrayValue else { throw GraniteError.missingOutput(key) }
            outputs[key] = try CoreMLStreamingTensor(output: array, expectedShape: shape)
        }
        return outputs
    }
}
