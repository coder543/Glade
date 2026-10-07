import Accelerate
import CoreML
import Foundation
import os
@testable import STTCoreAI

/// Core ML comparison for the unchanged 0.6B TDT encoder/predictor weights.
/// Stage boundaries bound loaded weights, without cutting attention context.
actor CoreMLParakeetTDTBenchmark: STTBatchTranscribing {
    private struct Metadata: Decodable {
        let format, repository, revision, precision: String
        let frame_buckets, encoder_stage_boundaries: [Int]
        let encoder_stage_names: [String]
        let mel_bins, encoder_width, encoder_layers, decoder_width, decoder_layers: Int
        let vocabulary_size, blank_id, maximum_symbols_per_frame: Int
        let durations: [Int]
        let frame_seconds: Double
        let vad: ParakeetUltraVADConfiguration?
        let subsampling_valid_mask: Bool
    }
    private struct Policy: Decodable {
        let chunk_seconds: Double
        let encoder_concurrency, recording_batch_size: Int
        let encoder_loading, decoder: String
    }
    private let directory: URL
    private let metadata: Metadata
    private let policy: Policy
    private let cpuOnly: Bool
    private let concurrency: Int
    private let batchedCPUDecoder: Bool
    private let singleThreadedBLAS: Bool
    private let features: ParakeetFeatures
    private let decoder: ParakeetCPUDecoder
    private let progress: @Sendable (GranitePreparationProgress) async -> Void
    private let timing: @Sendable (String, Double) -> Void
    private var resident: [String: CoreMLTDTGraph] = [:]
    private var vadGraph: STTCoreAI.CoreMLTDTGraph?
    private var prepared = false
    private var busy = false

    var maximumAudioSeconds: Double { Double(metadata.frame_buckets[0]*8-1)/100 }
    var maximumChunkSeconds: Double { policy.chunk_seconds }
    var recordingFixedChunks: Bool { metadata.vad == nil }
    var recordingBatchSize: Int { policy.recording_batch_size }

    init(directory: URL, cpuOnly: Bool, concurrency: Int = 1, batchedCPUDecoder: Bool = false,
         singleThreadedBLAS: Bool = false,
         progress: @escaping @Sendable (GranitePreparationProgress) async -> Void,
         timing: @escaping @Sendable (String, Double) -> Void) throws {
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
              ["fp16", "w8a16"].contains(metadata.precision),
              metadata.encoder_stage_boundaries.first == 0, metadata.encoder_stage_boundaries.last == 24,
              metadata.encoder_stage_boundaries.count >= 2, metadata.encoder_stage_boundaries.count <= 25,
              metadata.encoder_stage_boundaries == Array(Set(metadata.encoder_stage_boundaries)).sorted(),
              metadata.encoder_stage_boundaries.allSatisfy({ (0...24).contains($0) }),
              metadata.encoder_stage_names == (0..<metadata.encoder_stage_boundaries.count-1).map({ "encoder_\($0)" }) else {
            throw GraniteError.invalidBundle("unsupported Parakeet TDT Core ML configuration")
        }
        let policy = try JSONDecoder().decode(Policy.self,
            from: Data(contentsOf: directory.appendingPathComponent("runtime.json")))
        guard policy.chunk_seconds.isFinite, policy.chunk_seconds >= 1,
              policy.chunk_seconds <= Double(capacity*8-1)/100,
              (1...4).contains(policy.encoder_concurrency), (1...4).contains(concurrency),
              (1...8).contains(policy.recording_batch_size), policy.decoder == "cpu",
              ["resident", "one_stage_at_a_time"].contains(policy.encoder_loading) else {
            throw GraniteError.invalidBundle("unsupported Parakeet Core ML scheduling")
        }
        if metadata.repository == "moondream/parakeet-ultra" {
            guard let vad = metadata.vad, capacity >= 384, metadata.subsampling_valid_mask else { throw GraniteError.invalidBundle("Ultra requires native VAD") }
            try vad.validate()
        } else if metadata.vad != nil { throw GraniteError.invalidBundle("unexpected native VAD") }
        for name in ["subsampling"] + metadata.encoder_stage_names + (metadata.vad == nil ? [] : ["vad"]) {
            guard FileManager.default.fileExists(atPath: directory.appendingPathComponent(name+".mlmodelc").path) else {
                throw GraniteError.invalidBundle("missing compiled Core ML graph \(name)")
            }
        }
        self.directory = directory; self.metadata = metadata; self.policy = policy
        self.cpuOnly = cpuOnly; self.concurrency = concurrency
        self.batchedCPUDecoder = batchedCPUDecoder
        self.singleThreadedBLAS = singleThreadedBLAS
        self.progress = progress; self.timing = timing
        features = try ParakeetFeatures(directory: directory, melBins: metadata.mel_bins)
        decoder = try ParakeetCPUDecoder(directory: directory, layerCount: metadata.decoder_layers)
    }

    func makeRecordingChunker(maximumSeconds: Double) async throws -> (any STTModelChunking)? {
        guard metadata.vad != nil else { return nil }
        try await prepare()
        guard let vadGraph else { throw GraniteError.missingOutput("Ultra VAD") }
        return try CoreMLParakeetUltraChunker(directory: directory, capacity: metadata.frame_buckets[0],
            graph: vadGraph, maximumSeconds: min(maximumSeconds, maximumChunkSeconds))
    }

    func prepare() async throws {
        guard !prepared else { return }
        let names = ["subsampling"] + metadata.encoder_stage_names
        for (index, name) in names.enumerated() {
            try Task.checkCancellation()
            await progress(.init(asset: name, completedAssets: index, totalAssets: names.count+(metadata.vad == nil ? 0 : 1),
                functionCount: 1, phase: .starting, seconds: 0))
            let start = ProcessInfo.processInfo.systemUptime
            let graph = try load(name)
            if policy.encoder_loading == "resident" { resident[name] = graph }
            await progress(.init(asset: name, completedAssets: index+1, totalAssets: names.count+(metadata.vad == nil ? 0 : 1),
                functionCount: 1, phase: .ready, seconds: ProcessInfo.processInfo.systemUptime-start))
        }
        if metadata.vad != nil {
            let name = "vad", capacity = metadata.frame_buckets[0]
            await progress(.init(asset: name, completedAssets: names.count, totalAssets: names.count+1,
                functionCount: 1, phase: .starting, seconds: 0))
            let start = ProcessInfo.processInfo.systemUptime
            let configuration = try coreMLBenchmarkConfiguration(cpuOnly: cpuOnly)
            let model = try MLModel(contentsOf: directory.appendingPathComponent("vad.mlmodelc"), configuration: configuration)
            vadGraph = try STTCoreAI.CoreMLTDTGraph(name: name, model: model,
                inputShapes: ["mel": [1,1,128,capacity*8], "mask1": [1,1,capacity*4,1],
                    "mask2": [1,1,capacity*2,1], "mask3": [1,1,capacity,1], "valid": [1,1,1,capacity]],
                outputName: "probabilities", outputShape: [1,1,1,capacity], timing: timing)
            await progress(.init(asset: name, completedAssets: names.count+1, totalAssets: names.count+1,
                functionCount: 1, phase: .ready, seconds: ProcessInfo.processInfo.systemUptime-start))
        }
        prepared = true
    }

    func unload() { resident.removeAll(); vadGraph = nil; prepared = false }

    func transcribe(pcm: [Float]) async throws -> GraniteTranscript {
        try await transcribeBatch(pcm: [pcm])[0]
    }

    func transcribeBatch(pcm: [[Float]]) async throws -> [GraniteTranscript] {
        guard !busy, !pcm.isEmpty, pcm.count <= recordingBatchSize,
              pcm.allSatisfy({ !$0.isEmpty && $0.count <= Int(maximumAudioSeconds*16000) }) else {
            throw GraniteError.invalidBundle("invalid or overlapping Core ML TDT batch")
        }
        busy = true; defer { busy = false }
        try await prepare()
        let capacity = metadata.frame_buckets[0]
        let frontendStart = ProcessInfo.processInfo.systemUptime
        let mels = try pcm.map(features.extract)
        let valid = pcm.map { ($0.count/160+7)/8 }
        timing("frontend", ProcessInfo.processInfo.systemUptime-frontendStart)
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
        // This scope has no suspension points. Restore the thread-local policy
        // before returning the actor's executor thread to other work.
        let previousThreading = BLASGetThreading()
        if singleThreadedBLAS && BLASSetThreading(BLAS_THREADING_SINGLE_THREADED) != 0 {
            throw GraniteError.invalidBundle("single-threaded BLAS is unavailable")
        }
        defer { if singleThreadedBLAS { _ = BLASSetThreading(previousThreading) } }
        let decodeIndices = pcm.indices.filter { !hidden[$0].isEmpty }
        let decoded = batchedCPUDecoder && !decodeIndices.isEmpty
            ? try decoder.decodeBatch(decodeIndices.map { (hidden[$0], valid[$0], capacity) })
            : try decodeIndices.map { try decoder.decode(encoded: hidden[$0], frames: valid[$0], capacity: capacity) }
        var transcripts: [GraniteTranscript] = []
        var decodedIndex = 0
        for index in pcm.indices {
            if hidden[index].isEmpty {
                transcripts.append(GraniteTranscript(text: "", tokenIDs: [], audioSeconds: Double(pcm[index].count)/16000))
            } else {
                transcripts.append(try decoder.transcript(decoded[decodedIndex], sampleCount: pcm[index].count))
                decodedIndex += 1
            }
        }
        timing("decoder", ProcessInfo.processInfo.systemUptime-decoderStart)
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
        if let graph = resident[name] { return graph }
        let start = ProcessInfo.processInfo.systemUptime
        defer { timing("load_"+name, ProcessInfo.processInfo.systemUptime-start) }
        return try load(name)
    }

    private func load(_ name: String) throws -> CoreMLTDTGraph {
        let configuration = try coreMLBenchmarkConfiguration(cpuOnly: cpuOnly)
        let model = try autoreleasepool {
            try MLModel(contentsOf: directory.appendingPathComponent(name+".mlmodelc"), configuration: configuration)
        }
        return CoreMLTDTGraph(name: name, model: model, timing: timing)
    }
}

/// Async prediction shares an immutable MLModel. Each request privately owns
/// its provider/arrays and copies outputs before leaving the task boundary.
private final class CoreMLTDTGraph: @unchecked Sendable {
    private let name: String
    private let model: MLModel
    private let timing: @Sendable (String, Double) -> Void
    private let signposter = OSSignposter(subsystem: "STTCoreAI", category: "WatchCoreML")

    init(name: String, model: MLModel, timing: @escaping @Sendable (String, Double) -> Void) {
        self.name = name; self.model = model; self.timing = timing
    }

    func subsample(mel: [Float], validMelFrames: Int, melBins: Int, capacity: Int) async throws -> [Float] {
        let physical = mel.count/melBins
        guard physical <= capacity*8 else { throw GraniteError.inputTooLong }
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
        return try await run(inputs, output: "hidden")
    }

    func encode(hidden: [Float], valid: Int, capacity: Int) async throws -> [Float] {
        guard hidden.count == 1024*capacity else { throw GraniteError.invalidBundle("unexpected TDT stage input") }
        return try await run(["hidden": Self.array(hidden, shape: [1,1024,1,capacity]),
            "valid": Self.array((0..<capacity).map { $0 < valid ? 1 : 0 }, shape: [1,1,1,capacity])], output: "encoded")
    }

    private func run(_ inputs: [String: MLMultiArray], output outputName: String) async throws -> [Float] {
        try Task.checkCancellation()
        let provider = try MLDictionaryFeatureProvider(dictionary: inputs)
        let start = ProcessInfo.processInfo.systemUptime
        let scope = signposter.beginInterval("Parakeet TDT encoder", id: signposter.makeSignpostID(), "\(self.name, privacy: .public)")
        defer { signposter.endInterval("Parakeet TDT encoder", scope); timing(name, ProcessInfo.processInfo.systemUptime-start) }
        let result = try await model.prediction(from: provider)
        guard let value = result.featureValue(for: outputName)?.multiArrayValue,
              value.dataType == .float16, value.shape.count == 4 else {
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

/// Explicit experiment override; shipping runtimes read runtime.json instead.
func coreMLBenchmarkConfiguration(cpuOnly: Bool) throws -> MLModelConfiguration {
    let arguments = ProcessInfo.processInfo.arguments
    let strategy = arguments.firstIndex(of: "--coreml-strategy").flatMap {
        arguments.indices.contains($0+1) ? arguments[$0+1] : nil
    } ?? "fastPrediction"
    guard ["default", "fastPrediction"].contains(strategy) else {
        throw GraniteError.invalidBundle("unsupported Core ML benchmark strategy")
    }
    let configuration = MLModelConfiguration()
    configuration.computeUnits = cpuOnly ? .cpuOnly : .cpuAndNeuralEngine
    configuration.optimizationHints.specializationStrategy = strategy == "default" ? .default : .fastPrediction
    return configuration
}
