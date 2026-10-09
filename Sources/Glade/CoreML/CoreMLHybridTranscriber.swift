import CoreML
import Foundation
import os

/// Core ML encoder with ordered bounded concurrent predictions and native CPU decode.
public actor CoreMLHybridTranscriber: STTBatchTranscribing {
    let bundle: CoreMLHybridModelBundle
    let directory: URL
    let cpuOnly: Bool
    let concurrency: Int
    let mode: ParakeetDecodingMode
    let features: ParakeetFeatures
    let vocabulary: [String]
    let decoder: ParakeetCPUDecoder?
    let progress: @Sendable (GranitePreparationProgress) async -> Void
    let timing: @Sendable (String, Double) -> Void
    private var graphs: CoreMLHybridGraphs?
    private var busy = false
    private let fastPrediction: Bool
    public var maximumAudioSeconds: Double { bundle.maximumAudioSeconds }
    public var maximumChunkSeconds: Double { bundle.chunkSeconds }
    public var recordingFixedChunks: Bool { true }
    // Keep the refill queue constant across concurrency comparisons. At most
    // eight PCM chunks are buffered, with only `concurrency` acoustic requests.
    public var recordingBatchSize: Int { bundle.batchSize }

    public init(bundle: CoreMLHybridModelBundle, mode: ParakeetDecodingMode = .tdt, cpuOnly: Bool = false,
         concurrency: Int? = nil, fastPrediction: Bool = true,
         progress: @escaping @Sendable (GranitePreparationProgress) async -> Void = { _ in },
         timing: @escaping @Sendable (String, Double) -> Void = { _,_ in }) throws {
        let directory = bundle.directory, concurrency = concurrency ?? bundle.concurrency
        self.fastPrediction = fastPrediction
        guard bundle.frames == 192, bundle.chunkSeconds == 15 else {
            throw GraniteError.invalidBundle("Core ML 110M requires the qualified 15-second configuration")
        }
        guard (1...8).contains(concurrency) else {
            throw GraniteError.invalidBundle("Core ML concurrency must be between 1 and 8")
        }
        self.bundle = bundle; self.directory = directory; self.mode = mode; self.cpuOnly = cpuOnly
        self.concurrency = concurrency
        self.progress = progress; self.timing = timing
        features = try ParakeetFeatures(directory: bundle.directory, melBins: 80)
        vocabulary = try JSONDecoder().decode([String].self, from: Data(contentsOf: bundle.directory.appendingPathComponent("vocabulary.json")))
        decoder = mode == .tdt ? try ParakeetCPUDecoder(directory: bundle.directory, layerCount: 1) : nil
    }

    public func prepare() async throws {
        guard graphs == nil else { return }
        var models: [String: MLModel] = [:]
        for (index, name) in ["subsampling", "encoder"].enumerated() {
            await progress(.init(asset: name, completedAssets: index, totalAssets: 2,
                functionCount: 1, phase: .starting, seconds: 0))
            let start = ProcessInfo.processInfo.systemUptime
            let configuration = MLModelConfiguration()
            configuration.computeUnits = cpuOnly ? .cpuOnly : .cpuAndNeuralEngine
            configuration.optimizationHints.specializationStrategy = fastPrediction ? .fastPrediction : .default
            let source = directory.appending(path: bundle.graphs[index])
            let compiled = try CoreMLModelCache.compiled(source)
            models[name] = try await MLModel.load(contentsOf: compiled, configuration: configuration)
            await progress(.init(asset: name, completedAssets: index+1, totalAssets: 2,
                functionCount: 1, phase: .ready, seconds: ProcessInfo.processInfo.systemUptime-start))
        }
        graphs = CoreMLHybridGraphs(subsampling: models["subsampling"]!, encoder: models["encoder"]!,
            capacity: bundle.frames, mode: mode, timing: timing)
    }

    public func unload() { graphs = nil }

    public func transcribeBatch(pcm: [[Float]]) async throws -> [GraniteTranscript] {
        guard !busy, !pcm.isEmpty, pcm.count <= recordingBatchSize else {
            throw GraniteError.invalidBundle("Invalid or overlapping Core ML diagnostic batch")
        }
        busy = true; defer { busy = false }
        try await prepare()
        guard let graphs else { throw GraniteError.missingOutput("Core ML graphs") }
        return try await withThrowingTaskGroup(of: (Int, GraniteTranscript).self) { group in
            let initial = min(concurrency, pcm.count)
            for index in 0..<initial {
                group.addTask { (index, try await self.transcribePrepared(pcm: pcm[index], graphs: graphs)) }
            }
            var next = initial
            var results: [(Int, GraniteTranscript)] = []
            while let result = try await group.next() {
                results.append(result)
                if next < pcm.count {
                    let index = next
                    group.addTask { (index, try await self.transcribePrepared(pcm: pcm[index], graphs: graphs)) }
                    next += 1
                }
            }
            return results.sorted { $0.0 < $1.0 }.map(\.1)
        }
    }

    public func transcribe(pcm: [Float]) async throws -> GraniteTranscript {
        try await transcribeBatch(pcm: [pcm])[0]
    }

    private func transcribePrepared(pcm: [Float], graphs: CoreMLHybridGraphs) async throws -> GraniteTranscript {
        try Task.checkCancellation()
        guard !pcm.isEmpty, pcm.count <= Int(maximumAudioSeconds*16000) else { throw GraniteError.inputTooLong }
        let start = ProcessInfo.processInfo.systemUptime
        let mel = try features.extract(pcm)
        timing("frontend", ProcessInfo.processInfo.systemUptime-start)
        let valid = (pcm.count/160+7)/8
        guard !mel.isEmpty else { return GraniteTranscript(text: "", tokenIDs: [], audioSeconds: Double(pcm.count)/16000) }
        let encoded = try await graphs.encode(mel: mel, valid: valid)
        let decodeStart = ProcessInfo.processInfo.systemUptime
        defer { timing("decoder", ProcessInfo.processInfo.systemUptime-decodeStart) }
        if let decoder {
            let result = try decoder.decode(encoded: encoded.values, frames: valid, capacity: bundle.frames)
            return try decoder.transcript(result, sampleCount: pcm.count)
        }
        let aligned = GraniteCTC.alignedCollapse(encoded.ids, blank: 1024)
        let duration = Double(pcm.count)/16000
        let times = try STTWordAlignment.tokens(ids: aligned.tokens, starts: aligned.starts, ends: aligned.ends,
            frameSeconds: 0.08, audioSeconds: duration)
        let pieces = aligned.tokens.map { vocabulary[$0].replacingOccurrences(of: "▁", with: " ") }
        return GraniteTranscript(text: pieces.joined().trimmingCharacters(in: .whitespaces), tokenIDs: aligned.tokens,
            audioSeconds: duration, wordTimings: try STTWordAlignment.words(pieces: pieces.map { Array($0.utf8) }, timings: times), tokenTimings: times)
    }

}

/// MLModel's public async prediction API supports concurrent calls on one
/// instance. This wrapper shares only those immutable model handles; it never
/// calls synchronous prediction concurrently. Each request privately owns its
/// feature providers/arrays and copies results to Sendable values before return.
/// Core ML's Objective-C model/provider types lack Sendable annotations.
private final class CoreMLHybridGraphs: @unchecked Sendable {
    struct Encoded: Sendable { let values: [Float]; let ids: [Int] }
    private let subsampling: MLModel
    private let encoder: MLModel
    private let capacity: Int
    private let mode: ParakeetDecodingMode
    private let timing: @Sendable (String, Double) -> Void
    private let signposter = OSSignposter(subsystem: "Glade", category: "WatchCoreML")

    init(subsampling: MLModel, encoder: MLModel, capacity: Int, mode: ParakeetDecodingMode,
         timing: @escaping @Sendable (String, Double) -> Void) {
        self.subsampling = subsampling; self.encoder = encoder; self.capacity = capacity
        self.mode = mode; self.timing = timing
    }

    func encode(mel: [Float], valid: Int) async throws -> Encoded {
        let physical = mel.count/80
        let array = try MLMultiArray(shape: [1, 1, 80, NSNumber(value: capacity*8)], dataType: .float16)
        let storage = array.dataPointer.assumingMemoryBound(to: Float16.self)
        let strides = array.strides.map(\.intValue)
        for c in 0..<80 { for t in 0..<capacity*8 {
            storage[c*strides[2]+t*strides[3]] = t < physical ? Float16(mel[t*80+c]) : 0
        } }
        var inputs = ["mel": array]
        for (index, divisor) in [2,4,8].enumerated() {
            let count = (physical+divisor-1)/divisor, length = capacity*8/divisor
            inputs["mask\(index+1)"] = try Self.array((0..<length).map { $0 < count ? 1 : 0 }, [1,1,length,1])
        }
        let subsampled = try await run("subsampling", model: subsampling, inputs: inputs)
        guard let hidden = subsampled.featureValue(for: "hidden")?.multiArrayValue else { throw GraniteError.missingOutput("hidden") }
        let encoded = try await run("encoder", model: encoder, inputs: ["hidden": hidden,
            "valid": Self.array((0..<capacity).map { $0 < valid ? 1 : 0 }, [1,1,1,capacity])])
        if mode == .tdt {
            guard let values = encoded.featureValue(for: "encoded")?.multiArrayValue else { throw GraniteError.missingOutput("encoded") }
            return try Encoded(values: Self.read(values), ids: [])
        }
        guard let values = encoded.featureValue(for: "ctc_tokens")?.multiArrayValue else { throw GraniteError.missingOutput("ctc_tokens") }
        let ids = try Self.read(values).prefix(valid).map { value in
            guard value >= 0, value <= 1024, value.rounded() == value else { throw GraniteError.nonfiniteOutput }
            return Int(value)
        }
        return Encoded(values: [], ids: ids)
    }

    private func run(_ name: String, model: MLModel, inputs: [String: MLMultiArray]) async throws -> any MLFeatureProvider {
        try Task.checkCancellation()
        let provider = try MLDictionaryFeatureProvider(dictionary: inputs)
        let start = ProcessInfo.processInfo.systemUptime
        let scope = signposter.beginInterval("Parakeet 110M encoder", id: signposter.makeSignpostID(), "\(name, privacy: .public)")
        defer { signposter.endInterval("Parakeet 110M encoder", scope); timing(name, ProcessInfo.processInfo.systemUptime-start) }
        return try await model.prediction(from: provider)
    }

    private static func array(_ values: [Float16], _ shape: [Int]) throws -> MLMultiArray {
        let result = try MLMultiArray(shape: shape.map(NSNumber.init), dataType: .float16)
        // These mask shapes have exactly one nontrivial dimension.
        let axis = shape.firstIndex(where: { $0 > 1 }) ?? 0
        let stride = result.strides[axis].intValue
        let pointer = result.dataPointer.assumingMemoryBound(to: Float16.self)
        for i in values.indices { pointer[i*stride] = values[i] }
        return result
    }

    private static func read(_ value: MLMultiArray) throws -> [Float] {
        guard value.dataType == .float16, value.shape.count == 4 else { throw GraniteError.invalidBundle("Unexpected Core ML output layout") }
        let shape = value.shape.map(\.intValue), strides = value.strides.map(\.intValue)
        let p = value.dataPointer.assumingMemoryBound(to: Float16.self)
        var output: [Float] = []; output.reserveCapacity(value.count)
        for n in 0..<shape[0] { for c in 0..<shape[1] { for h in 0..<shape[2] { for t in 0..<shape[3] {
            output.append(Float(p[n*strides[0]+c*strides[1]+h*strides[2]+t*strides[3]]))
        } } } }
        guard output.allSatisfy(\.isFinite) else { throw GraniteError.nonfiniteOutput }
        return output
    }
}
