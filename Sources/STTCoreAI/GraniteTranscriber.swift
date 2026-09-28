#if canImport(CoreAI)
import CoreAI
#endif
import Foundation
import os

public struct GraniteTranscript: Sendable {
    public let text: String
    public let draft: String
    public let tokenIDs: [Int]
    public let audioSeconds: Double
    /// Nil means the recognizer supplies no acoustic word alignment.
    public let wordTimings: [STTWordTiming]?
    public let tokenTimings: [STTTokenTiming]?

    public init(text: String, draft: String = "", tokenIDs: [Int] = [], audioSeconds: Double,
                wordTimings: [STTWordTiming]? = nil, tokenTimings: [STTTokenTiming]? = nil) {
        self.text = text
        self.draft = draft
        self.tokenIDs = tokenIDs
        self.audioSeconds = audioSeconds
        self.wordTimings = wordTimings; self.tokenTimings = tokenTimings
    }
}

public protocol GraniteTranscribing: Sendable {
    var maximumAudioSeconds: Double { get async }
    var maximumChunkSeconds: Double { get async }
    func prepare() async throws
    func unload() async
    func transcribe(pcm: [Float]) async throws -> GraniteTranscript
}

/// Asset-level progress, including every requested function within that asset.
/// Durations include cache recovery when needed; they do not identify cache hits.
public struct GranitePreparationProgress: Sendable, Codable {
    public enum Phase: String, Sendable, Codable { case starting, retrying, ready }
    public let asset: String
    public let completedAssets: Int
    public let totalAssets: Int
    public let functionCount: Int
    public let phase: Phase
    public let seconds: Double
    public let detail: String?

    init(asset: String, completedAssets: Int, totalAssets: Int, functionCount: Int,
         phase: Phase, seconds: Double, detail: String? = nil) {
        self.asset = asset
        self.completedAssets = completedAssets
        self.totalAssets = totalAssets
        self.functionCount = functionCount
        self.phase = phase
        self.seconds = seconds
        self.detail = detail
    }
}

extension GraniteModelBundle {
    public func makeTranscriber(computePolicy: GraniteComputePolicy = .ane,
                               retainAllShapes: Bool? = nil,
                               preparationProgress: (@Sendable (GranitePreparationProgress) async -> Void)? = nil) throws -> any GraniteTranscribing {
        #if canImport(CoreAI)
        if tiles != nil { return try GraniteTiledTranscriber(bundle: self, computePolicy: computePolicy,
            retainAllShapes: retainAllShapes, preparationProgress: preparationProgress) }
        guard computePolicy == .ane else { throw GraniteError.invalidBundle("hybrid scheduling requires tiled assets") }
        return try GraniteTranscriber(bundle: self, preparationProgress: preparationProgress)
        #else
        throw GraniteError.unsupportedPlatform
        #endif
    }
}

/// Final NAR inference retaining the entire supplied audio and editor context.
/// Exported shapes currently limit capacity; input is never split or truncated.
#if canImport(CoreAI)
public actor GraniteTranscriber: GraniteTranscribing {
    public let bundle: GraniteModelBundle
    private let features = GraniteFeatures()
    private let decoder: GraniteTokenDecoder
    private let embeddings: Data
    private var functions: [String: InferenceFunction] = [:]
    public private(set) var specializationCacheRebuilds = 0
    private var busy = false
    private let diagnosticOutput: (@Sendable (String, String, [Float16]) throws -> Void)?
    private let preparationProgress: (@Sendable (GranitePreparationProgress) async -> Void)?
    private let signposter = OSSignposter(subsystem: "Lexeme.GraniteCoreAI", category: "Inference")
    public var maximumAudioSeconds: Double { bundle.maximumAudioSeconds }
    public var maximumChunkSeconds: Double { bundle.maximumChunkSeconds }

    /// Diagnostic output materializes tensors on the host and must remain nil
    /// for latency and memory benchmarks.
    public init(bundle: GraniteModelBundle,
                diagnosticOutput: (@Sendable (String, String, [Float16]) throws -> Void)? = nil,
                preparationProgress: (@Sendable (GranitePreparationProgress) async -> Void)? = nil) throws {
        guard bundle.tiles == nil else { throw GraniteError.invalidBundle("use GraniteTiledTranscriber for tiled assets") }
        self.bundle = bundle
        self.diagnosticOutput = diagnosticOutput
        self.preparationProgress = preparationProgress
        decoder = try GraniteTokenDecoder(data: Data(contentsOf: bundle.directory.appendingPathComponent("tokenizer.json")))
        embeddings = try Data(contentsOf: bundle.directory.appendingPathComponent("embeddings.f16"), options: .mappedIfSafe)
    }

    public func unload() {
        functions.removeAll()
    }

    public func prepare() async throws {
        for (index, name) in bundle.modelNames.enumerated() {
            try Task.checkCancellation()
            await preparationProgress?(.init(asset: name, completedAssets: index, totalAssets: bundle.modelNames.count,
                                             functionCount: 1, phase: .starting, seconds: 0))
            let begin = ProcessInfo.processInfo.systemUptime
            _ = try await function(name, capacity: bundle.initialCapacity(for: name))
            let seconds = ProcessInfo.processInfo.systemUptime - begin
            await preparationProgress?(.init(asset: name, completedAssets: index + 1, totalAssets: bundle.modelNames.count,
                                             functionCount: 1, phase: .ready, seconds: seconds))
        }
    }

    private func function(_ name: String, capacity: Int?) async throws -> InferenceFunction {
        let entrypoint = bundle.entrypoint(for: name, capacity: capacity)
        let key = name + "/" + entrypoint
        if let function = functions[key] { return function }
        // Retain one executable shape per stage, not every prior shape or the
        // source AIModel objects (which can retain additional weight storage).
        functions = functions.filter { !$0.key.hasPrefix(name + "/") }
        let url = bundle.directory.appendingPathComponent(name + ".aimodel").resolvingSymlinksInPath()
        let options = SpecializationOptions(preferredComputeUnitKind: .neuralEngine)
        func load() async throws -> InferenceFunction {
            let model = try await STTModelCache.load(contentsOf: url, options: options)
            guard let function = try model.loadFunction(named: entrypoint) else { throw GraniteError.missingOutput(key) }
            return function
        }
        let function: InferenceFunction
        let loadStart = ProcessInfo.processInfo.systemUptime
        do { function = try await load() }
        catch let error as GraniteError { throw error }
        catch {
            try Task.checkCancellation()
            await preparationProgress?(.init(asset: name, completedAssets: bundle.modelNames.firstIndex(of: name) ?? 0,
                                             totalAssets: bundle.modelNames.count, functionCount: 1, phase: .retrying,
                                             seconds: ProcessInfo.processInfo.systemUptime - loadStart,
                                             detail: error.localizedDescription))
            // Core AI can retain a specialization whose underlying ANE cache
            // was purged under disk pressure. Rebuild this stage once through
            // the public cache API, without altering inputs or compute policy.
            do {
                try STTModelCache.deleteEntry(for: url, options: options)
                specializationCacheRebuilds += 1
                function = try await load()
            } catch { throw GraniteError.stageFailed("preparation of \(key)", error.localizedDescription) }
        }
        functions[key] = function
        return function
    }

    private func run(_ name: String, capacity: Int? = nil, inputs: [String: NDArray], outputs: [String]) async throws -> [String: NDArray] {
        try Task.checkCancellation()
        let fn = try await function(name, capacity: capacity)
        let interval = signposter.beginInterval("Granite stage", id: signposter.makeSignpostID(), "\(name, privacy: .public)")
        defer { signposter.endInterval("Granite stage", interval) }
        var result: InferenceFunction.Outputs
        do { result = try await fn.run(inputs: inputs) }
        catch { throw GraniteError.stageFailed(name, error.localizedDescription) }
        try Task.checkCancellation()
        var arrays: [String: NDArray] = [:]
        for key in outputs {
            guard let value = result.remove(key)?.ndArray else { throw GraniteError.missingOutput(key) }
            arrays[key] = value
            if let diagnosticOutput { try diagnosticOutput(name, key, Self.read(value)) }
        }
        return arrays
    }

    private func head(_ name: String, hidden: [Float16], channels: Int, positions: Int) async throws -> [Int] {
        let width = bundle.headPositions
        var ids: [Int] = []
        for start in stride(from: 0, to: positions, by: width) {
            try Task.checkCancellation()
            let count = min(width, positions - start)
            var values = [Float16](repeating: 0, count: channels * width)
            for channel in 0..<channels {
                for t in 0..<count { values[channel * width + t] = hidden[channel * positions + start + t] }
            }
            let output = try await run(name, inputs: ["hidden": Self.array(values, channels: channels, positions: width)],
                                       outputs: ["scores", "indices"])
            let scores = Self.read(output["scores"]!)
            let indices = Self.read(output["indices"]!)
            ids += try GraniteCTC.winners(scores: scores, indices: indices, positions: width,
                                          partitionSize: bundle.vocabularyPartition,
                                          vocabularySize: bundle.vocabularySize).prefix(count)
        }
        return ids
    }

    public func transcribe(pcm: [Float]) async throws -> GraniteTranscript {
        guard !busy else { throw GraniteError.invalidBundle("a transcription is already running") }
        busy = true
        defer { busy = false }
        guard pcm.count <= Int(maximumAudioSeconds * 16000) else { throw GraniteError.inputTooLong }
        try Task.checkCancellation()
        let mel = try features.extract(pcm)
        let frames = mel.count / 160
        guard frames > 0 else { return GraniteTranscript(text: "", draft: "", tokenIDs: [], audioSeconds: Double(pcm.count) / 16000) }
        let capacity = try GraniteModelBundle.capacity(for: frames, buckets: bundle.encoderFrameBuckets)
        var packed = [Float16](repeating: 0, count: 160 * capacity)
        var valid = [Float16](repeating: 0, count: capacity)
        for t in 0..<frames {
            valid[t] = 1
            for channel in 0..<160 { packed[channel * capacity + t] = Float16(mel[t * 160 + channel]) }
        }
        let validArray = Self.array(valid, channels: 1, positions: capacity)
        var encoderMask = [Float16](repeating: 0, count: capacity * 200)
        for block in 0..<(capacity / 200) {
            for key in 0..<200 where block * 200 + key >= frames {
                for query in 0..<200 { encoderMask[(block * 200 + key) * 200 + query] = -40000 }
            }
        }
        var maskArray = NDArray(shape: [capacity / 200, 200, 1, 200], scalarType: .float16)
        do {
            var view = maskArray.mutableView(as: Float16.self)
            view.copyElements(fromContentsOf: encoderMask)
        }
        let encoded = try await run("encoder", capacity: capacity, inputs: ["features": Self.array(packed, channels: 160, positions: capacity),
                                                        "attention_mask": maskArray, "valid": validArray], outputs: ["multi", "pooled"])
        let poolCount = (frames + 3) / 4
        let pooled = Self.prefix(Self.read(encoded["pooled"]!), channels: 1024, stride: capacity / 4, range: 0..<poolCount)
        let ctc = GraniteCTC.collapse(try await head("ctc_head", hidden: pooled, channels: 1024, positions: poolCount), blank: bundle.blank)
        let projected = try await run("projector", capacity: capacity, inputs: ["multi": encoded["multi"]!, "valid": validArray], outputs: ["output"])
        let audioCount = frames / 5
        let projectedCount = ((capacity + 14) / 15) * 3
        let audio = Self.prefix(Self.read(projected["output"]!), channels: bundle.hiddenSize, stride: projectedCount, range: 0..<audioCount)
        let slots = GraniteCTC.editSlots(ctc, blank: bundle.blank, minimum: bundle.minimumEditLength)
        let length = audioCount + slots.count
        let positions = try GraniteModelBundle.capacity(for: length, buckets: bundle.editorPositionBuckets)
        var hidden = [Float16](repeating: 0, count: bundle.hiddenSize * positions)
        embeddings.withUnsafeBytes { raw in
            let table = raw.bindMemory(to: Float16.self)
            for channel in 0..<bundle.hiddenSize {
                for t in 0..<audioCount { hidden[channel * positions + t] = audio[channel * audioCount + t] }
                for (t, token) in slots.enumerated() {
                    hidden[channel * positions + audioCount + t] = table[token * bundle.hiddenSize + channel] * Float16(bundle.embeddingMultiplier)
                }
            }
        }
        var cosines = [Float16](repeating: 0, count: bundle.headDimension * positions)
        var sines = cosines
        for channel in 0..<bundle.headDimension {
            let frequency = pow(bundle.ropeTheta, -Float(2 * (channel % (bundle.headDimension / 2))) / Float(bundle.headDimension))
            for t in 0..<positions {
                cosines[channel * positions + t] = Float16(cos(Float(t) * frequency))
                sines[channel * positions + t] = Float16(sin(Float(t) * frequency))
            }
        }
        var mask = [Float16](repeating: 0, count: positions * positions)
        for key in length..<positions {
            for query in 0..<positions { mask[key * positions + query] = -40000 }
        }
        let cosineArray = Self.array(cosines, channels: bundle.headDimension, positions: positions)
        let sineArray = Self.array(sines, channels: bundle.headDimension, positions: positions)
        let attentionMask = Self.array(mask, channels: positions, positions: positions)
        var hiddenArray = Self.array(hidden, channels: bundle.hiddenSize, positions: positions)
        for start in stride(from: 0, to: 40, by: 8) {
            hiddenArray = try await run("editor_\(start)", capacity: positions, inputs: ["hidden": hiddenArray, "cos": cosineArray,
                                                                   "sin": sineArray, "mask": attentionMask], outputs: ["output"])["output"]!
        }
        let textHidden = Self.prefix(Self.read(hiddenArray), channels: bundle.hiddenSize, stride: positions, range: audioCount..<length)
        let tokens = GraniteCTC.collapse(try await head("editor_head", hidden: textHidden, channels: bundle.hiddenSize, positions: slots.count), blank: bundle.blank)
        return GraniteTranscript(text: try decoder.decode(tokens), draft: try decoder.decode(ctc), tokenIDs: tokens,
                                 audioSeconds: Double(pcm.count) / 16000)
    }

    private static func array(_ values: [Float16], channels: Int, positions: Int) -> NDArray {
        var array = NDArray(shape: [1, channels, 1, positions], scalarType: .float16)
        var view = array.mutableView(as: Float16.self)
        view.copyElements(fromContentsOf: values)
        return array
    }

    private static func read(_ array: NDArray) -> [Float16] {
        array.view(as: Float16.self).withUnsafePointer { pointer, shape, strides in
            var values: [Float16] = []
            values.reserveCapacity(shape[0] * shape[1] * shape[2] * shape[3])
            for b in 0..<shape[0] { for c in 0..<shape[1] { for h in 0..<shape[2] { for w in 0..<shape[3] {
                values.append(pointer[b * strides[0] + c * strides[1] + h * strides[2] + w * strides[3]])
            }}}}
            return values
        }
    }

    private static func prefix(_ values: [Float16], channels: Int, stride: Int, range: Range<Int>) -> [Float16] {
        var output: [Float16] = []
        output.reserveCapacity(channels * range.count)
        for channel in 0..<channels { output.append(contentsOf: values[(channel * stride + range.lowerBound)..<(channel * stride + range.upperBound)]) }
        return output
    }
}

#endif
