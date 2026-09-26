#if canImport(CoreAI)
import CoreAI
import Foundation
import os

/// Specialized CTC pipeline. Fused stage outputs remain NDArrays; only input
/// features and the eight partition winners cross the CPU boundary.
public actor TurboCTCTranscriber: GraniteTranscribing {
    public let bundle: TurboCTCModelBundle
    private let features = TurboCTCFeatures()
    private let decoder: GraniteTokenDecoder
    private var functions: [String: InferenceFunction] = [:]
    private var busy = false
    private let preparationProgress: (@Sendable (GranitePreparationProgress) async -> Void)?
    private let diagnosticOutput: (@Sendable (String, String, [Float16]) throws -> Void)?
    private let stageTiming: (@Sendable (String, Double) -> Void)?
    private let signposter = OSSignposter(subsystem: "STTCoreAI", category: "TurboCTC")
    public var maximumAudioSeconds: Double { bundle.maximumAudioSeconds }
    public var maximumChunkSeconds: Double { min(60, maximumAudioSeconds) }

    public init(bundle: TurboCTCModelBundle,
                preparationProgress: (@Sendable (GranitePreparationProgress) async -> Void)? = nil,
                diagnosticOutput: (@Sendable (String, String, [Float16]) throws -> Void)? = nil,
                stageTiming: (@Sendable (String, Double) -> Void)? = nil) throws {
        self.bundle = bundle
        self.preparationProgress = preparationProgress
        self.diagnosticOutput = diagnosticOutput
        self.stageTiming = stageTiming
        decoder = try GraniteTokenDecoder(data: Data(contentsOf: bundle.directory.appendingPathComponent("tokenizer.json")))
    }

    public func unload() { functions.removeAll() }

    public func prepare() async throws {
        for (index, name) in bundle.modelNames.enumerated() {
            try Task.checkCancellation()
            if bundle.frameBuckets.allSatisfy({ functions["\(name)/frames_\($0)"] != nil }) { continue }
            await preparationProgress?(.init(asset: name, completedAssets: index, totalAssets: bundle.modelNames.count,
                functionCount: bundle.frameBuckets.count, phase: .starting, seconds: 0))
            let begin = ProcessInfo.processInfo.systemUptime
            let asset = bundle.directory.appendingPathComponent(name + ".aimodel").resolvingSymlinksInPath()
            let options = SpecializationOptions(preferredComputeUnitKind: .neuralEngine)
            func load() async throws -> [String: InferenceFunction] {
                let model = try await AIModel(contentsOf: asset, options: options)
                var loaded: [String: InferenceFunction] = [:]
                for capacity in bundle.frameBuckets {
                    try Task.checkCancellation()
                    let entry = "frames_\(capacity)"
                    guard let function = try model.loadFunction(named: entry) else { throw GraniteError.missingOutput(entry) }
                    loaded[name + "/" + entry] = function
                }
                return loaded
            }
            let loaded: [String: InferenceFunction]
            do { loaded = try await load() }
            catch let error as GraniteError { throw error }
            catch {
                try Task.checkCancellation()
                await preparationProgress?(.init(asset: name, completedAssets: index, totalAssets: bundle.modelNames.count,
                    functionCount: bundle.frameBuckets.count, phase: .retrying,
                    seconds: ProcessInfo.processInfo.systemUptime - begin, detail: error.localizedDescription))
                try AIModelCache.default.deleteEntry(for: asset, options: options)
                loaded = try await load()
            }
            functions.merge(loaded) { _, new in new }
            await preparationProgress?(.init(asset: name, completedAssets: index + 1, totalAssets: bundle.modelNames.count,
                functionCount: bundle.frameBuckets.count, phase: .ready, seconds: ProcessInfo.processInfo.systemUptime - begin))
        }
    }

    public func transcribe(pcm: [Float]) async throws -> GraniteTranscript {
        guard !busy else { throw GraniteError.invalidBundle("a TurboCTC transcription is already running") }
        busy = true
        defer { busy = false }
        guard pcm.count <= Int(maximumAudioSeconds * 16000) else { throw GraniteError.inputTooLong }
        try Task.checkCancellation()
        let featureInterval = signposter.beginInterval("TurboCTC frontend", id: signposter.makeSignpostID())
        let featureStart = stageTiming == nil ? 0 : ProcessInfo.processInfo.systemUptime
        let mel: [Float]
        do { mel = try features.extract(pcm) }
        catch { signposter.endInterval("TurboCTC frontend", featureInterval); throw error }
        signposter.endInterval("TurboCTC frontend", featureInterval)
        stageTiming?("frontend", ProcessInfo.processInfo.systemUptime - featureStart)
        let frames = mel.count / 320
        guard frames >= 4 else { return GraniteTranscript(text: "", audioSeconds: Double(pcm.count) / 16000) }
        guard let capacity = bundle.frameBuckets.first(where: { $0 >= frames }) else { throw GraniteError.inputTooLong }
        try await prepare()
        var packed = [Float16](repeating: 0, count: 320 * capacity)
        for t in 0..<frames { for c in 0..<320 { packed[c * capacity + t] = Float16(mel[t * 320 + c]) } }
        var hidden = Self.array(packed, channels: 320, positions: capacity)
        for (stage, name) in bundle.modelNames.enumerated() {
            try Task.checkCancellation()
            let divisor = 1 << min(bundle.stageBoundaries[stage], 2)
            let width = capacity / divisor, count = frames / divisor
            var mask = [Float16](repeating: 0, count: width)
            for i in 0..<count { mask[i] = 1 }
            let valid = Self.array(mask, channels: 1, positions: width)
            guard let function = functions["\(name)/frames_\(capacity)"] else { throw GraniteError.missingOutput(name) }
            let interval = signposter.beginInterval("TurboCTC stage", id: signposter.makeSignpostID(), "\(name, privacy: .public)")
            let stageStart = stageTiming == nil ? 0 : ProcessInfo.processInfo.systemUptime
            var result: InferenceFunction.Outputs
            do { result = try await function.run(inputs: ["hidden": hidden, "valid": valid]) }
            catch { signposter.endInterval("TurboCTC stage", interval); throw GraniteError.stageFailed(name, error.localizedDescription) }
            signposter.endInterval("TurboCTC stage", interval)
            stageTiming?(name, ProcessInfo.processInfo.systemUptime - stageStart)
            if stage == bundle.modelNames.count - 1 {
                guard let scores = result.remove("scores")?.ndArray,
                      let indices = result.remove("indices")?.ndArray else { throw GraniteError.missingOutput(name) }
                guard scores.scalarType == .float16, indices.scalarType == .float16 else {
                    throw GraniteError.invalidBundle("TurboCTC head must return FP16 scores and local indices")
                }
                let s = Self.read(scores), ids = Self.read(indices)
                try diagnosticOutput?(name, "scores", s)
                try diagnosticOutput?(name, "indices", ids)
                let winners = try GraniteCTC.winners(scores: s, indices: ids, positions: capacity / 4,
                    partitionSize: 2048, vocabularySize: 16384)
                let tokens = GraniteCTC.collapse(Array(winners.prefix(frames / 4)), blank: 0)
                return GraniteTranscript(text: try decoder.decode(tokens), tokenIDs: tokens, audioSeconds: Double(pcm.count) / 16000)
            }
            guard let output = result.remove("hidden")?.ndArray else { throw GraniteError.missingOutput(name) }
            guard output.scalarType == .float16 else { throw GraniteError.invalidBundle("TurboCTC hidden states must be FP16") }
            hidden = output
            if let diagnosticOutput { try diagnosticOutput(name, "hidden", Self.read(output)) }
        }
        throw GraniteError.missingOutput("TurboCTC CTC head")
    }

    private static func array(_ values: [Float16], channels: Int, positions: Int) -> NDArray {
        var array = NDArray(shape: [1, channels, 1, positions], scalarType: .float16)
        var view = array.mutableView(as: Float16.self)
        values.withUnsafeBufferPointer { view.copyElements(fromContentsOf: $0) }
        return array
    }

    private static func read(_ array: NDArray) -> [Float16] {
        array.view(as: Float16.self).withUnsafePointer { p, shape, strides in
            var result = [Float16]()
            result.reserveCapacity(shape[0] * shape[1] * shape[2] * shape[3])
            for b in 0..<shape[0] { for c in 0..<shape[1] { for h in 0..<shape[2] {
                let base = b * strides[0] + c * strides[1] + h * strides[2]
                if strides[3] == 1 { result.append(contentsOf: UnsafeBufferPointer(start: p + base, count: shape[3])) }
                else { for w in 0..<shape[3] { result.append(p[base + w * strides[3]]) } }
            } } }
            return result
        }
    }
}
#endif
