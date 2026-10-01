#if canImport(CoreAI)
import CoreAI
import Foundation

public enum ParakeetDecoderPlacement: String, Sendable { case cpu, gpu, ane }

/// Optional host-side experiments for the recurrent Core AI decoder.
public struct ParakeetDecoderOptions: OptionSet, Sendable {
    public let rawValue: Int
    public init(rawValue: Int) { self.rawValue = rawValue }
    public static let reuseOutputs = Self(rawValue: 1 << 0)
    public static let cachedFeatures = Self(rawValue: 1 << 1)
    public static let profileTiming = Self(rawValue: 1 << 2)
}

/// Experimental placement of a fused recurrent step and joint decision.
/// Predictor state stays in NDArrays; the host reads only token and duration.
struct ParakeetGraphDecoder {
    let step: InferenceFunction?
    let joint: InferenceFunction?
    let batches: [Int: InferenceFunction]
    private let embeddingGates: [Float16]
    private let options: ParakeetDecoderOptions
    private let timing: (@Sendable (String, Double) -> Void)?

    init(directory: URL, placement: ParakeetDecoderPlacement, weights: ParakeetCPUDecoder,
         options: ParakeetDecoderOptions = [],
         stageTiming: (@Sendable (String, Double) -> Void)? = nil,
         batchedOnly: Bool = false) async throws {
        self.options = options
        self.timing = stageTiming
        embeddingGates = weights.halfEmbeddingGates()
        let specialization = SpecializationOptions(preferredComputeUnitKind: placement == .gpu ? .gpu : .neuralEngine)
        if batchedOnly {
            self.step = nil
            self.joint = nil
        } else {
            let scalar = try await CoreAIModelAsset.loadFunctions(
                asset: CoreAIModelAsset.required(in: directory, named: "decoder"), options: specialization,
                names: ["step", "joint"], onRetry: { _ in })
            self.step = scalar["step"]!
            self.joint = scalar["joint"]!
        }
        var batches: [Int: InferenceFunction] = [:]
        if let batchURL = CoreAIModelAsset.existing(in: directory, named: "decoder_batch") {
            let loaded = try await CoreAIModelAsset.loadFunctions(asset: batchURL, options: specialization,
                onRetry: { _ in })
            for size in [16, 32, 64, 128] { batches[size] = loaded["batch_\(size)"] }
        }
        if batchedOnly && batches[16] == nil { throw GraniteError.invalidBundle("missing single-utterance batched decoder") }
        self.batches = batches
    }

    func decodeBatch(_ inputs: [(encoded: [Float], frames: Int, capacity: Int)], weights: ParakeetCPUDecoder) async throws
        -> [(text: String, tokens: [Int], times: [Int], durations: [Int])] {
        guard !inputs.isEmpty, inputs.count <= 128,
              let batch = batches.keys.filter({ $0 >= inputs.count }).min(),
              let function = batches[batch],
              inputs.allSatisfy({ $0.frames >= 0 && $0.frames <= $0.capacity && $0.encoded.count == 640*$0.capacity }) else {
            throw GraniteError.invalidBundle("missing batched decoder graph")
        }
        let profile = options.contains(.profileTiming)
        let setupStart = profile ? ProcessInfo.processInfo.systemUptime : 0
        func array(_ values: [Float16], _ channels: Int) -> NDArray {
            var result = NDArray(shape: [1, channels, 1, batch], scalarType: .float16)
            var view = result.mutableView(as: Float16.self)
            values.withUnsafeBufferPointer { view.copyElements(fromContentsOf: $0) }
            return result
        }
        func decisions(_ value: NDArray, limit: Int, splitToken: Bool = false) throws -> [Int] {
            guard value.scalarType == .float16 else { throw GraniteError.nonfiniteOutput }
            return try value.view(as: Float16.self).withUnsafePointer { p, shape, stride in
                guard shape.count == 4, shape[0] == 1, shape[1] == (splitToken ? 2 : 1),
                      shape[2] == 1, shape[3] == batch else { throw GraniteError.invalidBundle("invalid decoder decision shape") }
                return try inputs.indices.map { b in
                    var v = Float(p[b*stride[3]])
                    if splitToken {
                        let local = Float(p[stride[1]+b*stride[3]])
                        guard v.isFinite, v >= 0, v <= 4, v.rounded() == v,
                              local.isFinite, local >= 0, local < 2048, local.rounded() == local else {
                            throw GraniteError.nonfiniteOutput
                        }
                        v = v*2048+local
                    }
                    guard v.isFinite, v >= 0, v < Float(limit), v.rounded() == v else { throw GraniteError.nonfiniteOutput }
                    return Int(v)
                }
            }
        }
        let stateChannels = weights.layerCount * 640
        var hidden = array([Float16](repeating: 0, count: stateChannels*batch), stateChannels)
        var cell = array([Float16](repeating: 0, count: stateChannels*batch), stateChannels)
        var prediction = array([Float16](repeating: 0, count: 640*batch), 640)
        var feature = array([Float16](repeating: 0, count: 640*batch), 640)
        var gates = array([Float16](repeating: 0, count: 2560*batch), 2560)
        var update = array([Float16](repeating: 0, count: batch), 1)
        // These are separate allocations, never aliases of the recurrent inputs.
        // A completed run writes the next state, then swaps the two allocations.
        var nextHidden = array([Float16](repeating: 0, count: stateChannels*batch), stateChannels)
        var nextCell = array([Float16](repeating: 0, count: stateChannels*batch), stateChannels)
        var nextPrediction = array([Float16](repeating: 0, count: 640*batch), 640)
        let tokenChannels = weights.vocabularySize > 2048 ? 2 : 1
        var tokenOutput = array([Float16](repeating: 0, count: batch*tokenChannels), tokenChannels)
        var durationOutput = array([Float16](repeating: 0, count: batch), 1)
        // A decoder step consumes a single frame. Cache those frames in FP16
        // and time-major order, avoiding repeated strided conversion in the loop.
        // The conversion is identical to the per-step Float16 initializer.
        let cachedFeatures: [[Float16]] = options.contains(.cachedFeatures) ? inputs.map { input in
            var values = [Float16](repeating: 0, count: input.frames*640)
            for t in 0..<input.frames {
                for c in 0..<640 { values[t*640+c] = Float16(input.encoded[c*input.capacity+t]) }
            }
            return values
        } : []
        var previous = [Int](repeating: weights.blankID, count: inputs.count), frame = [Int](repeating: 0, count: inputs.count), atFrame = frame
        var tokens = [[Int]](repeating: [], count: inputs.count), times = tokens, tokenDurations = tokens
        var first = true
        if profile { timing?("decoder_setup", ProcessInfo.processInfo.systemUptime-setupStart) }
        var prepareSeconds = 0.0, inferenceSeconds = 0.0, decisionsSeconds = 0.0
        defer {
            if profile {
                timing?("decoder_prepare_inputs", prepareSeconds)
                timing?("decoder_inference", inferenceSeconds)
                timing?("decoder_read_decisions", decisionsSeconds)
            }
        }
        while inputs.indices.contains(where: { frame[$0] < inputs[$0].frames }) {
            try Task.checkCancellation()
            let prepareStart = profile ? ProcessInfo.processInfo.systemUptime : 0
            // Each run is awaited before the next mutation. Public NDArray
            // mutable views respect its physical strides and value semantics.
            update.mutableView(as: Float16.self).withUnsafeMutablePointer { p, _, strides in
                for b in inputs.indices {
                    p[b*strides[3]] = frame[b] < inputs[b].frames && (first || previous[b] != weights.blankID) ? 1 : 0
                }
            }
            gates.mutableView(as: Float16.self).withUnsafeMutablePointer { p, _, strides in
                embeddingGates.withUnsafeBufferPointer { table in
                    for b in inputs.indices where frame[b] < inputs[b].frames && (first || previous[b] != weights.blankID) {
                        let source = table.baseAddress!+previous[b]*2560
                        for c in 0..<2560 { p[c*strides[1]+b*strides[3]] = source[c] }
                    }
                }
            }
            feature.mutableView(as: Float16.self).withUnsafeMutablePointer { p, _, strides in
                for b in inputs.indices where frame[b] < inputs[b].frames {
                    if cachedFeatures.isEmpty {
                        inputs[b].encoded.withUnsafeBufferPointer { encoded in
                            for c in 0..<640 { p[c*strides[1]+b*strides[3]] = Float16(encoded[c*inputs[b].capacity+frame[b]]) }
                        }
                    } else {
                        cachedFeatures[b].withUnsafeBufferPointer { encoded in
                            let source = encoded.baseAddress!+frame[b]*640
                            for c in 0..<640 { p[c*strides[1]+b*strides[3]] = source[c] }
                        }
                    }
                }
            }
            first = false
            let inferenceStart = profile ? ProcessInfo.processInfo.systemUptime : 0
            if profile { prepareSeconds += inferenceStart-prepareStart }
            let emitted: [Int], durations: [Int]
            let decisionsStart: Double
            if options.contains(.reuseOutputs) {
                var outputs = InferenceFunction.MutableViews()
                outputs.insert(&nextHidden, for: "hidden")
                outputs.insert(&nextCell, for: "cell")
                outputs.insert(&nextPrediction, for: "prediction")
                outputs.insert(&tokenOutput, for: "token")
                outputs.insert(&durationOutput, for: "duration")
                _ = try await function.run(inputs: ["gates":gates, "hidden":hidden,
                    "cell":cell, "prediction":prediction, "encoder":feature, "update":update],
                    outputViews: consume outputs)
                decisionsStart = profile ? ProcessInfo.processInfo.systemUptime : 0
                swap(&hidden, &nextHidden)
                swap(&cell, &nextCell)
                swap(&prediction, &nextPrediction)
                emitted = try decisions(tokenOutput, limit: weights.vocabularySize, splitToken: tokenChannels == 2)
                durations = try decisions(durationOutput, limit: 5)
            } else {
                var output = try await function.run(inputs: ["gates":gates, "hidden":hidden,
                    "cell":cell, "prediction":prediction, "encoder":feature, "update":update])
                decisionsStart = profile ? ProcessInfo.processInfo.systemUptime : 0
                guard let h = output.remove("hidden")?.ndArray, let c = output.remove("cell")?.ndArray,
                      let p = output.remove("prediction")?.ndArray, let t = output.remove("token")?.ndArray,
                      let d = output.remove("duration")?.ndArray else { throw GraniteError.missingOutput("batched decoder") }
                hidden = h
                cell = c
                prediction = p
                emitted = try decisions(t, limit: weights.vocabularySize, splitToken: tokenChannels == 2)
                durations = try decisions(d, limit: 5)
            }
            if profile { inferenceSeconds += decisionsStart-inferenceStart }
            for b in inputs.indices where frame[b] < inputs[b].frames {
                previous[b] = emitted[b]
                var advance = durations[b]
                if previous[b] != weights.blankID { tokens[b].append(previous[b]); times[b].append(frame[b]); tokenDurations[b].append(advance) }
                else if advance == 0 { advance = 1 }
                atFrame[b] += 1
                if atFrame[b] >= 10 && advance == 0 { advance = 1 }
                if advance > 0 { atFrame[b] = 0 }
                frame[b] += advance
            }
            if profile { decisionsSeconds += ProcessInfo.processInfo.systemUptime-decisionsStart }
        }
        return inputs.indices.map { (weights.text(tokens[$0]), tokens[$0], times[$0], tokenDurations[$0]) }
    }

    func decode(encoded: [Float], frames: Int, capacity: Int, weights: ParakeetCPUDecoder) async throws
        -> (text: String, tokens: [Int], times: [Int], durations: [Int]) {
        guard let step, let joint else {
            return try await decodeBatch([(encoded: encoded, frames: frames, capacity: capacity)], weights: weights)[0]
        }
        var hidden = Self.array([Float](repeating: 0, count: weights.layerCount*640))
        var cell = Self.array([Float](repeating: 0, count: weights.layerCount*640))
        var prediction: NDArray?
        var previous = weights.blankID, frame = 0, atFrame = 0
        var tokens: [Int] = [], times: [Int] = [], tokenDurations: [Int] = []
        var feature = [Float](repeating: 0, count: 640)
        while frame < frames {
            try Task.checkCancellation()
            for i in 0..<640 { feature[i] = encoded[i*capacity+frame] }
            let encoder = Self.array(feature)
            var result: InferenceFunction.Outputs
            if let predicted = prediction, previous == weights.blankID {
                result = try await joint.run(inputs: ["prediction": predicted, "encoder": encoder])
            } else {
                result = try await step.run(inputs: ["gates": Self.array(weights.embeddingGates(previous)),
                    "hidden": hidden, "cell": cell, "encoder": encoder])
                guard let h = result.remove("hidden")?.ndArray, let c = result.remove("cell")?.ndArray,
                      let p = result.remove("prediction")?.ndArray else { throw GraniteError.missingOutput("predictor state") }
                hidden = h
                cell = c
                prediction = p
            }
            guard let token = result.remove("token")?.ndArray, let duration = result.remove("duration")?.ndArray else {
                throw GraniteError.missingOutput("TDT decision")
            }
            previous = try Self.scalar(token, limit: weights.vocabularySize)
            var advance = try Self.scalar(duration, limit: 5)
            if previous != weights.blankID { tokens.append(previous); times.append(frame); tokenDurations.append(advance) }
            else if advance == 0 { advance = 1 }
            atFrame += 1
            if atFrame >= 10 && advance == 0 { advance = 1 }
            if advance > 0 { atFrame = 0 }
            frame += advance
        }
        return (weights.text(tokens), tokens, times, tokenDurations)
    }

    private static func array(_ values: [Float]) -> NDArray {
        var array = NDArray(shape: [1, values.count], scalarType: .float32)
        var view = array.mutableView(as: Float.self)
        values.withUnsafeBufferPointer { view.copyElements(fromContentsOf: $0) }
        return array
    }

    private static func scalar(_ array: NDArray, limit: Int) throws -> Int {
        guard array.scalarType == .float32 else { throw GraniteError.nonfiniteOutput }
        let value = array.view(as: Float.self).withUnsafePointer { p, _, _ in p[0] }
        guard value.isFinite, value >= 0, value < Float(limit), value.rounded() == value else {
            throw GraniteError.nonfiniteOutput
        }
        return Int(value)
    }
}
#endif
