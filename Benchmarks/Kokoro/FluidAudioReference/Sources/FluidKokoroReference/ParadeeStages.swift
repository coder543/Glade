@preconcurrency import CoreML
import FluidAudio
import Foundation

/// Scope audit using the public model store and public Core ML predictions.
/// The SDK is unchanged. Inputs and host expansion match its documented pipeline.
enum ParadeeStages {
    static func run(args: [String]) async throws {
        func option(_ name: String) -> String? {
            guard let index = args.firstIndex(of: name), index + 1 < args.count else { return nil }
            return args[index + 1]
        }
        guard let root = option("--models"), let reference = option("--reference"),
              let output = option("--output") else { throw invalid("Missing stage-control arguments") }
        let fixture = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(filePath: reference))) as? [String: Any]
        guard let phonemes = fixture?["phonemes"] as? String else { throw invalid("Missing phonemes") }
        let strategy = option("--strategy") ?? "default"
        guard ["default", "fastPrediction"].contains(strategy) else { throw invalid("Unknown specialization strategy") }
        guard let variant = ParadeeVariant(rawValue: option("--variant") ?? "int8") else { throw invalid("Unknown weight variant") }
        let store = ParadeeModelStore(variant: variant, directory: URL(filePath: root), computeUnits: .cpuOnly)
        let loadStart = ProcessInfo.processInfo.systemUptime
        try await store.loadIfNeeded()
        let vocabulary = try await store.vocabulary()
        let models: (text: MLModel, acoustic: MLModel)
        if strategy == "fastPrediction" {
            let configuration = MLModelConfiguration()
            configuration.computeUnits = .cpuOnly
            configuration.optimizationHints.specializationStrategy = .fastPrediction
            let directory = URL(filePath: root).appending(path: "paradee-8m-coreml/\(variant.rawValue)")
            await store.unload()
            models = (try MLModel(contentsOf: directory.appending(path: "ParadeeText.mlmodelc"), configuration: configuration),
                      try MLModel(contentsOf: directory.appending(path: "ParadeeAcoustic.mlmodelc"), configuration: configuration))
        } else {
            models = try await store.models()
        }
        let load = ProcessInfo.processInfo.systemUptime - loadStart
        let ids = try vocabulary.encode(phonemes)
        let tokens = ids.count
        let input = try MLMultiArray(shape: [1, NSNumber(value: tokens)], dataType: .int32)
        ids.withUnsafeBufferPointer { source in
            input.dataPointer.assumingMemoryBound(to: Int32.self).update(from: source.baseAddress!, count: ids.count)
        }
        let textInput = try MLDictionaryFeatureProvider(dictionary: ["input_ids": input])
        let runs = max(1, Int(option("--runs") ?? "5") ?? 5)
        var measured = [[String: Double]]()
        var sampleCount = 0
        for iteration in 0...runs {
            var stages = [String: Double]()
            func timed<T>(_ name: String, _ body: () throws -> T) rethrows -> T {
                let begin = ProcessInfo.processInfo.systemUptime
                let result = try body()
                stages[name] = ProcessInfo.processInfo.systemUptime - begin
                return result
            }
            let text = try timed("text_prediction") { try models.text.prediction(from: textInput) }
            let host = try timed("host_unpack_expand_noise_pack") { () throws -> MLDictionaryFeatureProvider in
                let durations = try read(text, "duration", channels: 1, time: tokens)
                let counts = durations.map { max(1, Int($0.rounded(.toNearestOrEven))) }
                let frames = counts.reduce(0, +)
                let d = try read(text, "d", channels: 224, time: tokens)
                let asr = try read(text, "asr_tok", channels: 512, time: tokens)
                // Noise generation is independent of the timing of graph execution.
                // Unit Gaussian, seed fixed for every run; output is validated below.
                var state: UInt64 = 42
                func uniform() -> Double {
                    state = state &* 6364136223846793005 &+ 1442695040888963407
                    return (Double(state >> 11) + 0.5) / 9007199254740992
                }
                var noise = [Float](repeating: 0, count: frames * 600)
                var i = 0
                while i < noise.count {
                    let radius = sqrt(-2 * log(uniform()))
                    let angle = 2 * Double.pi * uniform()
                    noise[i] = Float(radius * cos(angle))
                    if i + 1 < noise.count { noise[i + 1] = Float(radius * sin(angle)) }
                    i += 2
                }
                sampleCount = noise.count
                return try MLDictionaryFeatureProvider(dictionary: [
                    "en": array(expand(d, channels: 224, counts: counts), shape: [1, 224, frames]),
                    "asr": array(expand(asr, channels: 512, counts: counts), shape: [1, 512, frames]),
                    "noise": array(noise, shape: [1, 1, noise.count])
                ])
            }
            let acoustic = try timed("acoustic_prediction") { try models.acoustic.prediction(from: host) }
            let pcm = try timed("output_unpack") { try read(acoustic, "audio", channels: 1, time: sampleCount) }
            guard !pcm.isEmpty, pcm.allSatisfy(\.isFinite), pcm.contains(where: { $0 != 0 }) else {
                throw invalid("Invalid Core ML output")
            }
            if iteration > 0 { measured.append(stages) }
        }
        func median(_ values: [Double]) -> Double { values.sorted()[values.count / 2] }
        let predictionTimes = measured.map { $0["text_prediction"]! + $0["acoustic_prediction"]! }
        let fullTimes = measured.map { $0.values.reduce(0, +) }
        let audioSeconds = Double(sampleCount) / 24000
        let report: [String: Any] = [
            "runtime": "FluidAudio public Core ML models, direct scope audit",
            "source_revision": "0c0f113e8db4b862b19a99ce9fd7c9da73324f5f",
            "compute_policy": "cpuOnly", "precision": variant.rawValue, "tokens": tokens, "specialization_strategy": strategy,
            "audio_seconds": audioSeconds, "load_seconds": load, "stages_seconds": measured,
            "prediction_median_seconds": median(predictionTimes),
            "prediction_rtfx": audioSeconds / median(predictionTimes),
            "host_included_median_seconds": median(fullTimes),
            "host_included_rtfx": audioSeconds / median(fullTimes)
        ]
        try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys])
            .write(to: URL(filePath: output))
        print("Predictions: \(median(predictionTimes))s, \(audioSeconds / median(predictionTimes))x; host included: \(median(fullTimes))s")
        await store.unload()
    }

    private static func invalid(_ message: String) -> NSError { NSError(domain: message, code: 1) }

    private static func array(_ values: [Float], shape: [Int]) throws -> MLMultiArray {
        let array = try MLMultiArray(shape: shape.map(NSNumber.init), dataType: .float32)
        values.withUnsafeBufferPointer { source in
            array.dataPointer.assumingMemoryBound(to: Float.self).update(from: source.baseAddress!, count: values.count)
        }
        return array
    }

    private static func read(_ provider: MLFeatureProvider, _ name: String, channels: Int, time: Int) throws -> [Float] {
        guard let array = provider.featureValue(for: name)?.multiArrayValue,
              array.dataType == .float32, array.shape.last?.intValue == time,
              array.count == channels * time else { throw invalid("Unexpected output \(name)") }
        let strides = array.strides.map(\.intValue)
        let channelStride = strides.count > 1 ? strides[strides.count - 2] : 0
        let timeStride = strides.last!
        let source = array.dataPointer.assumingMemoryBound(to: Float.self)
        var values = [Float](repeating: 0, count: channels * time)
        for c in 0..<channels {
            for t in 0..<time { values[c * time + t] = source[c * channelStride + t * timeStride] }
        }
        return values
    }

    private static func expand(_ values: [Float], channels: Int, counts: [Int]) -> [Float] {
        let frames = counts.reduce(0, +)
        var expanded = [Float](repeating: 0, count: channels * frames)
        for c in 0..<channels {
            var offset = c * frames
            for t in counts.indices {
                for _ in 0..<counts[t] { expanded[offset] = values[c * counts.count + t]; offset += 1 }
            }
        }
        return expanded
    }
}
