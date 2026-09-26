import CoreAI
import CryptoKit
import Foundation

/// Isolate one fused editor or first encoder asset without tokenization or audio.
/// This diagnoses resource lifetimes, not transcription quality or placement.
enum GraniteAssetMemoryProbe {
    static func run(url: URL, log: GraniteMemoryLog, allShapes: Bool, settle: Bool = false) async throws {
        let encoder = url.lastPathComponent == "encoder_0.aimodel"
        let sizes = encoder ? [1200, 2400, 2800, 3200] : [288, 704, 832, 928, 1024]
        func name(_ size: Int) -> String { encoder ? "frames_\(size)" : "main_positions_\(size)" }
        log.record("asset.begin")
        var model: AIModel? = try await AIModel(contentsOf: url.resolvingSymlinksInPath(),
                                               options: .init(preferredComputeUnitKind: .neuralEngine))
        log.record("asset.model.loaded")
        var functions: [Int: InferenceFunction] = [:]
        for size in allShapes ? sizes : [sizes[0]] {
            guard let fn = try model!.loadFunction(named: name(size)) else {
                throw GraniteError.missingOutput(name(size))
            }
            functions[size] = fn
            log.record("asset.function.\(size).loaded")
        }
        model = nil
        log.record("asset.model.released")
        var hashes: [Int: String] = [:]
        for size in [sizes[0], sizes.last!, sizes[0]] {
            if functions[size] == nil {
                functions.removeAll()
                log.record("asset.functions.released")
                let temporary = try await AIModel(contentsOf: url.resolvingSymlinksInPath(),
                                                   options: .init(preferredComputeUnitKind: .neuralEngine))
                functions[size] = try temporary.loadFunction(named: name(size))
            }
            for repeatIndex in 0..<2 {
                log.record("asset.run.\(size).\(repeatIndex).begin")
                let hash = try await predict(functions[size]!, size: size, encoder: encoder)
                log.record("asset.run.\(size).\(repeatIndex).end")
                if let expected = hashes[size], hash != expected {
                    throw GraniteError.invalidBundle("editor probe output changed after repetition/shape switch")
                }
                hashes[size] = hash
                print("Probe", size, repeatIndex, hash)
                if settle {
                    try await Task.sleep(for: .milliseconds(20))
                    log.record("asset.run.\(size).\(repeatIndex).settled")
                }
            }
        }
        functions.removeAll()
        log.record("asset.functions.released.final")
        try await Task.sleep(for: .seconds(1))
        log.record("asset.settled")
    }

    private static func predict(_ function: InferenceFunction, size: Int, encoder: Bool) async throws -> String {
        var inputs: [String: NDArray] = [:]
        let shapes = encoder
            ? ["hidden": [1, 160, 1, size], "valid": [1, 1, 1, size],
               "importance": [1, 1, 1, size], "mask": [size / 200, 200, 1, 200]]
            : ["hidden": [1, 2048, 1, size], "cos": [1, 128, 1, size],
               "sin": [1, 128, 1, size], "mask": [1, size, 1, 1]]
        for (name, shape) in shapes {
            var array = NDArray(shape: shape, scalarType: .float16)
            let count = shape.reduce(1, *)
            let values: [Float16] = (0..<count).map { i in
                ["cos", "valid", "importance"].contains(name) ? 1
                    : name == "hidden" ? Float16(Float(i % 101 - 50) / 1000) : 0
            }
            var view = array.mutableView(as: Float16.self)
            view.copyElements(fromContentsOf: values)
            inputs[name] = array
        }
        var result = try await function.run(inputs: inputs)
        guard let output = result.remove("output")?.ndArray else { throw GraniteError.missingOutput("output") }
        let values = GraniteTileTensor(output).values
        guard values.count == (encoder ? 1024 : 2048) * size, values.allSatisfy(\.isFinite) else { throw GraniteError.nonfiniteOutput }
        return values.withUnsafeBytes { SHA256.hash(data: $0).map { String(format: "%02x", $0) }.joined() }
    }
}
