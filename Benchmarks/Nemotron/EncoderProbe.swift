import CoreAI
import Darwin
import Foundation
import os

/// Explicit real-model experiment: persistent device tensors, one update at a
/// time. It measures the encoder only, not streaming transcription latency.
@main struct EncoderProbe {
    struct Step: Decodable { let input: String; let expected: String; let history: Int }
    struct Manifest: Decodable {
        let steps: [Step]; let repository: String; let revision: String
        let history_positions: Int; let prompt_id: Int?
    }
    static let signposter = OSSignposter(subsystem: "STTCoreAI.NemotronProbe", category: .pointsOfInterest)

    static func tensor(_ shape: [Int], values: [Float16]? = nil) -> NDArray {
        var result = NDArray(shape: shape, scalarType: .float16)
        let elements = values ?? Array(repeating: 0, count: shape.reduce(1, *))
        var view = result.mutableView(as: Float16.self)
        elements.withUnsafeBufferPointer { view.copyElements(fromContentsOf: $0) }
        return result
    }

    static func floats(_ array: NDArray) -> [Float] {
        array.view(as: Float16.self).withUnsafePointer { p, shape, s in
            var result: [Float] = []
            for b in 0..<shape[0] { for c in 0..<shape[1] { for h in 0..<shape[2] { for w in 0..<shape[3] {
                result.append(Float(p[b*s[0]+c*s[1]+h*s[2]+w*s[3]]))
            } } } }
            return result
        }
    }

    static func main() async throws {
        setbuf(stdout, nil)
        let args = CommandLine.arguments
        precondition(args.count >= 3, "EncoderProbe DIRECTORY REPORT.json [--reuse-outputs]")
        let reuseOutputs = args.contains("--reuse-outputs")
        let diagnostic = args.contains("--diagnostic")
        let capture: URL?
        if let i = args.firstIndex(of: "--capture"), i+1 < args.count {
            capture = URL(filePath: args[i+1])
            try FileManager.default.createDirectory(at: capture!, withIntermediateDirectories: true)
        } else { capture = nil }
        let root = URL(filePath: args[1])
        let manifest = try JSONDecoder().decode(Manifest.self, from: Data(contentsOf: root.appendingPathComponent("probe.json")))
        let history = manifest.history_positions
        let prompt: NDArray?
        if let id = manifest.prompt_id {
            var values = [Float16](repeating: 0, count: 128*14)
            for i in 0..<14 { values[id*14+i] = 1 }
            prompt = tensor([1,128,1,14], values: values)
        } else { prompt = nil }
        var inputs: [NDArray] = [], masks: [NDArray] = [], references: [[Float]] = []
        for step in manifest.steps {
            let bytes = try Data(contentsOf: root.appendingPathComponent(step.input))
            precondition(bytes.count == 1024*14*2)
            inputs.append(tensor([1,1024,1,14], values: bytes.withUnsafeBytes { Array($0.bindMemory(to: Float16.self)) }))
            let expected = try Data(contentsOf: root.appendingPathComponent(step.expected))
            references.append(expected.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) })
            var mask = Array(repeating: Float16(0), count: history+14)
            for i in 0..<(history-step.history) { mask[i] = -40000 }
            masks.append(tensor([1,history+14,1,1], values: mask))
        }
        let begin = ProcessInfo.processInfo.systemUptime
        let asset = root.appendingPathComponent("encoder.aimodel")
        func load() async throws -> InferenceFunction {
            let model = try await AIModel(contentsOf: asset,
                options: SpecializationOptions(preferredComputeUnitKind: .neuralEngine))
            guard let function = try model.loadFunction(named: "main") else {
                throw NSError(domain: "Missing encoder function", code: 1)
            }
            return function
        }
        let function: InferenceFunction
        do { function = try await load() }
        catch {
            if let assetError = error as? CoreAI.AssetError {
                print("AssetError", assetError.kind, assetError.debugMessage ?? "<none>")
            }
            print("Retrying after public cache invalidation:", String(reflecting: error))
            try AIModelCache.default.deleteEntry(for: asset,
                options: SpecializationOptions(preferredComputeUnitKind: .neuralEngine))
            function = try await load()
        }
        let prepare = ProcessInfo.processInfo.systemUptime-begin
        print("Prepared", prepare)
        func allocateOutput(_ name: String) -> NDArray {
            guard case .ndArray(let descriptor) = function.descriptor.outputDescriptor(of: name) else {
                preconditionFailure("Missing output descriptor")
            }
            if let layout = descriptor.interleaveLayout {
                return NDArray(shape: descriptor.shape, scalarType: descriptor.scalarType,
                    strides: descriptor.preferredStrides, interleaveLayout: layout)
            }
            return NDArray(shape: descriptor.shape, scalarType: descriptor.scalarType, strides: descriptor.preferredStrides)
        }
        for name in ["encoded", "next_keys", "next_values", "next_convolutions"] {
            if case .ndArray(let descriptor) = function.descriptor.outputDescriptor(of: name) {
                print(name, "shape", descriptor.shape, "preferred strides", descriptor.preferredStrides)
            }
        }
        var rows: [[String: Any]] = [], errors: [Double] = []
        for run in 0...5 {
            var keys = tensor([24,1024,1,history]), values = tensor([24,1024,1,history])
            var convolutions = tensor([24,1024,1,8])
            var nextKeys = allocateOutput("next_keys"), nextValues = allocateOutput("next_values")
            var nextConvolutions = allocateOutput("next_convolutions"), encodedBuffer = allocateOutput("encoded")
            var times: [Double] = []
            for i in manifest.steps.indices {
                let state = signposter.beginInterval("NemotronEncoder", id: signposter.makeSignpostID())
                let start = ProcessInfo.processInfo.systemUptime
                let encoded: NDArray
                var graphInputs = ["hidden": inputs[i], "mask": masks[i],
                    "keys": keys, "values": values, "convolutions": convolutions]
                if let prompt { graphInputs["prompt"] = prompt }
                if reuseOutputs {
                    var outputs = InferenceFunction.MutableViews()
                    outputs.insert(&nextKeys, for: "next_keys")
                    outputs.insert(&nextValues, for: "next_values")
                    outputs.insert(&nextConvolutions, for: "next_convolutions")
                    outputs.insert(&encodedBuffer, for: "encoded")
                    _ = try await function.run(inputs: graphInputs, outputViews: consume outputs)
                    swap(&keys, &nextKeys); swap(&values, &nextValues); swap(&convolutions, &nextConvolutions)
                    encoded = encodedBuffer
                } else {
                    var result = try await function.run(inputs: graphInputs)
                    guard let output = result.remove("encoded")?.ndArray,
                          let k = result.remove("next_keys")?.ndArray,
                          let v = result.remove("next_values")?.ndArray,
                          let c = result.remove("next_convolutions")?.ndArray else {
                        throw NSError(domain: "Missing encoder output", code: 2)
                    }
                    keys = k; values = v; convolutions = c; encoded = output
                }
                times.append(ProcessInfo.processInfo.systemUptime-start)
                signposter.endInterval("NemotronEncoder", state)
                if run == 0 {
                    let actual = floats(encoded), expected = references[i]
                    precondition(actual.count == expected.count)
                    guard actual.allSatisfy(\.isFinite) else {
                        throw NSError(domain: "Nonfinite encoder output", code: 3)
                    }
                    var error = 0.0, norm = 0.0
                    for j in actual.indices {
                        error += pow(Double(actual[j])-Double(expected[j]),2)
                        norm += pow(Double(expected[j]),2)
                    }
                    let rms = sqrt(error/norm)
                    errors.append(rms)
                    print("Step", i, "relative RMS", rms)
                    if let capture {
                        try actual.withUnsafeBytes { try Data($0).write(to: capture.appendingPathComponent("encoded-\(i).f32")) }
                    }
                    // An engineering gate only; transcript/WER qualification is
                    // still mandatory for a complete runtime.
                    guard diagnostic || rms < 0.05 else { throw NSError(domain: "Encoder numerical mismatch", code: 4) }
                }
            }
            let sorted = times.sorted()
            rows.append(["run": run, "warmup": run == 0, "update_seconds": times,
                "median_seconds": sorted[sorted.count/2], "thermal": ProcessInfo.processInfo.thermalState.rawValue])
            print("Run", run, "median encoder ms", sorted[sorted.count/2]*1000)
        }
        let report: [String: Any] = ["scope": "Encoder only; precomputed subsampling hidden states. Persistent K/V and convolution NDArrays. No frontend or decoder. Readback excluded from timing.",
            "repository": manifest.repository, "revision": manifest.revision,
            "reuse_outputs": reuseOutputs,
            "engineering_gate_passed": errors.allSatisfy { $0 < 0.05 },
            "prepare_seconds": prepare, "relative_rms": errors, "runs": rows]
        try JSONSerialization.data(withJSONObject: report, options: [.sortedKeys,.prettyPrinted])
            .write(to: URL(filePath: args[2]), options: .atomic)
    }
}
