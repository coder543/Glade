import CoreAI
import Foundation
import os

/// Controlled prefix comparison; both paths use ComputeStream and identical
/// tensors. Output validation and host element readback are outside the timer.
@main struct EncoderFusion {
    struct Input: Decodable { let path: String; let shape: [Int] }
    struct Manifest: Decodable {
        let asset: String; let base: String; let layers: Int
        let inputs: [String: Input]; let expected: String; let output_shape: [Int]
    }
    static let signposter = OSSignposter(subsystem: "STTCoreAI", category: "EncoderFusion")

    static func main() async {
        do { try await run() }
        catch {
            FileHandle.standardError.write(Data((error.localizedDescription + "\n").utf8))
            exit(1)
        }
    }

    static func run() async throws {
        setbuf(stdout, nil)
        let args = CommandLine.arguments
        guard args.count >= 3 else { print("EncoderFusion MANIFEST OUTPUT [--rebuild-cache] [--fused-first] [--trace-delay SECONDS]"); return }
        let url = URL(fileURLWithPath: args[1]), root = url.deletingLastPathComponent()
        let manifest = try JSONDecoder().decode(Manifest.self, from: Data(contentsOf: url))
        guard [2, 4].contains(manifest.layers) else { throw GraniteError.invalidBundle("expected a 2- or 4-layer prefix") }
        var inputs: [String: NDArray] = [:]
        for (name, spec) in manifest.inputs {
            let data = try Data(contentsOf: root.appendingPathComponent(spec.path))
            guard data.count == spec.shape.reduce(1, *) * 2 else { throw GraniteError.invalidBundle("input byte count") }
            var array = NDArray(shape: spec.shape, scalarType: .float16)
            var view = array.mutableView(as: Float16.self)
            data.withUnsafeBytes { view.copyElements(fromContentsOf: $0.bindMemory(to: Float16.self)) }
            inputs[name] = array
        }
        let expectedData = try Data(contentsOf: root.appendingPathComponent(manifest.expected))
        let expected = expectedData.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        guard expected.count == manifest.output_shape.reduce(1, *) else { throw GraniteError.invalidBundle("oracle byte count") }
        let options = SpecializationOptions(preferredComputeUnitKind: .neuralEngine)
        let splitAssets = (0..<manifest.layers).map {
            URL(fileURLWithPath: manifest.base).appendingPathComponent("encoder_\($0).aimodel")
        }
        let fusedAsset = URL(fileURLWithPath: manifest.asset)
        if args.contains("--rebuild-cache") {
            for asset in splitAssets + [fusedAsset] {
                try AIModelCache.default.deleteEntry(for: asset, options: options)
            }
        }
        let preparationThermal = ProcessInfo.processInfo.thermalState.rawValue
        var preparation: [String: Double] = [:], modelLoad: [String: Double] = [:], functionLoad: [String: Double] = [:]
        func load(_ asset: URL, label: String) async throws -> InferenceFunction {
            let start = ProcessInfo.processInfo.systemUptime
            let model = try await AIModel(contentsOf: asset, options: options)
            let modelReady = ProcessInfo.processInfo.systemUptime
            guard let fn = try model.loadFunction(named: "main") else { throw GraniteError.missingOutput("main") }
            let ready = ProcessInfo.processInfo.systemUptime
            preparation[label] = ready - start
            modelLoad[label] = modelReady - start
            functionLoad[label] = ready - modelReady
            print("Loaded", label, preparation[label]!)
            return fn
        }
        var split: [InferenceFunction] = []
        let fused: InferenceFunction
        if args.contains("--fused-first") {
            fused = try await load(fusedAsset, label: "fused")
            for (i, asset) in splitAssets.enumerated() {
                split.append(try await load(asset, label: "split_\(i)"))
            }
        } else {
            for (i, asset) in splitAssets.enumerated() {
                split.append(try await load(asset, label: "split_\(i)"))
            }
            fused = try await load(fusedAsset, label: "fused")
        }
        if let i = args.firstIndex(of: "--trace-delay"), i + 1 < args.count {
            print("Trace ready pid", getpid())
            try await Task.sleep(for: .seconds(Double(args[i + 1])!))
        }
        var verified: [String: [Float16]] = [:], errors: [String: Double] = [:]
        var records: [[String: Any]] = []
        let thermal = ProcessInfo.processInfo.thermalState.rawValue
        for iteration in 0..<23 {
            for mode in (iteration % 2 == 0 ? ["split", "fused"] : ["fused", "split"]) {
                let scope = signposter.beginInterval("Calibration graph", id: signposter.makeSignpostID(), "\(mode, privacy: .public)")
                let start = ProcessInfo.processInfo.systemUptime
                let stream = ComputeStream()
                var pending = inputs.mapValues(InferenceFunction.AsyncValue.init)
                for fn in mode == "split" ? split : [fused] {
                    let output = try fn.encode(inputs: pending, to: stream)
                    guard let hidden = output["output"] else { throw GraniteError.missingOutput("output") }
                    pending["hidden"] = hidden
                }
                guard let array = try await pending["hidden"]?.ndArray else { throw GraniteError.missingOutput("output array") }
                let seconds = ProcessInfo.processInfo.systemUptime - start
                signposter.endInterval("Calibration graph", scope)
                let actual = GraniteTileTensor(array).values
                guard actual.count == expected.count else { throw GraniteError.invalidBundle("output shape") }
                let matches = verified[mode].map { old in
                    actual.withUnsafeBytes { a in old.withUnsafeBytes { b in memcmp(a.baseAddress!, b.baseAddress!, a.count) == 0 } }
                } ?? false
                if !matches {
                    guard actual.allSatisfy(\.isFinite) else { throw GraniteError.nonfiniteOutput }
                    var squaredError = 0.0, squaredNorm = 0.0
                    for i in actual.indices {
                        squaredError += pow(Double(actual[i]) - Double(expected[i]), 2)
                        squaredNorm += pow(Double(expected[i]), 2)
                    }
                    let relative = sqrt(squaredError / squaredNorm)
                    guard relative < 0.1 else { throw GraniteError.invalidBundle("prefix oracle error \(relative)") }
                    errors[mode] = max(errors[mode] ?? 0, relative)
                    verified[mode] = actual
                }
                if iteration >= 3 { records.append(["iteration": iteration, "mode": mode, "seconds": seconds]) }
            }
        }
        var delta = 0.0, norm = 0.0
        for (a, b) in zip(verified["fused"]!, verified["split"]!) {
            delta += pow(Double(a) - Double(b), 2); norm += pow(Double(b), 2)
        }
        let report: [String: Any] = ["asset": manifest.asset, "layers": manifest.layers,
            "preparation_seconds": preparation, "runs": records, "worst_relative_rms_vs_fp32": errors,
            "model_creation_seconds": modelLoad, "function_loading_seconds": functionLoad,
            "public_cache_cleared": args.contains("--rebuild-cache"),
            "preparation_order": args.contains("--fused-first") ? "fused-first" : "split-first",
            "thermal_before_preparation": preparationThermal,
            "preparation_scope": "AIModel creation plus loadFunction, excluding cache deletion and inference. Public cache deletion does not establish that every lower-level system compiler cache is cold. Neither path's compilation overlaps the other.",
            "fused_vs_split_relative_rms": sqrt(delta / norm),
            "fused_exactly_matches_split": verified["fused"] == verified["split"],
            "thermal_start": thermal, "thermal_end": ProcessInfo.processInfo.thermalState.rawValue,
            "scope": "Identical real-speech inputs, W8A16 with FP16 conv.down, complete 3200-frame context. Both paths use ComputeStream. Three warmups then 20 alternating measurements per mode, completed NDArray included; host element readback and FP32 oracle checks excluded. Every output must be finite and pass the oracle or bit-match a verified output. Placement requires a separate trace."]
        try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys]).write(to: URL(fileURLWithPath: args[2]))
        for mode in ["split", "fused"] {
            let times = records.filter { $0["mode"] as? String == mode }.map { $0["seconds"] as! Double }.sorted()
            print(mode, "median seconds", (times[9] + times[10]) / 2, "relative RMS", errors[mode]!)
        }
    }
}
