import CoreAI
import Foundation

/// Explicit real-model check: identical inputs and quantized graph on CPU,
/// ANE and GPU. Also verifies concurrent scheduling against serial execution.
@main struct BackendParity {
    static func load(_ url: URL, _ options: SpecializationOptions) async throws -> InferenceFunction {
        let model = try await AIModel(contentsOf: url, options: options)
        guard let function = try model.loadFunction(named: "main") else { throw GraniteError.missingOutput("main") }
        return function
    }
    static func run(_ fn: InferenceFunction, _ inputs: [String: NDArray]) async throws -> [String: GraniteTileTensor] {
        var outputs = try await fn.run(inputs: inputs)
        var result: [String: GraniteTileTensor] = [:]
        for name in fn.descriptor.outputNames {
            guard let array = outputs.remove(name)?.ndArray else { throw GraniteError.missingOutput(name) }
            result[name] = GraniteTileTensor(array)
        }
        return result
    }
    static func metrics(_ a: [Float16], _ b: [Float16]) -> [String: Any] {
        precondition(a.count == b.count)
        var aa = 0.0, bb = 0.0, ab = 0.0, error = 0.0, maximum = 0.0
        var changed = 0, finite = true
        for (x, y) in zip(a, b) {
            let x = Double(x), y = Double(y), d = x - y
            finite = finite && x.isFinite && y.isFinite
            aa += x*x; bb += y*y; ab += x*y; error += d*d; maximum = max(maximum, abs(d))
            if d != 0 { changed += 1 }
        }
        return ["finite": finite, "changed": changed, "count": a.count,
                "relative_rms": sqrt(error / max(bb, 1e-30)), "cosine": ab / max(sqrt(aa*bb), 1e-30), "maximum_error": maximum]
    }
    static func compare(_ asset: URL, _ inputs: [String: NDArray], dump: URL? = nil) async throws -> ([String: GraniteTileTensor], [String: Any]) {
        let ane = try await load(asset, .init(preferredComputeUnitKind: .neuralEngine))
        let gpu = try await load(asset, .init(preferredComputeUnitKind: .gpu))
        let cpu = try await load(asset, .cpuOnly)
        let reference = try await run(cpu, inputs)
        let a = try await run(ane, inputs), g = try await run(gpu, inputs)
        async let parallelANE = run(ane, inputs)
        async let parallelGPU = run(gpu, inputs)
        let (pa, pg) = try await (parallelANE, parallelGPU)
        if let dump {
            for (backend, values) in [("ane", a), ("gpu", g), ("cpu", reference)] {
                for (name, tensor) in values {
                    try tensor.values.withUnsafeBytes { try Data($0).write(to: dump.appendingPathExtension(backend + "." + name + ".f16")) }
                }
            }
            for (name, array) in inputs where name != "mask" {
                try GraniteTileTensor(array).values.withUnsafeBytes { try Data($0).write(to: dump.appendingPathExtension("input." + name + ".f16")) }
            }
        }
        var record: [String: Any] = [:]
        for name in reference.keys {
            let av = a[name]!.values, gv = g[name]!.values, rv = reference[name]!.values
            record[name] = ["ane_vs_cpu": metrics(av, rv), "gpu_vs_cpu": metrics(gv, rv),
                "ane_vs_gpu": metrics(av, gv), "ane_concurrent_vs_serial": metrics(pa[name]!.values, av),
                "gpu_concurrent_vs_serial": metrics(pg[name]!.values, gv)]
            guard av.allSatisfy(\.isFinite), gv.allSatisfy(\.isFinite), rv.allSatisfy(\.isFinite),
                  pa[name]!.values == av, pg[name]!.values == gv else { throw GraniteError.nonfiniteOutput }
        }
        return (a, record)
    }
    static func main() async throws {
        setbuf(stdout, nil)
        let args = CommandLine.arguments
        guard args.count == 5 || args.count == 6 else { print("BackendParity BUNDLE AUDIO EDITOR_INPUT_JSON OUTPUT_JSON [ENCODER_LAYER_COUNT]"); return }
        let root = URL(fileURLWithPath: args[1])
        let reader = try STTAudioFileReader(url: URL(fileURLWithPath: args[2]))
        let pcm = try reader.read()!
        let features = try GraniteFeatures().extract(pcm)
        let count = min(features.count / 160, 1000), width = 1200
        var hidden = GraniteTileTensor(160, width)
        for c in 0..<160 { for t in 0..<count { hidden.values[c*width + t + 200] = Float16(features[t*160+c]) } }
        var valid = GraniteTileTensor(1, width), mask = GraniteTileTensor(width, 200)
        for t in 0..<width {
            valid.values[t] = (200..<(200+count)).contains(t) ? 1 : 0
            if valid.values[t] == 0 { for j in 0..<200 { mask.values[t*200+j] = -40000 } }
        }
        var importance = GraniteTileTensor(1, width)
        var records: [String: Any] = [:]
        for layer in 0..<(args.count == 6 ? Int(args[5])! : 16) {
            let (output, report) = try await compare(root.appendingPathComponent("encoder_\(layer).aimodel"),
                ["hidden": hidden.array(), "valid": valid.array(), "mask": mask.array(shape: [width/200,200,1,200]), "importance": importance.array()],
                dump: layer == 0 ? URL(fileURLWithPath: args[4]).deletingPathExtension() : nil)
            records["encoder_\(layer)"] = report
            hidden = output["output"]!
            if layer == 7 { importance = output["aux"]! }
            print("Checked encoder", layer)
        }
        struct Input: Decodable { let path: String; let shape: [Int] }
        let fixture = URL(fileURLWithPath: args[3])
        let descriptors = try JSONDecoder().decode([String: Input].self, from: Data(contentsOf: fixture))
        var inputs: [String: NDArray] = [:]
        for (name, spec) in descriptors {
            let data = try Data(contentsOf: fixture.deletingLastPathComponent().appendingPathComponent(spec.path))
            precondition(data.count == spec.shape.reduce(1, *) * 2)
            var array = NDArray(shape: spec.shape, scalarType: .float16)
            var view = array.mutableView(as: Float16.self)
            data.withUnsafeBytes { view.copyElements(fromContentsOf: $0.bindMemory(to: Float16.self)) }
            inputs[name] = array
        }
        let (_, attention) = try await compare(root.appendingPathComponent("attention.aimodel"), inputs)
        records["attention"] = attention
        let report: [String: Any] = ["scope": "Same FP16 inputs and exported W8A16 graph on all targets. CPU executes the quantized graph, not the unquantized IBM model. Encoder uses real speech features propagated through ANE layers; attention uses real reference editor inputs. Concurrent-vs-serial outputs must match exactly on each device.", "components": records]
        try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys]).write(to: URL(fileURLWithPath: args[4]))
    }
}
