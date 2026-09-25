import CoreAI
import Foundation

/// Compare host materialization, asynchronous graph chaining, and a fused
/// single-layer program. Same weights and full attention in each case.
@main struct EditorDispatch {
    struct Spec: Decodable { let path: String; let shape: [Int] }
    static func main() async throws {
        setbuf(stdout, nil)
        let args = CommandLine.arguments
        guard args.count >= 5 else { print("EditorDispatch BUNDLE FUSED_ASSET INPUTS_JSON OUTPUT_JSON [--shared]"); return }
        let bundle = URL(fileURLWithPath: args[1]), fixture = URL(fileURLWithPath: args[3])
        let specs = try JSONDecoder().decode([String: Spec].self, from: Data(contentsOf: fixture))
        var inputs: [String: NDArray] = [:]
        for (name, spec) in specs {
            let data = try Data(contentsOf: fixture.deletingLastPathComponent().appendingPathComponent(spec.path))
            precondition(data.count == spec.shape.reduce(1, *) * 2)
            var array = NDArray(shape: spec.shape, scalarType: .float16)
            var view = array.mutableView(as: Float16.self)
            data.withUnsafeBytes { view.copyElements(fromContentsOf: $0.bindMemory(to: Float16.self)) }
            inputs[name] = array
        }
        func load(_ url: URL, cpu: Bool = false, entry: String = "main") async throws -> InferenceFunction {
            let model = try await AIModel(contentsOf: url, options: cpu ? .cpuOnly : .init(preferredComputeUnitKind: .neuralEngine))
            guard let f = try model.loadFunction(named: entry) else { throw GraniteError.missingOutput(entry) }
            return f
        }
        let shared = args.contains("--shared")
        let asset = URL(fileURLWithPath: args[2])
        let prepareBegin = ProcessInfo.processInfo.systemUptime
        let project = try await load(shared ? asset : bundle.appendingPathComponent("editor_0_project.aimodel").resolvingSymlinksInPath(), entry: shared ? "project" : "main")
        let attention = try await load(bundle.appendingPathComponent("attention.aimodel"))
        let finish = try await load(shared ? asset : bundle.appendingPathComponent("editor_0_finish.aimodel").resolvingSymlinksInPath(), entry: shared ? "finish" : "main")
        let begin = ProcessInfo.processInfo.systemUptime
        let fused = try await load(URL(fileURLWithPath: args[2]))
        let compile = ProcessInfo.processInfo.systemUptime - begin
        let prepare = ProcessInfo.processInfo.systemUptime - prepareBegin
        let reference = try await load(URL(fileURLWithPath: args[2]), cpu: true)
        var ref = try await reference.run(inputs: inputs)
        let expected = GraniteTileTensor(ref.remove("output")!.ndArray!).values
        func run(_ mode: String) async throws -> [Float16] {
            if mode == "fused" {
                var out = try await fused.run(inputs: inputs)
                return GraniteTileTensor(out.remove("output")!.ndArray!).values
            }
            if mode == "stream" {
                let stream = ComputeStream()
                let initial = inputs.mapValues(InferenceFunction.AsyncValue.init)
                let qkv = try project.encode(inputs: initial.filter { $0.key != "mask" }, to: stream)
                let a = try attention.encode(inputs: ["query": qkv["query"]!, "key": qkv["key"]!, "value": qkv["value"]!, "mask": initial["mask"]!], to: stream)
                let f = try finish.encode(inputs: ["hidden": initial["hidden"]!, "attended": a["output"]!], to: stream)
                return GraniteTileTensor(try await f["output"]!.ndArray!).values
            }
            var qkv = try await project.run(inputs: inputs.filter { $0.key != "mask" })
            let q = GraniteTileTensor(qkv.remove("query")!.ndArray!).array()
            let k = GraniteTileTensor(qkv.remove("key")!.ndArray!).array()
            let v = GraniteTileTensor(qkv.remove("value")!.ndArray!).array()
            var a = try await attention.run(inputs: ["query": q, "key": k, "value": v, "mask": inputs["mask"]!])
            let attended = GraniteTileTensor(a.remove("output")!.ndArray!).array()
            var f = try await finish.run(inputs: ["hidden": inputs["hidden"]!, "attended": attended])
            return GraniteTileTensor(f.remove("output")!.ndArray!).values
        }
        var times: [String: [Double]] = [:], values: [String: [Float16]] = [:]
        for iteration in 0..<23 {
            for mode in (iteration % 2 == 0 ? ["host", "stream", "fused"] : ["fused", "stream", "host"]) {
                let start = ProcessInfo.processInfo.systemUptime
                let out = try await run(mode)
                let elapsed = ProcessInfo.processInfo.systemUptime - start
                guard out.allSatisfy(\.isFinite) else { throw GraniteError.nonfiniteOutput }
                if iteration >= 3 { times[mode, default: []].append(elapsed) }
                values[mode] = out
            }
        }
        var errors: [String: Double] = [:]
        for (mode, output) in values {
            var e = 0.0, norm = 0.0
            for (x, y) in zip(output, expected) { e += pow(Double(x)-Double(y),2); norm += pow(Double(y),2) }
            errors[mode] = sqrt(e/norm)
        }
        let report: [String: Any] = ["seconds": times, "relative_rms_vs_cpu_fused": errors,
            "shared_entrypoints": shared, "prepare_seconds": prepare,
            "stream_exactly_matches_host": values["stream"] == values["host"], "fused_load_seconds": compile,
            "fused_exactly_matches_host": values["fused"] == values["host"],
            "scope": "Actual first editor layer, W8A16, padded real-speech embeddings, 1024 full key/query positions; CPU oracle runs the quantized fused graph. Three warmups, 20 alternating measurements per mode, final output readback included. Fused graph omits unused softmax merge statistics: not an isolated dispatch-cost measurement."]
        print(report)
        try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted,.sortedKeys]).write(to: URL(fileURLWithPath: args[4]))
    }
}
