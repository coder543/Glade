import CoreAI
import Darwin
import Dispatch
import Foundation
import os

/// Let synchronous compiler waits leave the width-limited cooperative pool.
/// The task group still bounds model preparations; this executor only chooses
/// where those jobs run. No private Swift or Core AI scheduling hooks are used.
final class PreparationExecutor: TaskExecutor {
    private let queue = DispatchQueue(label: "STTCoreAI.preparation-probe", attributes: .concurrent)

    func enqueue(_ executorJob: consuming ExecutorJob) {
        let job = UnownedJob(executorJob)
        queue.async { job.runSynchronously(on: self.asUnownedTaskExecutor()) }
    }
}

/// Public-API preparation concurrency probe. Compilation completes before any
/// inference begins; independent benchmark processes are run sequentially.
@main struct PreparationConcurrency {
    struct Input: Decodable { let path: String; let shape: [Int] }
    struct Manifest: Decodable {
        let base: String; let layers: Int; let inputs: [String: Input]
        let expected: String; let output_shape: [Int]
        let preparation_layers: Int?; let prediction_iterations: Int?
    }
    struct Loaded: Sendable {
        let index: Int; let function: InferenceFunction
        let started: Double; let modelReady: Double; let finished: Double
    }
    static let signposter = OSSignposter(subsystem: "STTCoreAI", category: "PreparationConcurrency")

    static func main() async {
        do { try await run() }
        catch { FileHandle.standardError.write(Data((error.localizedDescription + "\n").utf8)); exit(1) }
    }

    static func load(_ index: Int, asset: URL, origin: Double) async throws -> Loaded {
        let start = ProcessInfo.processInfo.systemUptime
        let model = try await AIModel(contentsOf: asset, options: .init(preferredComputeUnitKind: .neuralEngine))
        let ready = ProcessInfo.processInfo.systemUptime
        guard let function = try model.loadFunction(named: "main") else { throw GraniteError.missingOutput("main") }
        let finish = ProcessInfo.processInfo.systemUptime
        print("Loaded", index, "seconds", finish - start)
        return Loaded(index: index, function: function, started: start - origin,
                      modelReady: ready - origin, finished: finish - origin)
    }

    static func run() async throws {
        setbuf(stdout, nil)
        let args = CommandLine.arguments
        guard args.count >= 5, args[3] == "--concurrency", let limit = Int(args[4]), [1, 2, 4, 8, 16].contains(limit) else {
            throw GraniteError.invalidBundle("PreparationConcurrency MANIFEST OUTPUT --concurrency 1|2|4|8|16 [--executor cooperative|dispatch] [--rebuild-cache] [--trace-delay SECONDS]")
        }
        var executorName = "cooperative"
        if let i = args.firstIndex(of: "--executor") {
            guard i + 1 < args.count, ["cooperative", "dispatch"].contains(args[i + 1]) else {
                throw GraniteError.invalidBundle("invalid executor")
            }
            executorName = args[i + 1]
        }
        let executor: PreparationExecutor? = executorName == "dispatch" ? PreparationExecutor() : nil
        let url = URL(fileURLWithPath: args[1]), root = url.deletingLastPathComponent()
        let spec = try JSONDecoder().decode(Manifest.self, from: Data(contentsOf: url))
        guard spec.layers == 4 else { throw GraniteError.invalidBundle("requires four-layer fixture") }
        let count = spec.preparation_layers ?? spec.layers
        guard [4, 16].contains(count), limit <= count else { throw GraniteError.invalidBundle("invalid preparation count") }
        let iterations = spec.prediction_iterations ?? 13
        guard iterations >= 3 else { throw GraniteError.invalidBundle("need at least three checked predictions") }
        let assets = (0..<count).map { URL(fileURLWithPath: spec.base).appendingPathComponent("encoder_\($0).aimodel") }
        var inputs: [String: NDArray] = [:]
        for (name, input) in spec.inputs {
            let data = try Data(contentsOf: root.appendingPathComponent(input.path))
            guard data.count == input.shape.reduce(1, *) * 2 else { throw GraniteError.invalidBundle("input bytes") }
            var array = NDArray(shape: input.shape, scalarType: .float16)
            var view = array.mutableView(as: Float16.self)
            data.withUnsafeBytes { view.copyElements(fromContentsOf: $0.bindMemory(to: Float16.self)) }
            inputs[name] = array
        }
        let expectedData = try Data(contentsOf: root.appendingPathComponent(spec.expected))
        let expected = expectedData.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        guard expected.count == spec.output_shape.reduce(1, *) else { throw GraniteError.invalidBundle("oracle bytes") }
        if args.contains("--rebuild-cache") {
            for asset in assets {
                try AIModelCache.default.deleteEntry(for: asset, options: .init(preferredComputeUnitKind: .neuralEngine))
            }
        }
        let thermalBefore = ProcessInfo.processInfo.thermalState.rawValue
        let start = ProcessInfo.processInfo.systemUptime
        let loaded = try await withThrowingTaskGroup(of: Loaded.self) { group in
            var next = 0
            for _ in 0..<min(limit, assets.count) {
                let index = next; next += 1
                group.addTask(executorPreference: executor) { try await load(index, asset: assets[index], origin: start) }
            }
            var result: [Loaded] = []
            for try await value in group {
                result.append(value)
                if next < assets.count {
                    let index = next; next += 1
                    group.addTask(executorPreference: executor) { try await load(index, asset: assets[index], origin: start) }
                }
            }
            return result.sorted { $0.index < $1.index }
        }
        let preparation = ProcessInfo.processInfo.systemUptime - start
        let thermalAfter = ProcessInfo.processInfo.thermalState.rawValue
        var events: [(time: Double, change: Int)] = []
        for entry in loaded { events += [(entry.started, 1), (entry.finished, -1)] }
        events.sort { a, b in
            a.time == b.time ? a.change < b.change : a.time < b.time
        }
        var active = 0, maximumOverlap = 0
        for (_, change) in events { active += change; maximumOverlap = max(maximumOverlap, active) }
        print("Prepared", limit, "requested /", maximumOverlap, "overlapping loads in", preparation, "seconds")
        if let i = args.firstIndex(of: "--trace-delay"), i + 1 < args.count {
            print("Trace ready pid", getpid())
            try await Task.sleep(for: .seconds(Double(args[i + 1])!))
        }
        var records: [Double] = [], verified: [Float16]?, worstError = 0.0
        for _ in 0..<iterations {
            let scope = signposter.beginInterval("Calibration graph", id: signposter.makeSignpostID(), "prepared-\(limit, privacy: .public)")
            let begin = ProcessInfo.processInfo.systemUptime
            let stream = ComputeStream()
            var pending = inputs.mapValues(InferenceFunction.AsyncValue.init)
            var prefix: InferenceFunction.AsyncValue?, pooled: InferenceFunction.AsyncValue?
            for entry in loaded {
                let output = try entry.function.encode(inputs: pending, to: stream)
                guard let hidden = output["output"] else { throw GraniteError.missingOutput("output") }
                pending["hidden"] = hidden
                if entry.index == spec.layers - 1 { prefix = hidden }
                if let auxiliary = output["aux"] {
                    if entry.index == count - 1 { pooled = auxiliary }
                    else { pending["importance"] = auxiliary }
                }
            }
            guard let array = try await pending["hidden"]?.ndArray else { throw GraniteError.missingOutput("output array") }
            guard let prefixArray = try await prefix?.ndArray else { throw GraniteError.missingOutput("prefix array") }
            let pooledArray = try await pooled?.ndArray
            let elapsed = ProcessInfo.processInfo.systemUptime - begin
            signposter.endInterval("Calibration graph", scope)
            let actualPrefix = GraniteTileTensor(prefixArray).values
            var actual = GraniteTileTensor(array).values
            if let pooledArray { actual += GraniteTileTensor(pooledArray).values }
            guard actualPrefix.count == expected.count, actual.allSatisfy(\.isFinite), actualPrefix.allSatisfy(\.isFinite) else { throw GraniteError.nonfiniteOutput }
            if let verified {
                guard actual == verified else { throw GraniteError.invalidBundle("nondeterministic repeated output") }
            } else {
                var squaredError = 0.0, squaredNorm = 0.0
                for i in actualPrefix.indices {
                    squaredError += pow(Double(actualPrefix[i]) - Double(expected[i]), 2)
                    squaredNorm += pow(Double(expected[i]), 2)
                }
                worstError = sqrt(squaredError / squaredNorm)
                guard worstError < 0.1 else { throw GraniteError.invalidBundle("FP32 oracle error \(worstError)") }
                verified = actual
            }
            records.append(elapsed)
        }
        let output = URL(fileURLWithPath: args[2])
        let values = verified!
        try values.withUnsafeBytes { try Data($0).write(to: output.appendingPathExtension("f16")) }
        let report: [String: Any] = ["concurrency": limit, "executor": executorName,
            "maximum_overlapping_loads": maximumOverlap, "layers": spec.layers,
            "prepared_layers": count, "prediction_iterations": iterations,
            "preparation_started_uptime": start,
            "preparation_seconds": preparation, "public_cache_cleared": args.contains("--rebuild-cache"),
            "loads": loaded.map { ["index": $0.index, "start": $0.started, "model_ready": $0.modelReady, "finish": $0.finished] },
            "prediction_seconds_including_warmups": records, "relative_rms_vs_fp32": worstError,
            "thermal_before_preparation": thermalBefore, "thermal_after_preparation": thermalAfter,
            "thermal_end": ProcessInfo.processInfo.thermalState.rawValue,
            "scope": "Bounded Swift task group using public async AIModel initialization, followed by synchronous loadFunction. Wall-clock preparation includes every requested ready function. Public cache cleared only when requested; lower-level compiler caches are not controlled. Checked predictions follow preparation. The first four layers use an FP32 oracle; all prepared layers execute, propagating self-conditioning importance and retaining final pooling. Final hidden/pool output bytes allow exact cross-process comparison against serial preparation. A task count does not measure internal worker threads. Placement requires a separate trace."]
        try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys]).write(to: output)
    }
}
