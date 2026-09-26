import CoreAI
import Darwin
import Foundation
import os

/// Explicit real-hardware calibration. Validates every completed prediction;
/// source graph FLOPs are not a hardware ALU occupancy counter.
@main struct GraphCalibration {
    struct Input: Decodable { let path: String; let shape: [Int] }
    struct Manifest: Decodable {
        let asset: String
        let inputs: [String: Input]
        let expected: String
        let active_positions: Int
        let output_shape: [Int]
        let flops: Double
        let function: String?
        let output_name: String?
    }
    static let signposter = OSSignposter(subsystem: "STTCoreAI", category: "Calibration")
    static func values(_ array: NDArray) -> [Float16] {
        array.view(as: Float16.self).withUnsafePointer { p, shape, strides in
            var result: [Float16] = []
            result.reserveCapacity(shape[0] * shape[1] * shape[2] * shape[3])
            for b in 0..<shape[0] { for c in 0..<shape[1] { for h in 0..<shape[2] {
                let start = b * strides[0] + c * strides[1] + h * strides[2]
                if strides[3] == 1 { result.append(contentsOf: UnsafeBufferPointer(start: p + start, count: shape[3])) }
                else { for w in 0..<shape[3] { result.append(p[start + w * strides[3]]) } }
            } } }
            return result
        }
    }
    static func main() async {
        do { try await run() }
        catch { FileHandle.standardError.write(Data((error.localizedDescription + "\n").utf8)); exit(1) }
    }
    static func run() async throws {
        setbuf(stdout, nil)
        let args = CommandLine.arguments
        guard args.count >= 3 else { print("GraphCalibration MANIFEST OUTPUT [--trace-delay SECONDS]"); return }
        let url = URL(fileURLWithPath: args[1]), root = url.deletingLastPathComponent()
        let manifest = try JSONDecoder().decode(Manifest.self, from: Data(contentsOf: url))
        if args.contains("--delete-cache") {
            try AIModelCache.default.deleteEntries(for: URL(fileURLWithPath: manifest.asset))
            print("Deleted public calibration cache entries for", manifest.asset)
            return
        }
        var inputs: [String: NDArray] = [:]
        for (name, spec) in manifest.inputs {
            let bytes = try Data(contentsOf: root.appendingPathComponent(spec.path))
            precondition(bytes.count == spec.shape.reduce(1, *) * 2)
            var array = NDArray(shape: spec.shape, scalarType: .float16)
            var view = array.mutableView(as: Float16.self)
            bytes.withUnsafeBytes { view.copyElements(fromContentsOf: $0.bindMemory(to: Float16.self)) }
            inputs[name] = array
        }
        let expectedBytes = try Data(contentsOf: root.appendingPathComponent(manifest.expected))
        let expected = expectedBytes.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        precondition(expected.count == manifest.output_shape.reduce(1, *))
        let begin = ProcessInfo.processInfo.systemUptime
        let asset = URL(fileURLWithPath: manifest.asset)
        let options = SpecializationOptions(preferredComputeUnitKind: args.contains("--gpu") ? .gpu : .neuralEngine)
        func load() async throws -> InferenceFunction {
            let model = try await AIModel(contentsOf: asset, options: options)
            let name = manifest.function ?? "main"
            guard let fn = try model.loadFunction(named: name) else { throw GraniteError.missingOutput(name) }
            return fn
        }
        let fn: InferenceFunction
        var rebuiltCache = false
        do { fn = try await load() }
        catch let error as GraniteError { throw error }
        catch {
            try Task.checkCancellation()
            print("Rebuild public cache after load error:", error.localizedDescription)
            try AIModelCache.default.deleteEntry(for: asset, options: options)
            fn = try await load()
            rebuiltCache = true
        }
        let loadSeconds = ProcessInfo.processInfo.systemUptime - begin
        print("Loaded", loadSeconds)
        var worstError = 0.0
        var verified: [Float16]?
        var times: [Double] = [], completedTimes: [Double] = []
        func predict(measure: Bool) async throws {
            let scope = signposter.beginInterval("Calibration graph", id: signposter.makeSignpostID(), "\(root.lastPathComponent, privacy: .public)")
            let start = ProcessInfo.processInfo.systemUptime
            var result = try await fn.run(inputs: inputs)
            let predictionSeconds = ProcessInfo.processInfo.systemUptime - start
            let name = manifest.output_name ?? "output"
            guard let output = result.remove(name)?.ndArray else { throw GraniteError.missingOutput(name) }
            let actual = values(output)
            let completedSeconds = ProcessInfo.processInfo.systemUptime - start
            signposter.endInterval("Calibration graph", scope)
            precondition(actual.count == expected.count)
            let alreadyVerified = verified.map { previous in
                actual.withUnsafeBytes { a in previous.withUnsafeBytes { b in memcmp(a.baseAddress!, b.baseAddress!, a.count) == 0 } }
            } ?? false
            if !alreadyVerified {
                guard actual.allSatisfy(\.isFinite) else { throw GraniteError.nonfiniteOutput }
                var error = 0.0, norm = 0.0
                let width = manifest.output_shape[3]
                for i in actual.indices where i % width < manifest.active_positions {
                    let e = Double(actual[i]) - Double(expected[i])
                    error += e * e; norm += Double(expected[i]) * Double(expected[i])
                }
                guard norm > 0 else { throw GraniteError.invalidBundle("zero calibration reference") }
                let relative = sqrt(error / norm)
                guard relative < 0.1 else { throw GraniteError.invalidBundle("calibration relative RMS error \(relative)") }
                worstError = max(worstError, relative)
                verified = actual
            }
            if measure { times.append(predictionSeconds); completedTimes.append(completedSeconds) }
        }
        for _ in 0..<3 { try await predict(measure: false) }
        if let i = args.firstIndex(of: "--trace-delay"), i + 1 < args.count {
            print("Trace ready pid", getpid())
            try await Task.sleep(for: .seconds(Double(args[i + 1])!))
        }
        let thermal = ProcessInfo.processInfo.thermalState.rawValue
        let sustainedStart = ProcessInfo.processInfo.systemUptime
        repeat { try await predict(measure: true) } while times.count < 30 || ProcessInfo.processInfo.systemUptime - sustainedStart < 5
        let sustainedSeconds = ProcessInfo.processInfo.systemUptime - sustainedStart
        let sorted = times.sorted(), completed = completedTimes.sorted()
        let median = sorted[sorted.count / 2], completeMedian = completed[completed.count / 2]
        let report: [String: Any] = ["asset": manifest.asset, "load_seconds": loadSeconds,
            "preferred_compute_unit": args.contains("--gpu") ? "gpu" : "neuralEngine",
            "rebuilt_cache_after_load_error": rebuiltCache,
            "prediction_seconds": times, "prediction_plus_readback_seconds": completedTimes,
            "median_seconds": median, "median_plus_readback_seconds": completeMedian,
            "dense_tflops": manifest.flops / median / 1e12,
            "dense_tflops_including_readback": manifest.flops / completeMedian / 1e12,
            "sustained_seconds_including_validation": sustainedSeconds,
            "sustained_tflops_including_validation": manifest.flops * Double(times.count) / sustainedSeconds / 1e12,
            "worst_relative_rms_error": worstError, "successful_validated_calls": times.count + 3,
            "thermal_start": thermal, "thermal_end": ProcessInfo.processInfo.thermalState.rawValue,
            "scope": "Three warmups, at least 30 measurements and five seconds. Every prediction must bit-match a validated output or pass the independent numerical oracle and finite check, outside the prediction/readback timer. FLOPs count source dense matrix work; verify placement separately."]
        try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted,.sortedKeys]).write(to: URL(fileURLWithPath: args[2]))
        print("Median", median, "TFLOP/s", manifest.flops / median / 1e12, "relative error", worstError)
    }
}
