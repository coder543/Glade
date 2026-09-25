import CoreAI
import Darwin
import Foundation
import os

/// Public API shape/placement experiment. Run via record_placement.py to establish
/// actual accelerator use; a preferredComputeUnitKind is insufficient evidence.
@main struct ShapeProbe {
    struct Input: Decodable { let path: String; let shape: [Int] }
    struct Case: Decodable {
        let size: Int; let input: String?; let expected: String
        let inputs: [String: Input]?; let active_positions: Int?
        let function: String?
        let asset: String?
    }
    struct Manifest: Decodable {
        let asset: String; let kind: String; let channels: Int; let depth: Int
        let cases: [Case]; let source_bytes: Int
    }
    static let signposter = OSSignposter(subsystem: "STTCoreAI", category: "ShapeProbe")
    static func main() async {
        do { try await run() }
        catch { FileHandle.standardError.write(Data((error.localizedDescription + "\n").utf8)); exit(1) }
    }
    static func run() async throws {
        setbuf(stdout, nil)
        let args = CommandLine.arguments
        guard args.count >= 3 else { throw GraniteError.invalidBundle("ShapeProbe MANIFEST OUTPUT [--frequent] [--functions NAME,NAME] [--rebuild-cache] [--trace-delay SECONDS]") }
        let url = URL(fileURLWithPath: args[1]), root = url.deletingLastPathComponent()
        let manifest = try JSONDecoder().decode(Manifest.self, from: Data(contentsOf: url))
        var cases = manifest.cases
        if let index = args.firstIndex(of: "--functions") {
            guard index + 1 < args.count else { throw GraniteError.invalidBundle("missing function list") }
            let names = Set(args[index + 1].split(separator: ",").map(String.init))
            cases = cases.filter { names.contains($0.function ?? "main") }
            guard !cases.isEmpty, names == Set(cases.map { $0.function ?? "main" }) else {
                throw GraniteError.invalidBundle("function selection does not match manifest")
            }
        }
        guard !cases.isEmpty else { throw GraniteError.invalidBundle("manifest has no cases") }
        let initialAsset = cases[0].asset ?? manifest.asset
        var options = SpecializationOptions(preferredComputeUnitKind: .neuralEngine)
        options.expectFrequentReshapes = args.contains("--frequent")
        if args.contains("--rebuild-cache") {
            for asset in Set(cases.map { $0.asset ?? manifest.asset }) {
                try AIModelCache.default.deleteEntry(for: URL(fileURLWithPath: asset), options: options)
            }
        }
        let start = ProcessInfo.processInfo.systemUptime
        let model = try await AIModel(contentsOf: URL(fileURLWithPath: initialAsset), options: options)
        print("Functions", model.functionNames)
        var models = [initialAsset: model]
        var functions: [Int: InferenceFunction] = [:], loaded: [String: InferenceFunction] = [:]
        var inputs: [Int: [String: NDArray]] = [:], references: [Int: [Float]] = [:]
        var descriptors: [String: [Int]] = [:]
        for (index, test) in cases.enumerated() {
            let name = test.function ?? (manifest.kind.contains("enumerated") ? "main_positions_\(test.size)"
                : manifest.kind.contains("multi") ? "positions_\(test.size)" : "main")
            let asset = test.asset ?? manifest.asset
            let selectedModel: AIModel
            if let existing = models[asset] { selectedModel = existing }
            else {
                selectedModel = try await AIModel(contentsOf: URL(fileURLWithPath: asset), options: options)
                models[asset] = selectedModel
            }
            let key = asset + "/" + name
            guard let fn = try loaded[key] ?? selectedModel.loadFunction(named: name) else { throw GraniteError.missingOutput(name) }
            loaded[key] = fn
            functions[index] = fn
            if case .ndArray(let descriptor) = fn.descriptor.inputDescriptor(of: test.inputs == nil ? "x" : "hidden") {
                descriptors[name] = descriptor.shape
            }
            let specs = test.inputs ?? ["x": Input(path: test.input!, shape: [1, manifest.channels, 1, test.size])]
            var arrays: [String: NDArray] = [:]
            for (key, spec) in specs {
                let data = try Data(contentsOf: root.appendingPathComponent(spec.path))
                var array = NDArray(shape: spec.shape, scalarType: .float16)
                var view = array.mutableView(as: Float16.self)
                data.withUnsafeBytes { view.copyElements(fromContentsOf: $0.bindMemory(to: Float16.self)) }
                arrays[key] = array
            }
            inputs[index] = arrays
            let expected = try Data(contentsOf: root.appendingPathComponent(test.expected))
            references[index] = expected.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        }
        let loadSeconds = ProcessInfo.processInfo.systemUptime - start
        print("Loaded", manifest.kind, "seconds", loadSeconds, "shapes", descriptors)
        if let index = args.firstIndex(of: "--trace-delay"), index + 1 < args.count {
            print("Trace ready pid", getpid())
            try await Task.sleep(for: .seconds(Double(args[index + 1])!))
        }
        var records: [[String: Any]] = []
        // First use of each shape and subsequent alternating calls are reported.
        // Keep readback/oracle work outside the prediction timer.
        for iteration in 0..<30 {
            for offset in cases.indices {
                let index = (offset + iteration) % cases.count
                let test = cases[index]
                try Task.checkCancellation()
                let label = "\(manifest.kind)-\(test.function ?? String(test.size))"
                let interval = signposter.beginInterval("Calibration graph", id: signposter.makeSignpostID(), "\(label, privacy: .public)")
                let begin = ProcessInfo.processInfo.systemUptime
                var output = try await functions[index]!.run(inputs: inputs[index]!)
                let seconds = ProcessInfo.processInfo.systemUptime - begin
                signposter.endInterval("Calibration graph", interval)
                guard let result = output.remove("output")?.ndArray else { throw GraniteError.missingOutput("output") }
                let expected = references[index]!
                let relative = result.view(as: Float16.self).withUnsafePointer { p, shape, strides -> Double in
                    precondition(shape[0] == 1 && shape[1] == manifest.channels && shape[2] == 1 && shape[3] == test.size)
                    var squaredError = 0.0, squaredNorm = 0.0
                    for c in 0..<manifest.channels { for s in 0..<(test.active_positions ?? test.size) {
                        let actual = Double(p[c * strides[1] + s * strides[3]])
                        let reference = Double(expected[c * test.size + s])
                        guard actual.isFinite else { return .infinity }
                        squaredError += pow(actual - reference, 2)
                        squaredNorm += reference * reference
                    } }
                    return sqrt(squaredError / squaredNorm)
                }
                guard relative < 0.05 else { throw GraniteError.invalidBundle("shape oracle failure: \(relative)") }
                records.append(["iteration": iteration, "size": test.size, "function": test.function ?? "main",
                                "seconds": seconds, "relative_rms_error": relative])
            }
        }
        let report: [String: Any] = ["asset": manifest.asset, "kind": manifest.kind,
            "source_bytes": manifest.source_bytes, "frequent_reshapes": options.expectFrequentReshapes,
            "load_seconds": loadSeconds, "input_descriptors": descriptors, "runs": records,
            "note": "First call retained. Case order rotates each iteration. All outputs checked against FP32 oracle; verify ANE/GPU placement with Instruments."]
        try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys]).write(to: URL(fileURLWithPath: args[2]))
        print("Validated", records.count, "predictions")
    }
}
