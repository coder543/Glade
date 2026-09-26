import CoreAI
import Darwin
import Foundation

/// One prediction with raw output and numerical errors. This intentionally
/// reports mismatches for investigation; it never qualifies a model or times
/// steady-state inference.
@main struct GraphDiagnostic {
    struct Input: Decodable { let path: String; let shape: [Int] }
    struct Manifest: Decodable {
        let asset: String
        let inputs: [String: Input]
        let expected: String
        let output_shape: [Int]
        let active_positions: Int
        let function: String?
        let output_name: String?
    }
    static func main() async {
        do { try await run() }
        catch { FileHandle.standardError.write(Data("\(error)\n".utf8)); exit(1) }
    }
    static func run() async throws {
        setbuf(stdout, nil)
        let args = CommandLine.arguments
        precondition(args.count == 3, "GraphDiagnostic MANIFEST OUTPUT_PREFIX")
        let url = URL(fileURLWithPath: args[1]), root = url.deletingLastPathComponent()
        let manifest = try JSONDecoder().decode(Manifest.self, from: Data(contentsOf: url))
        var inputs: [String: NDArray] = [:]
        for (name, spec) in manifest.inputs {
            let bytes = try Data(contentsOf: root.appendingPathComponent(spec.path))
            precondition(bytes.count == spec.shape.reduce(1, *) * 2)
            var array = NDArray(shape: spec.shape, scalarType: .float16)
            var view = array.mutableView(as: Float16.self)
            bytes.withUnsafeBytes { view.copyElements(fromContentsOf: $0.bindMemory(to: Float16.self)) }
            inputs[name] = array
        }
        let bytes = try Data(contentsOf: root.appendingPathComponent(manifest.expected))
        let expected = bytes.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        precondition(expected.count == manifest.output_shape.reduce(1, *))
        let start = ProcessInfo.processInfo.systemUptime
        let model = try await AIModel(contentsOf: URL(fileURLWithPath: manifest.asset),
            options: SpecializationOptions(preferredComputeUnitKind: .neuralEngine))
        guard let function = try model.loadFunction(named: manifest.function ?? "main") else {
            throw GraniteError.missingOutput("function")
        }
        let prepare = ProcessInfo.processInfo.systemUptime - start
        print("Prepared", prepare)
        var result = try await function.run(inputs: inputs)
        guard let output = result.remove(manifest.output_name ?? "output")?.ndArray else {
            throw GraniteError.missingOutput("output")
        }
        let actual = output.view(as: Float16.self).withUnsafePointer { p, shape, strides in
            precondition((0..<shape.count).map { shape[$0] } == manifest.output_shape)
            var values: [Float] = []
            values.reserveCapacity(expected.count)
            for b in 0..<shape[0] { for c in 0..<shape[1] { for h in 0..<shape[2] { for w in 0..<shape[3] {
                values.append(Float(p[b*strides[0]+c*strides[1]+h*strides[2]+w*strides[3]]))
            } } } }
            return values
        }
        try actual.withUnsafeBytes { try Data($0).write(to: URL(fileURLWithPath: args[2]+".f32")) }
        guard actual.allSatisfy(\.isFinite) else { throw GraniteError.nonfiniteOutput }
        let height = manifest.output_shape[2], width = manifest.output_shape[3]
        var errors = Array(repeating: 0.0, count: height), norms = errors
        for i in actual.indices where i % width < manifest.active_positions {
            let h = (i / width) % height, d = Double(actual[i]) - Double(expected[i])
            errors[h] += d*d
            norms[h] += Double(expected[i])*Double(expected[i])
        }
        let relative = zip(errors, norms).map { sqrt($0/$1) }
        let report: [String: Any] = ["diagnostic_only": true, "asset": manifest.asset,
            "prepare_seconds": prepare, "relative_rms_by_height_slice": relative,
            "finite": true, "output_shape": manifest.output_shape,
            "note": "One diagnostic prediction. No qualification decision or performance measurement."]
        try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted,.sortedKeys])
            .write(to: URL(fileURLWithPath: args[2]+".json"))
        print("Relative RMS by slice", relative)
    }
}
