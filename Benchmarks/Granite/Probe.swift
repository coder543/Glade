import CoreAI
import Darwin
import Foundation

/// Generic native FP16 probe for comparing exported entry points and tracing
/// placement independently of the Python runtime bindings.
@main struct ModelProbe {
    struct Input: Decodable { let path: String; let shape: [Int] }
    struct Case: Decodable { let function: String; let inputs: [String: Input] }
    struct Manifest: Decodable { let asset: String; let cases: [Case] }

    static func main() async {
        do { try await run() }
        catch {
            FileHandle.standardError.write(Data((error.localizedDescription + "\n").utf8))
            exit(EXIT_FAILURE)
        }
    }

    static func run() async throws {
        guard CommandLine.arguments.count == 2 else {
            print("Usage: granite-shape-probe inputs.json")
            return
        }
        let url = URL(fileURLWithPath: CommandLine.arguments[1])
        let root = url.deletingLastPathComponent()
        let manifest = try JSONDecoder().decode(Manifest.self, from: Data(contentsOf: url))
        let clock = ContinuousClock()
        let start = clock.now
        let model = try await AIModel(contentsOf: URL(fileURLWithPath: manifest.asset),
                                      options: SpecializationOptions(preferredComputeUnitKind: .neuralEngine))
        print("Functions: \(model.functionNames), load: \(seconds(start.duration(to: clock.now)))s")
        var records: [[String: Any]] = []
        for entry in manifest.cases {
            guard let function = try model.loadFunction(named: entry.function) else {
                throw NSError(domain: "Probe", code: 1, userInfo: [NSLocalizedDescriptionKey: "Missing function"])
            }
            var inputs: [String: NDArray] = [:]
            for (name, descriptor) in entry.inputs {
                let data = try Data(contentsOf: root.appendingPathComponent(descriptor.path))
                precondition(data.count == descriptor.shape.reduce(1, *) * 2)
                var array = NDArray(shape: descriptor.shape, scalarType: .float16)
                var view = array.mutableView(as: Float16.self)
                data.withUnsafeBytes { view.copyElements(fromContentsOf: $0.bindMemory(to: Float16.self)) }
                inputs[name] = array
            }
            var times: [Double] = []
            for index in 0..<11 {
                let start = clock.now
                var result = try await function.run(inputs: inputs)
                let elapsed = seconds(start.duration(to: clock.now))
                if index > 0 { times.append(elapsed) }
                if index == 10, let output = result.remove("output")?.ndArray {
                    let values = output.view(as: Float16.self).withUnsafePointer { pointer, shape, strides in
                        var result: [Float16] = []
                        for b in 0..<shape[0] { for c in 0..<shape[1] { for h in 0..<shape[2] { for w in 0..<shape[3] {
                            result.append(pointer[b*strides[0] + c*strides[1] + h*strides[2] + w*strides[3]])
                        }}}}
                        return result
                    }
                    try values.withUnsafeBytes { try Data($0).write(to: root.appendingPathComponent(entry.function + "-swift.f16")) }
                }
            }
            print(entry.function, times)
            records.append(["function": entry.function, "seconds": times])
        }
        let report = try JSONSerialization.data(withJSONObject: records, options: [.prettyPrinted, .sortedKeys])
        try report.write(to: root.appendingPathComponent("swift-results.json"))
    }

    static func seconds(_ value: Duration) -> Double {
        Double(value.components.seconds) + Double(value.components.attoseconds) / 1e18
    }
}
