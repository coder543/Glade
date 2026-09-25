import CoreAI
import Darwin
import Foundation

@main struct MemoryProbe {
    static func main() async throws {
        let model = try await AIModel(contentsOf: URL(fileURLWithPath: CommandLine.arguments[1]),
                                      options: SpecializationOptions(preferredComputeUnitKind: .neuralEngine))
        let fn = try model.loadFunction(named: "main")!
        var inputs: [String: NDArray] = [:]
        for (name, shape) in ["query": [1,2048,1,1024], "key": [1,512,1,512],
                              "value": [1,512,1,512], "mask": [1,512,1,1]] {
            var array = NDArray(shape: shape, scalarType: .float16)
            var view = array.mutableView(as: Float16.self)
            view.copyElements(fromContentsOf: [Float16](repeating: 0, count: shape.reduce(1, *)))
            inputs[name] = array
        }
        var records: [[String: Any]] = []
        for index in 0..<401 {
            var result = try await fn.run(inputs: inputs)
            let value = result.remove("output")!.ndArray!
            let first = value.view(as: Float16.self).withUnsafePointer { p, _, _ in Float(p[0]) }
            if index % 25 == 0 {
                var usage = rusage_info_v0()
                let status = withUnsafeMutablePointer(to: &usage) { p in
                    p.withMemoryRebound(to: rusage_info_t?.self, capacity: 1) { proc_pid_rusage(getpid(), RUSAGE_INFO_V0, $0) }
                }
                precondition(status == 0)
                let record: [String: Any] = ["iteration": index, "footprint_bytes": usage.ri_phys_footprint,
                                              "resident_bytes": usage.ri_resident_size, "first": first]
                records.append(record)
                print(record)
                fflush(stdout)
                precondition(usage.ri_phys_footprint < 3_000_000_000)
            }
        }
        try JSONSerialization.data(withJSONObject: records, options: [.prettyPrinted, .sortedKeys])
            .write(to: URL(fileURLWithPath: CommandLine.arguments[2]))
    }
}
