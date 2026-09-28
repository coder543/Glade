import CoreAI
import Foundation
import Darwin

@main struct JointProbe {
    static func main() async throws {
        setbuf(stdout, nil)
        let root = URL(filePath: CommandLine.arguments[1])
        var input = NDArray(shape: [1,640,1,14], scalarType: .float16)
        let data = try Data(contentsOf: root.appendingPathComponent("joint.f16"))
        var view = input.mutableView(as: Float16.self)
        data.withUnsafeBytes { view.copyElements(fromContentsOf: $0.bindMemory(to: Float16.self)) }
        let start = ProcessInfo.processInfo.systemUptime
        let model = try await AIModel(contentsOf: root.appendingPathComponent("joint.aimodel"),
            options: SpecializationOptions(preferredComputeUnitKind: .neuralEngine))
        let function = try model.loadFunction(named: "main")!
        let prepare = ProcessInfo.processInfo.systemUptime-start
        let expected = try Data(contentsOf: root.appendingPathComponent("expected-ids.i64"))
            .withUnsafeBytes { Array($0.bindMemory(to: Int64.self)) }
        var times: [Double] = [], tokens: [Int] = []
        for run in 0..<101 {
            let begin = ProcessInfo.processInfo.systemUptime
            var result = try await function.run(inputs: ["joint":input])
            let output = result.remove("token")!.ndArray!
            tokens = output.view(as: Float16.self).withUnsafePointer { p, _, s in
                (0..<14).map { Int(p[$0*s[3]])*2048+Int(p[s[1]+$0*s[3]]) }
            }
            let elapsed = ProcessInfo.processInfo.systemUptime-begin
            if run > 0 { times.append(elapsed) }
            precondition(tokens == expected.map(Int.init), "FP16 token mismatch on diagnostic input")
        }
        let report: [String:Any] = ["prepare_seconds":prepare, "median_seconds":times.sorted()[times.count/2],
            "times":times, "tokens":tokens, "expected":expected, "placement_verified":false]
        try JSONSerialization.data(withJSONObject: report,options:[.prettyPrinted,.sortedKeys])
            .write(to:root.appendingPathComponent("probe.json"))
        print("Prepare",prepare,"median ms",times.sorted()[times.count/2]*1000)
    }
}
