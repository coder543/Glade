import CoreAI
import Foundation
@main struct ShapeCost {
    static func main() async throws {
        setbuf(stdout, nil)
        let url = URL(fileURLWithPath: CommandLine.arguments[1])
        let clock = ContinuousClock()
        let start = clock.now
        let model = try await AIModel(contentsOf: url, options: .init(preferredComputeUnitKind: .neuralEngine))
        let loaded = start.duration(to: clock.now)
        let seconds = Double(loaded.components.seconds) + Double(loaded.components.attoseconds) / 1e18
        print("LOAD", model.functionNames.count, seconds)
        for name in model.functionNames {
            let begin = clock.now
            guard try model.loadFunction(named: name) != nil else { fatalError("Missing function") }
            print("FUNCTION", name, begin.duration(to: clock.now))
        }
        let report: [String: Any] = ["asset": url.path, "functions": model.functionNames, "load_seconds": seconds,
            "scope": "First load in this process cache; private driver caches are not purged. No inference."]
        try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys]).write(to: url.deletingLastPathComponent().appendingPathComponent("compile.json"))
    }
}
