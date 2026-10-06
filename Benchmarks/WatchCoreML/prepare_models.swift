// Explicit real-model experiment, never part of the app or routine tests.
// swiftc -O -parse-as-library prepare_models.swift -o /tmp/prepare-coreml-models
// /tmp/prepare-coreml-models manifest.json result.json
import CoreML
import CryptoKit
import Foundation

private struct Manifest: Decodable, Sendable {
    struct Tensor: Decodable, Sendable {
        var file: String
        var shape: [Int]
        var timeMajorPositions: Int?
    }
    struct Graph: Decodable, Sendable {
        var name: String
        var path: String
        var inputs: [String: Tensor]?
        var outputs: [String: Tensor]?
    }
    var strategy: String
    var concurrency: Int
    var inspectComputePlan: Bool?
    var warmIterations: Int?
    var graphs: [Graph]
}

private struct Result: Encodable {
    struct Graph: Encodable {
        var name: String
        var loadSeconds: Double
        var firstPredictionSeconds: Double?
        var medianPredictionSeconds: Double?
        var relativeRMS: [String: Double]?
        var outputSHA256: [String: String]?
        var preferredOperatorCounts: [String: Int]?
        var estimatedCostByDevice: [String: Double]?
    }
    var strategy: String
    var concurrency: Int
    var loadWallSeconds: Double
    var graphs: [Graph]
}

// The immutable handle crosses the loading task boundary, then prediction is
// serial for each graph. Input/output MLMultiArrays never cross that boundary.
private final class Loaded: @unchecked Sendable {
    let model: MLModel
    let seconds: Double
    init(model: MLModel, seconds: Double) { self.model = model; self.seconds = seconds }
}

@main
private struct PreparationBenchmark {
    static func load(_ graph: Manifest.Graph, strategy: String) async throws -> Loaded {
        let configuration = MLModelConfiguration()
        configuration.computeUnits = .cpuAndNeuralEngine
        configuration.optimizationHints.specializationStrategy =
            strategy == "fastPrediction" ? .fastPrediction : .default
        let started = ProcessInfo.processInfo.systemUptime
        let model = try await MLModel.load(contentsOf: URL(filePath: graph.path), configuration: configuration)
        let seconds = ProcessInfo.processInfo.systemUptime - started
        print("Loaded \(graph.name): \(seconds)s")
        fflush(nil)
        return Loaded(model: model, seconds: seconds)
    }

    @MainActor
    static func main() async throws {
        guard CommandLine.arguments.count == 3 else {
            throw NSError(domain: "PreparationBenchmark", code: 1,
                userInfo: [NSLocalizedDescriptionKey: "Expected manifest.json result.json"])
        }
        let manifest = try JSONDecoder().decode(Manifest.self,
            from: Data(contentsOf: URL(filePath: CommandLine.arguments[1])))
        guard ["default", "fastPrediction"].contains(manifest.strategy),
            (1...4).contains(manifest.concurrency), (1...1000).contains(manifest.warmIterations ?? 11), !manifest.graphs.isEmpty,
            Set(manifest.graphs.map(\.name)).count == manifest.graphs.count else {
            throw NSError(domain: "PreparationBenchmark", code: 2)
        }
        let started = ProcessInfo.processInfo.systemUptime
        let loaded = try await withThrowingTaskGroup(of: (Int, Loaded).self) { group in
            var next = 0
            var models: [Int: Loaded] = [:]
            while next < min(manifest.concurrency, manifest.graphs.count) {
                let index = next
                group.addTask { (index, try await load(manifest.graphs[index], strategy: manifest.strategy)) }
                next += 1
            }
            while let (index, model) = try await group.next() {
                models[index] = model
                if next < manifest.graphs.count {
                    let index = next
                    group.addTask { (index, try await load(manifest.graphs[index], strategy: manifest.strategy)) }
                    next += 1
                }
            }
            return models
        }
        let wall = ProcessInfo.processInfo.systemUptime - started
        var rows: [Result.Graph] = []
        for (index, graph) in manifest.graphs.enumerated() {
            guard let handle = loaded[index] else { throw NSError(domain: "PreparationBenchmark", code: 3) }
            var row = Result.Graph(name: graph.name, loadSeconds: handle.seconds)
            if let inputs = graph.inputs, let outputs = graph.outputs {
                var arrays: [String: MLMultiArray] = [:]
                for (name, tensor) in inputs {
                    let values = try floats(tensor)
                    let array = try MLMultiArray(shape: tensor.shape.map(NSNumber.init), dataType: .float16)
                    for i in values.indices { array[i] = NSNumber(value: values[i]) }
                    arrays[name] = array
                }
                let features = try MLDictionaryFeatureProvider(dictionary: arrays)
                let firstStart = ProcessInfo.processInfo.systemUptime
                let prediction = try await handle.model.prediction(from: features)
                row.firstPredictionSeconds = ProcessInfo.processInfo.systemUptime - firstStart
                var errors: [String: Double] = [:]
                var hashes: [String: String] = [:]
                for (name, tensor) in outputs {
                    let expected = try floats(tensor)
                    guard let actual = prediction.featureValue(for: name)?.multiArrayValue,
                        actual.shape.map(\.intValue) == tensor.shape else {
                        throw NSError(domain: "PreparationBenchmark", code: 4)
                    }
                    var numerator = 0.0, denominator = 0.0
                    var actualValues: [Float] = []
                    actualValues.reserveCapacity(expected.count)
                    for i in expected.indices {
                        let value: Double
                        if tensor.timeMajorPositions != nil {
                            let channels = tensor.shape[1], subframes = tensor.shape[2]
                            let t = i / (channels * subframes), h = (i / channels) % subframes
                            value = actual[[0, i % channels, h, t].map(NSNumber.init)].doubleValue
                        } else {
                            value = actual[i].doubleValue
                        }
                        let target = Double(expected[i])
                        guard value.isFinite else { throw NSError(domain: "PreparationBenchmark", code: 5) }
                        actualValues.append(Float(value))
                        numerator += (value - target) * (value - target)
                        denominator += target * target
                    }
                    errors[name] = sqrt(numerator / max(denominator, 1e-20))
                    hashes[name] = actualValues.withUnsafeBytes {
                        SHA256.hash(data: Data($0)).map { String(format: "%02x", $0) }.joined()
                    }
                }
                row.relativeRMS = errors
                row.outputSHA256 = hashes
                var times: [Double] = []
                for _ in 0..<(manifest.warmIterations ?? 11) {
                    let start = ProcessInfo.processInfo.systemUptime
                    _ = try await handle.model.prediction(from: features)
                    times.append(ProcessInfo.processInfo.systemUptime - start)
                }
                row.medianPredictionSeconds = times.sorted()[times.count / 2]
            }
            if manifest.inspectComputePlan == true {
                let plan = try await computePlan(graph, strategy: manifest.strategy)
                row.preferredOperatorCounts = plan.counts
                row.estimatedCostByDevice = plan.costs
            }
            rows.append(row)
        }
        let result = Result(strategy: manifest.strategy, concurrency: manifest.concurrency,
            loadWallSeconds: wall, graphs: rows)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(result).write(to: URL(filePath: CommandLine.arguments[2]), options: .atomic)
        print("Load wall time: \(wall)s; results: \(CommandLine.arguments[2])")
    }

    static func floats(_ tensor: Manifest.Tensor) throws -> [Float] {
        let data = try Data(contentsOf: URL(filePath: tensor.file))
        guard tensor.shape.count == 4, tensor.shape.allSatisfy({ $0 > 0 }) else {
            throw NSError(domain: "PreparationBenchmark", code: 6)
        }
        let count = tensor.timeMajorPositions.map { $0 * tensor.shape[1] * tensor.shape[2] }
            ?? tensor.shape.reduce(1, *)
        guard tensor.timeMajorPositions.map({ (1...tensor.shape[3]).contains($0) }) ?? true,
            data.count == count * 4 else {
            throw NSError(domain: "PreparationBenchmark", code: 6)
        }
        return data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    }

    private struct PlanSummary: Sendable {
        var counts: [String: Int] = [:]
        var costs: [String: Double] = [:]
    }

    // A public estimated execution plan, not a trace of executed placement.
    private static func computePlan(_ graph: Manifest.Graph, strategy: String) async throws -> PlanSummary {
        let configuration = MLModelConfiguration()
        configuration.computeUnits = .cpuAndNeuralEngine
        configuration.optimizationHints.specializationStrategy =
            strategy == "fastPrediction" ? .fastPrediction : .default
        let plan = try await MLComputePlan.load(contentsOf: URL(filePath: graph.path), configuration: configuration)
        var summary = PlanSummary()
        func visit(_ block: MLModelStructure.Program.Block) {
            for operation in block.operations {
                if let usage = plan.deviceUsage(for: operation) {
                    let device: String
                    switch usage.preferred {
                    case .cpu: device = "cpu"
                    case .gpu: device = "gpu"
                    case .neuralEngine: device = "ane"
                    @unknown default: device = "unknown"
                    }
                    summary.counts[device + "/" + operation.operatorName, default: 0] += 1
                    summary.costs[device, default: 0] += plan.estimatedCost(of: operation)?.weight ?? 0
                }
                for block in operation.blocks { visit(block) }
            }
        }
        guard case .program(let program) = plan.modelStructure else {
            throw NSError(domain: "PreparationBenchmark", code: 7)
        }
        for function in program.functions.values { visit(function.block) }
        return summary
    }
}
