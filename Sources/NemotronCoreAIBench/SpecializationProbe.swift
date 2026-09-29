import CoreAI
import Foundation
import STTCoreAI

/// Clears only these three source assets' ANE-preferred entries through the
/// public API. This does not claim to purge Apple's lower-level compiler caches.
enum SpecializationProbe {
    static func run(directory: URL, output: URL, clear: Bool, smoke: Bool) async throws {
        let options = SpecializationOptions(preferredComputeUnitKind: .neuralEngine)
        let assets = ["subsampling", "encoder", "decoder"].map {
            directory.appendingPathComponent($0 + ".aimodel")
        }
        for asset in assets {
            guard FileManager.default.fileExists(atPath: asset.path) else {
                throw GraniteError.invalidBundle("Missing \(asset.lastPathComponent)")
            }
        }
        if clear {
            for asset in assets {
                try STTModelCache.deleteEntry(for: asset, options: options)
                guard try STTModelCache.shared().model(for: asset, options: options) == nil else {
                    throw GraniteError.invalidBundle("Cache deletion did not remove \(asset.lastPathComponent)")
                }
                print("Cleared", asset.lastPathComponent)
            }
        }
        var models: [AIModel] = []
        var functions: [InferenceFunction] = []
        var rows: [[String: Any]] = []
        let start = ProcessInfo.processInfo.systemUptime
        let thermalStart = ProcessInfo.processInfo.thermalState.rawValue
        func writeReport() throws {
            let report: [String: Any] = [
                "bundle": directory.path, "cleared_public_model_cache": clear,
                "scope": "Sequential ANE-preferred specialization and loading every exported function. Public per-model cache only; lower-level compiler caches may survive.",
                "os": ProcessInfo.processInfo.operatingSystemVersionString,
                "date": Date().ISO8601Format(), "assets": rows,
                "total_preparation_seconds": rows.reduce(0) { $0 + ($1["total_seconds"] as! Double) },
                "wall_seconds": ProcessInfo.processInfo.systemUptime - start,
                "thermal_start": thermalStart, "thermal_end": ProcessInfo.processInfo.thermalState.rawValue,
                "memory": MemoryMetrics.snapshot()
            ]
            try JSONSerialization.data(withJSONObject: report, options: [.sortedKeys, .prettyPrinted])
                .write(to: output, options: .atomic)
        }
        for asset in assets {
            let assetStart = ProcessInfo.processInfo.systemUptime
            print("Preparing", asset.lastPathComponent)
            let model = try await STTModelCache.load(contentsOf: asset, options: options)
            let specialization = ProcessInfo.processInfo.systemUptime - assetStart
            var descriptors: [[String: Any]] = []
            for name in model.functionNames.sorted() {
                guard let function = try model.loadFunction(named: name) else {
                    throw GraniteError.missingOutput(name)
                }
                var inputs: [String: [Int]] = [:]
                for input in ["hidden", "mel", "encoder", "mask"] {
                    if case .ndArray(let descriptor) = function.descriptor.inputDescriptor(of: input) {
                        inputs[input] = descriptor.shape
                    }
                }
                descriptors.append(["name": name, "inputs": inputs])
                functions.append(function)
            }
            let total = ProcessInfo.processInfo.systemUptime - assetStart
            models.append(model)
            let placement = STTModelPlacement.inspect(model)
            rows.append(["asset": asset.lastPathComponent, "specialization_seconds": specialization,
                "total_seconds": total, "functions": descriptors,
                "placement": try JSONSerialization.jsonObject(with: JSONEncoder().encode(placement)),
                "memory": MemoryMetrics.snapshot()])
            try writeReport()
            print("Prepared", asset.lastPathComponent, "seconds", total, "functions", descriptors.count,
                  "placement", placement.status.rawValue)
        }
        if smoke {
            print("Preparation measurements complete; beginning untimed function smoke checks")
            for function in functions {
                var inputs: [String: NDArray] = [:]
                for name in function.descriptor.inputNames {
                    guard case .ndArray(let descriptor) = function.descriptor.inputDescriptor(of: name),
                          descriptor.scalarType == .float16 else { throw GraniteError.missingOutput(name) }
                    var array = NDArray(shape: descriptor.shape, scalarType: .float16)
                    var view = array.mutableView(as: Float16.self)
                    view.copyElements(fromContentsOf: [Float16](repeating: 0, count: descriptor.shape.reduce(1, *)))
                    inputs[name] = array
                }
                var result = try await function.run(inputs: inputs)
                for name in function.descriptor.outputNames {
                    guard let array = result.remove(name)?.ndArray else { throw GraniteError.missingOutput(name) }
                    if array.scalarType == .float16 {
                        let finite = array.view(as: Float16.self).withUnsafePointer { pointer, shape, strides in
                            var count = 1
                            for axis in shape.indices { count *= shape[axis] }
                            return (0..<count).allSatisfy { linear in
                                var index = linear, offset = 0
                                for axis in shape.indices.reversed() {
                                    offset += (index % shape[axis]) * strides[axis]; index /= shape[axis]
                                }
                                return pointer[offset].isFinite
                            }
                        }
                        guard finite else { throw GraniteError.nonfiniteOutput }
                    }
                }
                print("Smoke passed", function.descriptor.name)
            }
        }
        withExtendedLifetime((models, functions)) {}
    }
}
