import CoreAI
import CoreML
import CryptoKit
import Foundation
@testable import STTCoreAI
import Synchronization

extension DeviceBenchmark {
    /// Probe a single asset using public device discovery and specialization.
    /// Shared-group sources are read-only; no existing cache is invalidated.
    static func runComputeProbe(progress: @escaping @Sendable (String) async -> Void) async throws -> String {
        guard let relative = option("--probe-asset"),
              !relative.split(separator: "/", omittingEmptySubsequences: false)
                .contains(where: { $0.isEmpty || $0 == "." || $0 == ".." }) else {
            throw GraniteError.invalidBundle("Pass --probe-asset relative to Documents")
        }
        let preference = option("--probe-compute-unit") ?? "neuralEngine"
        let kind: ComputeUnitKind? = switch preference {
        case "default": nil
        case "cpu": .cpu
        case "gpu": .gpu
        case "neuralEngine": .neuralEngine
        default: throw GraniteError.invalidBundle("Invalid probe compute unit")
        }
        let options = kind.map { SpecializationOptions(preferredComputeUnitKind: $0) } ?? .default
        let iterations = Int(option("--probe-iterations") ?? "1") ?? 0
        guard (1...1_000).contains(iterations) else {
            throw GraniteError.invalidBundle("--probe-iterations must be between 1 and 1000")
        }
        let sourceRoot: URL
        if ProcessInfo.processInfo.arguments.contains("--probe-group-asset") {
            guard let group = FileManager.default.containerURL(forSecurityApplicationGroupIdentifier: "group.zeropascals.Models") else {
                throw GraniteError.invalidBundle("benchmark shared model group unavailable")
            }
            sourceRoot = group
        } else { sourceRoot = URL.documentsDirectory }
        let sourceAsset = sourceRoot.appendingPathComponent(relative)
        var asset = sourceAsset
        var staging: URL?
        if ProcessInfo.processInfo.arguments.contains("--probe-fresh-copy") {
            let directory = URL.documentsDirectory.appendingPathComponent("PreparationProbe-" + UUID().uuidString)
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            staging = directory
            asset = directory.appendingPathComponent(sourceAsset.lastPathComponent)
            do { try FileManager.default.copyItem(at: sourceAsset, to: asset) }
            catch { try? FileManager.default.removeItem(at: directory); throw error }
        }
        defer { if let staging { try? FileManager.default.removeItem(at: staging) } }
        let strategy = option("--probe-coreml-strategy") ?? "fastPrediction"
        guard ["default", "fastPrediction"].contains(strategy) else {
            throw GraniteError.invalidBundle("--probe-coreml-strategy must be default or fastPrediction")
        }
        struct Fixtures: Decodable {
            struct Output: Decodable { let file: String; let categorical: Bool }
            let inputs: [String: String]
            let outputs: [String: Output]
        }
        let fixtureDirectory = option("--probe-fixtures").map { URL.documentsDirectory.appendingPathComponent($0) }
        let fixtures = try fixtureDirectory.map {
            try JSONDecoder().decode(Fixtures.self, from: Data(contentsOf: $0.appendingPathComponent("fixtures.json")))
        }
        let output = URL.documentsDirectory.appendingPathComponent(option("--output") ?? "compute-probe.json")
        let available = ComputeUnitKind.availableKinds.map { String(describing: $0) }.sorted()
        var devices: [[String: Any]] = []
        for device in MLComputeDevice.allComputeDevices {
            var row: [String: Any] = ["description": device.description]
            if case .neuralEngine(let ane) = device { row["core_count"] = ane.totalCoreCount }
            devices.append(row)
        }
        var report: [String: Any] = ["asset": relative, "preferred_compute_unit": preference,
            "device_architecture": AIModel.deviceArchitectureName,
            "coreai_available_compute_units": available, "coreml_all_compute_devices": devices,
            "coreml_available_compute_devices": MLModel.availableComputeDevices.map(\.description),
            "physical_memory_bytes": ProcessInfo.processInfo.physicalMemory,
            "coreml_specialization_strategy": strategy, "fresh_source_path": staging != nil,
            "complete": false, "success": false]
        try write(report, to: output)
        print("Compute probe:", relative, "preference", preference, "Core AI devices", available)
        print("Core ML devices:", devices)
        await progress("Probing \(relative)\nCore AI: \(available.joined(separator: ", "))")
        let start = ProcessInfo.processInfo.systemUptime
        var phase = "specializing"
        do {
            if asset.pathExtension == "mlmodelc" {
                let config = MLModelConfiguration()
                config.computeUnits = preference == "cpu" ? .cpuOnly : .cpuAndNeuralEngine
                config.optimizationHints.specializationStrategy = strategy == "default" ? .default : .fastPrediction
                // watchOS requires compilation before deployment.
                let compiled = asset
                let model = try MLModel(contentsOf: compiled, configuration: config)
                report["specialization_seconds"] = ProcessInfo.processInfo.systemUptime - start
                var operations: [[String: Any]] = []
                if !ProcessInfo.processInfo.arguments.contains("--probe-skip-plan") {
                    let plan = try await MLComputePlan.load(contentsOf: compiled, configuration: config)
                    if case .program(let program) = plan.modelStructure {
                        for function in program.functions.values {
                            for operation in function.block.operations {
                                if let usage = plan.deviceUsage(for: operation) {
                                    operations.append(["operation": operation.operatorName,
                                        "preferred": usage.preferred.description,
                                        "supported": usage.supported.map(\.description)])
                                }
                            }
                        }
                    }
                    if case .neuralNetwork(let network) = plan.modelStructure {
                        for layer in network.layers {
                            if let usage = plan.deviceUsage(for: layer) {
                                operations.append(["operation": layer.type, "preferred": usage.preferred.description,
                                    "supported": usage.supported.map(\.description)])
                            }
                        }
                    }
                }
                report["coreml_compute_plan"] = operations
                report["compute_plan_queried"] = !ProcessInfo.processInfo.arguments.contains("--probe-skip-plan")
                phase = "predicting validated Core ML control"
                var inputValues: [String: MLFeatureValue] = [:]
                for (name, description) in model.modelDescription.inputDescriptionsByName {
                    guard let constraint = description.multiArrayConstraint else {
                        throw GraniteError.invalidBundle("Core ML probe input shape missing")
                    }
                    let input = try MLMultiArray(shape: constraint.shape, dataType: constraint.dataType)
                    if let fixtures, let fixtureDirectory {
                        guard let file = fixtures.inputs[name] else { throw GraniteError.missingOutput(name) }
                        let values = try ParakeetFeatures.floats(fixtureDirectory.appendingPathComponent(file))
                        guard values.count == input.count else { throw GraniteError.invalidBundle("Fixture input size mismatch") }
                        for index in 0..<input.count { input[index] = NSNumber(value: values[index]) }
                    } else {
                        guard name == "x" else { throw GraniteError.invalidBundle("Pass --probe-fixtures for this model") }
                        for index in 0..<input.count { input[index] = 1 }
                    }
                    inputValues[name] = MLFeatureValue(multiArray: input)
                }
                let provider = try MLDictionaryFeatureProvider(dictionary: inputValues)
                let expected = try fixtures?.outputs.mapValues { specification in
                    try ParakeetFeatures.floats(fixtureDirectory!.appendingPathComponent(specification.file))
                }
                var durations: [Double] = []
                var validation: [[String: Any]] = []
                for _ in 0..<iterations {
                    let scope = signposter.beginInterval("Core ML control", id: signposter.makeSignpostID())
                    let began = ProcessInfo.processInfo.systemUptime
                    let prediction: any MLFeatureProvider
                    do {
                        prediction = try await model.prediction(from: provider)
                    } catch {
                        signposter.endInterval("Core ML control", scope)
                        throw error
                    }
                    durations.append(ProcessInfo.processInfo.systemUptime - began)
                    signposter.endInterval("Core ML control", scope)
                    var metrics: [String: Any] = [:]
                    for name in prediction.featureNames {
                        guard let values = prediction.featureValue(for: name)?.multiArrayValue else {
                            throw GraniteError.missingOutput("Core ML probe output")
                        }
                        if let expected, let target = expected[name], let specification = fixtures?.outputs[name] {
                            guard values.count == target.count else { throw GraniteError.invalidBundle("Fixture output size mismatch") }
                            let actual = (0..<values.count).map { values[$0].floatValue }
                            guard actual.allSatisfy(\.isFinite) else { throw GraniteError.nonfiniteOutput }
                            if specification.categorical {
                                guard actual.allSatisfy({ $0 >= 0 && $0 <= 1024 && $0.rounded() == $0 }) else {
                                    throw GraniteError.invalidBundle("Invalid CTC IDs")
                                }
                                metrics[name] = ["different_frames": zip(actual, target).filter { $0 != $1 }.count,
                                                 "frame_ids": actual.map(Int.init)]
                            } else {
                                let error = zip(actual, target).reduce(0.0) { $0 + pow(Double($1.0)-Double($1.1), 2) }
                                let norm = target.reduce(0.0) { $0 + pow(Double($1), 2) }
                                let relative = sqrt(error / max(norm, 1e-30))
                                let hash = actual.withUnsafeBytes {
                                    SHA256.hash(data: Data($0)).map { String(format: "%02x", $0) }.joined()
                                }
                                metrics[name] = ["relative_rms": relative, "output_sha256": hash]
                                guard relative < 0.1 else { throw GraniteError.invalidBundle("Encoder fixture numerical mismatch: \(relative)") }
                            }
                        } else {
                            guard fixtures == nil, name == "y",
                                  (0..<values.count).allSatisfy({ values[$0].floatValue == 1.125 }) else {
                                report["output_correct"] = false
                                throw GraniteError.invalidBundle("Core ML probe output mismatch")
                            }
                        }
                    }
                    validation.append(metrics)
                }
                report["prediction_seconds"] = durations
                report["output_validation"] = validation
                report["validated_predictions"] = iterations
                report["output_correct"] = true
                report["success"] = true
            } else {
                let model = try await AIModel.specialize(contentsOf: asset, options: options,
                    cache: .default, cachePolicy: .default)
                report["specialization_seconds"] = ProcessInfo.processInfo.systemUptime - start
                report["placement"] = try JSONSerialization.jsonObject(with: JSONEncoder().encode(STTModelPlacement.inspect(model)))
                let names = model.functionNames.sorted()
                phase = "loading functions"
                for name in names {
                    guard let function = try model.loadFunction(named: name) else { throw GraniteError.missingOutput(name) }
                    withExtendedLifetime(function) {}
                }
                report["functions"] = names
                report["success"] = true
            }
        } catch {
            report["failed_phase"] = phase
            report["error"] = CoreAIModelAsset.diagnosticDescription(error)
            report["error_user_info"] = String(reflecting: (error as NSError).userInfo)
            print("Compute probe failure:", report["error"]!)
        }
        report["complete"] = true
        report["elapsed_seconds"] = ProcessInfo.processInfo.systemUptime - start
        report["lifecycle"] = lifecycleReport(from: start, to: ProcessInfo.processInfo.systemUptime)
        report["memory"] = memorySnapshot()
        try write(report, to: output)
        return "Compute probe complete: success=\(report["success"]!)"
    }

    /// Compare caches against the identical installed source asset. This probe
    /// never removes models, invalidates cache entries, or retries automatically.
    static func runCacheProbe(progress: @escaping @Sendable (String) async -> Void) async throws -> String {
        guard let mode = option("--cache-probe"), ["private", "shared"].contains(mode),
              let relative = option("--group-asset"),
              !relative.split(separator: "/", omittingEmptySubsequences: false)
                .contains(where: { $0.isEmpty || $0 == "." || $0 == ".." }),
              let group = FileManager.default.containerURL(forSecurityApplicationGroupIdentifier: "group.zeropascals.Models")
        else { throw GraniteError.invalidBundle("Pass --cache-probe private|shared and --group-asset PATH") }
        var asset = group.appendingPathComponent(relative).resolvingSymlinksInPath()
        guard asset.path.hasPrefix(group.resolvingSymlinksInPath().path + "/"),
              FileManager.default.fileExists(atPath: asset.path) else {
            throw GraniteError.invalidBundle("Probe source is missing or outside the shared group")
        }
        if ProcessInfo.processInfo.arguments.contains("--copy-probe-source") {
            let directory = URL.documentsDirectory.appendingPathComponent("CacheProbe-\(UUID().uuidString)")
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            let copy = directory.appendingPathComponent(asset.lastPathComponent)
            try FileManager.default.copyItem(at: asset, to: copy)
            asset = copy
        }
        let cache: AIModelCache
        if mode == "shared" {
            guard let shared = AIModelCache(appGroup: "group.zeropascals.Models") else {
                throw GraniteError.invalidBundle("Core AI could not open the entitled shared cache")
            }
            cache = shared
        } else { cache = .default }
        let output = URL.documentsDirectory.appendingPathComponent(option("--output") ?? "cache-probe.json")
        var hash = SHA256()
        var bytes = 0
        var sources: [[String: Any]] = []
        let files = FileManager.default.enumerator(at: asset, includingPropertiesForKeys: [.isRegularFileKey])
        let urls = (files?.allObjects as? [URL] ?? []).sorted { $0.path < $1.path }
        for url in urls where try url.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile == true {
            let file = try FileHandle(forReadingFrom: url)
            defer { try? file.close() }
            var fileHash = SHA256()
            var fileBytes = 0
            while true {
                let count = try autoreleasepool {
                    guard let data = try file.read(upToCount: 4 * 1024 * 1024), !data.isEmpty else { return 0 }
                    fileHash.update(data: data)
                    return data.count
                }
                if count == 0 { break }
                fileBytes += count
            }
            let name = String(url.path.dropFirst(asset.path.count + 1))
            let digest = fileHash.finalize().map { String(format: "%02x", $0) }.joined()
            hash.update(data: Data("\(name)\0\(digest)\n".utf8))
            bytes += fileBytes
            sources.append(["path": name, "bytes": fileBytes, "sha256": digest])
        }
        guard !sources.isEmpty else { throw GraniteError.invalidBundle("Probe source package is empty") }
        let digest = hash.finalize().map { String(format: "%02x", $0) }.joined()
        let started = ProcessInfo.processInfo.systemUptime
        let phase = Mutex("specializing")
        var report: [String: Any] = ["cache": mode, "asset": relative, "source_bytes": bytes,
            "source_location": asset.path,
            "source_fingerprint": digest, "source_files": sources, "host_build_configuration": hostBuildConfiguration,
            "cache_policy": "default", "preferred_compute_unit": "neuralEngine",
            "started": Date().ISO8601Format(), "complete": false, "success": false]
        try write(report, to: output)
        print("Cache probe \(mode): \(asset.lastPathComponent), \(bytes) bytes, SHA256 \(digest)")
        let heartbeat = Task {
            while !Task.isCancelled {
                let current = phase.withLock { $0 }
                let message = "Cache probe \(mode): \(current), \(Int(ProcessInfo.processInfo.systemUptime - started)) s, \(footprint() / 1_000_000) MB"
                print(message)
                await progress(message)
                try? await Task.sleep(for: .seconds(5))
            }
        }
        defer { heartbeat.cancel() }
        do {
            let model = try await AIModel.specialize(contentsOf: asset,
                options: SpecializationOptions(preferredComputeUnitKind: .neuralEngine),
                cache: cache, cachePolicy: .default)
            report["specialization_seconds"] = ProcessInfo.processInfo.systemUptime - started
            report["bookmark"] = String(data: model.bookmarkData, encoding: .utf8)
            report["placement"] = try JSONSerialization.jsonObject(with: JSONEncoder().encode(STTModelPlacement.inspect(model)))
            phase.withLock { $0 = "loading functions" }
            let names = model.functionNames.sorted()
            for name in names {
                guard let function = try model.loadFunction(named: name) else {
                    throw GraniteError.missingOutput(name)
                }
                withExtendedLifetime(function) {}
            }
            report["functions"] = names
            report["success"] = true
        } catch {
            report["failed_phase"] = phase.withLock { $0 }
            report["error"] = CoreAIModelAsset.diagnosticDescription(error)
            let nsError = error as NSError
            report["error_domain"] = nsError.domain
            report["error_code"] = nsError.code
            report["error_user_info"] = String(reflecting: nsError.userInfo)
            print("Cache probe error: \(report["error"]!)")
            print("Cache probe NSError: \(nsError.userInfo)")
        }
        let ended = ProcessInfo.processInfo.systemUptime
        report["complete"] = true
        report["elapsed_seconds"] = ended - started
        report["lifecycle"] = lifecycleReport(from: started, to: ended)
        report["footprint_bytes"] = footprint()
        try write(report, to: output)
        let summary = "Cache probe \(mode): success=\(report["success"]!), \(String(format: "%.3f", ended - started)) s"
        print(summary)
        return summary
    }
}
