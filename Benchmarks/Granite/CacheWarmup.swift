import CoreAI
import Darwin
import Dispatch
import Foundation

/// Explicit benchmark maintenance, not production preparation. Run under the
/// same executable name as the benchmark to reuse its public Core AI cache.
private final class CacheExecutor: TaskExecutor {
    let queue = DispatchQueue(label: "STTCoreAI.cache-warmup", attributes: .concurrent)
    func enqueue(_ executorJob: consuming ExecutorJob) {
        let job = UnownedJob(executorJob)
        queue.async { job.runSynchronously(on: self.asUnownedTaskExecutor()) }
    }
}

@main struct CacheWarmup {
    static func main() async throws {
        setbuf(stdout, nil)
        guard CommandLine.arguments.count == 2 else {
            throw GraniteError.invalidBundle("CacheWarmup BUNDLE")
        }
        let bundle = try GraniteModelBundle(directory: URL(fileURLWithPath: CommandLine.arguments[1]))
        guard bundle.tiles?.halo == 0, bundle.tiles?.fusedEditorOnly == true,
              bundle.specializedEncoderTiles, bundle.specializedEditor else {
            throw GraniteError.invalidBundle("cache probe requires the shared-shape whole-chunk fused bundle")
        }
        let executor = CacheExecutor()
        let start = ProcessInfo.processInfo.systemUptime
        try await withThrowingTaskGroup(of: String.self) { group in
            var next = 0
            func submit(_ index: Int) {
                let name = bundle.modelNames[index]
                group.addTask(executorPreference: executor) {
                    let url = bundle.directory.appendingPathComponent(name + ".aimodel").resolvingSymlinksInPath()
                    let options = SpecializationOptions(preferredComputeUnitKind: .neuralEngine)
                    let entries: [String]
                    if name.hasPrefix("encoder_"), bundle.specializedEncoderTiles {
                        entries = bundle.tiles!.encoderBuckets.map { bundle.entrypoint(for: name, capacity: $0) }
                    } else if name.hasPrefix("editor_"), name != "editor_head", bundle.specializedEditor {
                        entries = bundle.editorPositionBuckets.map { bundle.entrypoint(for: name, capacity: $0) }
                    } else { entries = ["main"] }
                    func load() async throws {
                        let model = try await AIModel(contentsOf: url, options: options)
                        for entry in entries {
                            guard try model.loadFunction(named: entry) != nil else { throw GraniteError.missingOutput(entry) }
                        }
                    }
                    let begin = ProcessInfo.processInfo.systemUptime
                    do { try await load() }
                    catch {
                        print("Repair", name, error.localizedDescription)
                        try AIModelCache.default.deleteEntry(for: url, options: options)
                        try await load()
                    }
                    print("Ready", name, ProcessInfo.processInfo.systemUptime - begin)
                    return name
                }
            }
            for _ in 0..<min(4, bundle.modelNames.count) { submit(next); next += 1 }
            for try await _ in group {
                if next < bundle.modelNames.count { submit(next); next += 1 }
            }
        }
        print("Complete", ProcessInfo.processInfo.systemUptime - start)
    }
}
