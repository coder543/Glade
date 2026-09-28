import CoreAI
import CryptoKit
import Foundation
@testable import STTCoreAI
import Synchronization

extension DeviceBenchmark {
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
