import Foundation
import Glade
import SwiftModelHub

public struct TransferProgress: Sendable {
    public let received, total: Int64
    public let elapsed: Double
    public var fraction: Double { total > 0 ? min(1, Double(received) / Double(total)) : 0 }
    public var bytesPerSecond: Double { elapsed > 0 ? Double(received) / elapsed : 0 }
    public var remainingSeconds: Double? { bytesPerSecond > 0 ? Double(max(0, total-received)) / bytesPerSecond : nil }
}

/// App-owned bundles downloaded and verified by SwiftModelHub. The root is
/// supplied by the host; there is no App Group or publisher-specific storage.
public actor GladeModelStore {
    public nonisolated let root: URL
    private let downloads: HuggingFaceModelAssetManager
    private let updates = HuggingFaceModelUpdates()
    private var active = Set<String>()
    public init(root: URL) {
        self.root = root
        downloads = HuggingFaceModelAssetManager(applicationSupportDirectory: root)
    }
    public nonisolated func directory(for model: ToolModel) -> URL { root.appending(path: model.id) }
    public func installed() -> Set<String> {
        Set(GladeModelCatalog.models.compactMap { model in
            (try? model.validate(at: directory(for: model))) != nil ? model.id : nil
        })
    }
    public func delete(_ model: ToolModel) throws {
        guard !active.contains(model.id) else { throw ToolError.invalid("This model is downloading") }
        let directory = directory(for: model)
        if model.family == .hybridCoreML { try CoreMLModelCache.clearEntries(in: directory) }
        #if canImport(CoreAI)
        try STTModelCache.deleteEntries(in: directory)
        #endif
        if FileManager.default.fileExists(atPath: directory.path) { try FileManager.default.removeItem(at: directory) }
    }
    public func checkUpdate(_ model: ToolModel) async throws -> Bool {
        let snapshot = try await HuggingFaceSnapshot.resolve(repository: model.repository, prefix: model.prefix)
        let result = try await updates.check(repository: model.repository, directory: directory(for: model), prefix: model.prefix,
            paths: Set(snapshot.files.filter { model.includes($0.path) && Self.isRuntime($0.path) }.map(\.path)))
        return result.isAvailable
    }
    public static func isRuntime(_ path: String) -> Bool {
        !["README.md", "LICENSE", "NOTICE", "CODE-LICENSE"].contains(URL(filePath: path).lastPathComponent)
    }
    public func download(_ model: ToolModel, progress: @escaping @MainActor @Sendable (TransferProgress) -> Void = { _ in }) async throws {
        guard active.insert(model.id).inserted else { throw ToolError.invalid("This model is already downloading") }
        defer { active.remove(model.id) }
        let snapshot = try await HuggingFaceSnapshot.resolve(repository: model.repository, prefix: model.prefix)
        let files = snapshot.files.filter { model.includes($0.path) }
        guard !files.isEmpty else { throw ToolError.invalid("Hugging Face returned no files for this profile") }
        let fm = FileManager.default
        let stage = root.appending(path: ".\(model.id)-\(snapshot.revision).download")
        try fm.createDirectory(at: stage, withIntermediateDirectories: true)
        let meter = TransferMeter(total: files.reduce(0) { $0+$1.size })
        // The shared downloader owns concurrent range slots. Limit file tasks to
        // four to avoid hundreds of waiting request/verification allocations.
        try await withThrowingTaskGroup(of: Void.self) { group in
            var next = 0
            func admit(_ file: HuggingFaceSnapshot.File) {
                group.addTask { [downloads] in
                    try await downloads.downloadFile(from: file.downloadURL, to: stage.appending(path: file.path),
                        expectedFileSizeBytes: file.size, expectedSHA256: file.sha256) { update in
                        progress(meter.update(file.path, received: update.bytesWritten))
                    }
                    await progress(meter.update(file.path, received: file.size))
                }
            }
            for _ in 0..<min(4, files.count) { admit(files[next]); next += 1 }
            while try await group.next() != nil {
                if next < files.count { admit(files[next]); next += 1 }
            }
        }
        try Task.checkCancellation()
        try model.validate(at: stage)
        let receipt = InstalledSnapshot(repository: model.repository, prefix: model.prefix, revision: snapshot.revision)
        try JSONEncoder().encode(receipt).write(to: stage.appending(path: ".snapshot.json"), options: .atomic)
        try Self.publish(stage, at: directory(for: model))
        var values = URLResourceValues(); values.isExcludedFromBackup = true
        var destination = directory(for: model); try destination.setResourceValues(values)
    }
    public static func publish(_ stage: URL, at destination: URL) throws {
        let fm = FileManager.default
        let previous = destination.deletingLastPathComponent().appending(path: ".previous-" + UUID().uuidString)
        let exists = fm.fileExists(atPath: destination.path)
        if exists { try fm.moveItem(at: destination, to: previous) }
        do { try fm.moveItem(at: stage, to: destination) }
        catch { if exists { try? fm.moveItem(at: previous, to: destination) }; throw error }
        if exists { try fm.removeItem(at: previous) }
    }
}

private struct InstalledSnapshot: Codable { let repository, prefix, revision: String }

import Synchronization
private final class TransferMeter: Sendable {
    private let written = Mutex<[String: Int64]>([:])
    private let total: Int64
    private let start = ProcessInfo.processInfo.systemUptime
    init(total: Int64) { self.total = total }
    func update(_ file: String, received: Int64) -> TransferProgress {
        written.withLock { values in
            values[file] = max(values[file] ?? 0, received)
            return TransferProgress(received: values.values.reduce(0,+), total: total,
                elapsed: ProcessInfo.processInfo.systemUptime-start)
        }
    }
}
