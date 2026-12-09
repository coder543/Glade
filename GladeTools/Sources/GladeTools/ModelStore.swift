import Foundation
import Glade
import SwiftModelHub
import Synchronization

public struct TransferProgress: Sendable {
  public let received, total: Int64
  public let elapsed: Double
  public var fraction: Double { total > 0 ? min(1, Double(received) / Double(total)) : 0 }
  public var bytesPerSecond: Double { elapsed > 0 ? Double(received) / elapsed : 0 }
  public var remainingSeconds: Double? {
    bytesPerSecond > 0 ? Double(max(0, total - received)) / bytesPerSecond : nil
  }
}

/// App-owned bundles downloaded and verified by SwiftModelHub. The root is
/// supplied by the host; there is no App Group or publisher-specific storage.
public actor GladeModelStore {
  public nonisolated let root: URL
  private let downloads: HuggingFaceModelAssetManager
  private let updates = HuggingFaceModelUpdates()
  private var active = Set<String>()
  private var sileroTransfers: [String: Task<Void, Error>] = [:]
  public init(root: URL) {
    self.root = root
    downloads = HuggingFaceModelAssetManager(applicationSupportDirectory: root)
  }
  public nonisolated func directory(for model: GladeCatalogModel) -> URL { root.appending(path: model.id) }

  public func recordingVADDirectory(for modelDirectory: URL) async throws -> URL {
    #if canImport(CoreAI)
      if let bundled = SileroVAD.recordingDirectory(for: modelDirectory) { return bundled }
      let model = try GladeModelCatalog.model("silero")
      let directory = directory(for: model)
      if (try? model.validateBundle(at: directory)) == nil { try await download(model) }
      return directory
    #else
      throw STTError.unsupportedPlatform
    #endif
  }
  public func installed() -> Set<String> {
    Set(
      GladeModelCatalog.models.compactMap { model in
        (try? model.validateBundle(at: directory(for: model))) != nil ? model.id : nil
      })
  }
  public func delete(_ model: GladeCatalogModel) throws {
    guard !active.contains(model.id) else { throw GladeCatalogError.invalid("This model is downloading") }
    let directory = directory(for: model)
    #if canImport(CoreAI)
      try STTModelCache.deleteEntries(in: directory)
    #endif
    if FileManager.default.fileExists(atPath: directory.path) {
      try FileManager.default.removeItem(at: directory)
    }
  }
  public func checkUpdate(_ model: GladeCatalogModel) async throws -> Bool {
    let snapshot = try await HuggingFaceSnapshot.resolve(
      repository: model.repository, prefix: model.prefix)
    let manifest = try await languageCatalog(model, snapshot: snapshot)
    let selected = try manifest.map { catalog in
      let installed = preservedLanguages(catalog, at: directory(for: model))
      return try catalog.files(for: installed.isEmpty ? [catalog.defaultLanguage] : installed)
        .union([ModelLanguageDownloads.filename])
    }
    let result = try await updates.check(
      repository: model.repository, directory: directory(for: model), prefix: model.prefix,
      paths: Set(
        snapshot.files.filter {
          (selected?.contains($0.path) ?? model.includes($0.path)) && Self.isRuntime($0.path)
        }.map(\.path)))
    return result.isAvailable
  }
  public func languageCatalog(_ model: GladeCatalogModel) async throws -> ModelLanguageDownloads? {
    let snapshot = try await HuggingFaceSnapshot.resolve(
      repository: model.repository, prefix: model.prefix)
    return try await languageCatalog(model, snapshot: snapshot)
  }
  private func languageCatalog(_ model: GladeCatalogModel, snapshot: HuggingFaceSnapshot) async throws
    -> ModelLanguageDownloads?
  {
    guard let file = snapshot.files.first(where: { $0.path == ModelLanguageDownloads.filename })
    else { return nil }
    let catalog = root.appending(path: ".catalog/\(model.id)/\(snapshot.revision)")
    try await downloads.downloadFile(
      from: file.downloadURL, to: catalog.appending(path: file.path),
      expectedFileSizeBytes: file.size, expectedSHA256: file.sha256
    ) { _ in }
    let manifest = try ModelLanguageDownloads.read(at: catalog)
    let sizes = Dictionary(uniqueKeysWithValues: snapshot.files.map { ($0.path, $0.size) })
    guard manifest.fileSizes.allSatisfy({ sizes[$0.key] == $0.value }) else {
      throw GladeCatalogError.invalid("Language metadata does not match this repository snapshot")
    }
    return manifest
  }
  public func installedLanguages(_ model: GladeCatalogModel) async throws -> Set<String> {
    let directory = directory(for: model)
    if FileManager.default.fileExists(
      atPath: directory.appending(path: ModelLanguageDownloads.filename).path)
    {
      return try ModelLanguageDownloads.read(at: directory).installed(at: directory)
    }
    // Bundles can be installed directly by the host, independently of Hub
    // downloads. Read publisher file groups without changing their weights.
    return try await languageCatalog(model)?.installed(at: directory) ?? []
  }
  private func preservedLanguages(_ manifest: ModelLanguageDownloads, at directory: URL) -> Set<
    String
  > {
    if let receipt = try? JSONDecoder().decode(
      InstalledSnapshot.self, from: Data(contentsOf: directory.appending(path: ".snapshot.json"))),
      !receipt.languages.isEmpty
    {
      return receipt.languages
    }
    let installed =
      (try? ModelLanguageDownloads.read(at: directory))?.installed(at: directory)
      ?? manifest.installed(at: directory)
    return installed
  }
  public static func isRuntime(_ path: String) -> Bool {
    !["README.md", "LICENSE", "NOTICE", "CODE-LICENSE"].contains(
      URL(filePath: path).lastPathComponent)
  }
  /// Add languages, or update the installed selection. An initial download
  /// without a selection uses the publisher's default language.
  public func download(
    _ model: GladeCatalogModel, languages: Set<String>? = nil,
    progress: @escaping @MainActor @Sendable (TransferProgress) -> Void = { _ in }
  ) async throws {
    let sharesTransfer = model.family == .silero && languages == nil
    if sharesTransfer, let sileroTransfer = sileroTransfers[model.id] {
      try await sileroTransfer.value
      try Task.checkCancellation()
      return
    }
    guard active.insert(model.id).inserted else {
      throw GladeCatalogError.invalid("This model is already downloading")
    }
    defer { active.remove(model.id) }
    guard sharesTransfer else {
      try await performDownload(model, languages: languages, progress: progress)
      return
    }
    let transfer = Task { try await performDownload(model, languages: nil, progress: progress) }
    sileroTransfers[model.id] = transfer
    defer { sileroTransfers[model.id] = nil }
    try await withTaskCancellationHandler {
      try await transfer.value
    } onCancel: {
      transfer.cancel()
    }
  }

  private func performDownload(
    _ model: GladeCatalogModel, languages: Set<String>?,
    progress: @escaping @MainActor @Sendable (TransferProgress) -> Void
  ) async throws {
    let snapshot = try await HuggingFaceSnapshot.resolve(
      repository: model.repository, prefix: model.prefix)
    let manifest = try await languageCatalog(model, snapshot: snapshot)
    let selected: Set<String>?
    var languageSelection = Set<String>()
    if let manifest {
      let installed =
        FileManager.default.fileExists(atPath: directory(for: model).path)
        ? preservedLanguages(manifest, at: directory(for: model)) : []
      let requested = languages ?? (installed.isEmpty ? [manifest.defaultLanguage] : installed)
      languageSelection = installed.union(requested)
      selected = try manifest.files(for: languageSelection).union([ModelLanguageDownloads.filename])
    } else {
      guard languages == nil else {
        throw GladeCatalogError.invalid("This model has no separate language downloads")
      }
      selected = nil
    }
    let files = snapshot.files.filter { selected?.contains($0.path) ?? model.includes($0.path) }
    guard !files.isEmpty else {
      throw GladeCatalogError.invalid("Hugging Face returned no files for this profile")
    }
    let fm = FileManager.default
    let stage = root.appending(path: ".\(model.id)-\(UUID().uuidString).download")
    try fm.createDirectory(at: stage, withIntermediateDirectories: true)
    defer { try? fm.removeItem(at: stage) }
    // SwiftModelHub verifies reused files against the same resolved snapshot.
    for file in files {
      let previous = directory(for: model).appending(path: file.path)
      if fm.fileExists(atPath: previous.path) {
        let target = stage.appending(path: file.path)
        try fm.createDirectory(
          at: target.deletingLastPathComponent(), withIntermediateDirectories: true)
        try fm.copyItem(at: previous, to: target)
      }
    }
    let meter = TransferMeter(total: files.reduce(0) { $0 + $1.size })
    // The shared downloader owns concurrent range slots. Limit file tasks to
    // four to avoid hundreds of waiting request/verification allocations.
    try await withThrowingTaskGroup(of: Void.self) { group in
      var next = 0
      func admit(_ file: HuggingFaceSnapshot.File) {
        group.addTask { [downloads] in
          try await downloads.downloadFile(
            from: file.downloadURL, to: stage.appending(path: file.path),
            expectedFileSizeBytes: file.size, expectedSHA256: file.sha256
          ) { update in
            progress(meter.update(file.path, received: update.bytesWritten))
          }
          await progress(meter.update(file.path, received: file.size))
        }
      }
      for _ in 0..<min(4, files.count) {
        admit(files[next])
        next += 1
      }
      while try await group.next() != nil {
        if next < files.count {
          admit(files[next])
          next += 1
        }
      }
    }
    try Task.checkCancellation()
    try model.validateBundle(at: stage)
    let receipt = InstalledSnapshot(
      repository: model.repository, prefix: model.prefix, revision: snapshot.revision,
      languages: languageSelection)
    try JSONEncoder().encode(receipt).write(
      to: stage.appending(path: ".snapshot.json"), options: .atomic)
    try Self.publish(stage, at: directory(for: model))
    var values = URLResourceValues()
    values.isExcludedFromBackup = true
    var destination = directory(for: model)
    try destination.setResourceValues(values)
  }
  /// Remove only this language's exclusive files. Shared resources and other
  /// models remain intact; dropping the last language removes this model.
  public func removeLanguage(_ language: String, from model: GladeCatalogModel) async throws {
    guard !active.contains(model.id) else { throw GladeCatalogError.invalid("This model is downloading") }
    let directory = directory(for: model)
    let manifest: ModelLanguageDownloads
    if FileManager.default.fileExists(
      atPath: directory.appending(path: ModelLanguageDownloads.filename).path)
    {
      manifest = try ModelLanguageDownloads.read(at: directory)
    } else if let fetched = try await languageCatalog(model) {
      manifest = fetched
    } else {
      throw GladeCatalogError.invalid("This model has no separate language downloads")
    }
    guard !active.contains(model.id) else { throw GladeCatalogError.invalid("This model is downloading") }
    let installed = manifest.installed(at: directory)
    guard installed.contains(language) else {
      throw GladeCatalogError.invalid("This language is not installed")
    }
    let remaining = installed.subtracting([language])
    if remaining.isEmpty {
      try delete(model)
      return
    }
    let keep = try manifest.files(for: remaining).union([
      ModelLanguageDownloads.filename, ".snapshot.json",
    ])
    let stage = root.appending(path: ".\(model.id)-\(UUID().uuidString).remove")
    defer { try? FileManager.default.removeItem(at: stage) }
    try FileManager.default.createDirectory(at: stage, withIntermediateDirectories: true)
    for file in keep
    where FileManager.default.fileExists(atPath: directory.appending(path: file).path) {
      let target = stage.appending(path: file)
      try FileManager.default.createDirectory(
        at: target.deletingLastPathComponent(), withIntermediateDirectories: true)
      try FileManager.default.copyItem(at: directory.appending(path: file), to: target)
    }
    try JSONEncoder().encode(manifest).write(
      to: stage.appending(path: ModelLanguageDownloads.filename), options: .atomic)
    try model.validateBundle(at: stage)
    let receiptURL = stage.appending(path: ".snapshot.json")
    if let receipt = try? JSONDecoder().decode(
      InstalledSnapshot.self, from: Data(contentsOf: receiptURL))
    {
      let updated = InstalledSnapshot(
        repository: receipt.repository, prefix: receipt.prefix, revision: receipt.revision,
        languages: remaining)
      try JSONEncoder().encode(updated).write(to: receiptURL, options: .atomic)
    }
    #if canImport(CoreAI)
      let removed = try manifest.files(for: installed).subtracting(keep)
      var assets = Set<String>()
      for file in removed {
        let components = file.split(separator: "/").map(String.init)
        if let index = components.firstIndex(where: {
          $0.hasSuffix(".aimodel") || $0.hasSuffix(".aimodelc")
        }) {
          let path = components[...index].joined(separator: "/")
          if !keep.contains(where: { $0.hasPrefix(path + "/") }) { assets.insert(path) }
        }
      }
      for path in assets { try STTModelCache.deleteEntries(for: directory.appending(path: path)) }
    #endif
    try Self.publish(stage, at: directory)
  }
  public static func publish(_ stage: URL, at destination: URL) throws {
    let fm = FileManager.default
    let previous = destination.deletingLastPathComponent().appending(
      path: ".previous-" + UUID().uuidString)
    let exists = fm.fileExists(atPath: destination.path)
    if exists { try fm.moveItem(at: destination, to: previous) }
    do { try fm.moveItem(at: stage, to: destination) } catch {
      if exists { try? fm.moveItem(at: previous, to: destination) }
      throw error
    }
    if exists { try fm.removeItem(at: previous) }
  }
}

private struct InstalledSnapshot: Codable {
  let repository, prefix, revision: String
  let languages: Set<String>
}

private final class TransferMeter: Sendable {
  private let written = Mutex<[String: Int64]>([:])
  private let total: Int64
  private let start = ProcessInfo.processInfo.systemUptime
  init(total: Int64) { self.total = total }
  func update(_ file: String, received: Int64) -> TransferProgress {
    written.withLock { values in
      values[file] = max(values[file] ?? 0, received)
      return TransferProgress(
        received: values.values.reduce(0, +), total: total,
        elapsed: ProcessInfo.processInfo.systemUptime - start)
    }
  }
}
