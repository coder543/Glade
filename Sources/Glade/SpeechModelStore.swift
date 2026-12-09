import Foundation

/// Filesystem layout for downloaded speech bundles under a client-owned
/// root (for example an App Group container shared between apps). The
/// store owns only layout and presence checks; downloading, publishing,
/// and transfer management stay with the client.
/// A resolved, catalog-filtered download manifest for one Hub snapshot.
/// `files` is sorted largest-first so progress and partial downloads
/// surface size early.
public struct GladeDownloadPlan: Sendable {
  public struct File: Sendable {
    public let path: String
    public let bytes: Int64
    public init(path: String, bytes: Int64) {
      self.path = path
      self.bytes = bytes
    }
  }
  public let revision: String
  public let files: [File]
  public var totalBytes: Int64 { files.reduce(0) { $0 + $1.bytes } }
  public init(revision: String, files: [File]) {
    self.revision = revision
    self.files = files
  }
}

public struct SpeechModelStore: Sendable {
  public let root: URL

  public init(root: URL) { self.root = root }

  public func directory(for model: GladeCatalogModel) -> URL {
    root.appending(path: model.speechStorageDirectory)
  }

  public func isInstalled(_ model: GladeCatalogModel) -> Bool {
    model.isInstalled(at: directory(for: model))
  }

  /// Core AI speech models with a complete bundle under the store root,
  /// in catalog order.
  public func installedSpeechModels() -> [GladeCatalogModel] {
    GladeModelCatalog.models.filter { $0.isCoreAISpeechModel && isInstalled($0) }
  }

  /// Publishes a fully downloaded staged bundle into the store.
  /// `validate` runs on the stage before anything moves. With
  /// `replacing == false` an already-valid destination wins and the
  /// stage is discarded; with `replacing == true` an existing
  /// destination is atomically replaced. A concurrent publisher that
  /// wins the move race is tolerated when its bundle validates.
  public func publishStaged(
    _ stage: URL, for model: GladeCatalogModel, replacing: Bool = false,
    validate: (URL) throws -> Void
  ) throws {
    try validate(stage)
    let destination = directory(for: model)
    if !replacing, (try? validate(destination)) != nil {
      try FileManager.default.removeItem(at: stage)
      return
    }
    try FileManager.default.createDirectory(
      at: destination.deletingLastPathComponent(), withIntermediateDirectories: true)
    if replacing, FileManager.default.fileExists(atPath: destination.path) {
      _ = try FileManager.default.replaceItemAt(destination, withItemAt: stage)
      return
    }
    do {
      try FileManager.default.moveItem(at: stage, to: destination)
    } catch {
      guard (try? validate(destination)) != nil else { throw error }
      try? FileManager.default.removeItem(at: stage)
    }
  }

  /// Total size of the model's bundle directory in bytes, or nil when
  /// the directory cannot be enumerated.
  public func sizeBytes(of model: GladeCatalogModel) -> Int64? {
    Self.directorySizeBytes(at: directory(for: model))
  }

  /// Total size of any directory's contents in bytes, or nil when the
  /// directory cannot be enumerated.
  public static func directorySizeBytes(at directory: URL) -> Int64? {
    guard let enumerator = FileManager.default.enumerator(
      at: directory, includingPropertiesForKeys: [.fileSizeKey])
    else { return nil }
    var total: Int64 = 0
    for case let url as URL in enumerator {
      if let size = try? url.resourceValues(forKeys: [.fileSizeKey]).fileSize {
        total += Int64(size)
      }
    }
    return total
  }
}
