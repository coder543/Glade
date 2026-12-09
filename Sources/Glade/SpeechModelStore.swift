import Foundation

/// Filesystem layout for downloaded speech bundles under a client-owned
/// root (for example an App Group container shared between apps). The
/// store owns only layout and presence checks; downloading, publishing,
/// and transfer management stay with the client.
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
