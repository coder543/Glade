import CryptoKit
import Foundation

/// A reference audio file whose filename supplies the voice name.
/// Models may require a matching transcript as a separate argument.
/// Apps choose storage and sharing locations; no sidecar format is required.
public struct TTSVoiceReference: Sendable {
  public let audioURL: URL
  public var name: String { audioURL.deletingPathExtension().lastPathComponent }
  public init(audioURL: URL) throws {
    guard FileManager.default.isReadableFile(atPath: audioURL.path) else {
      throw TTSError.invalidRequest("The voice reference audio is unavailable.")
    }
    self.audioURL = audioURL
  }

  /// Identity used to invalidate optional model-specific encoding caches.
  public func audioFingerprint() throws -> String {
    let file = try FileHandle(forReadingFrom: audioURL)
    defer { try? file.close() }
    var hash = SHA256()
    while let data = try file.read(upToCount: 1024 * 1024), !data.isEmpty {
      hash.update(data: data)
    }
    return hash.finalize().map { String(format: "%02x", $0) }.joined()
  }
}
