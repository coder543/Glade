import Darwin
import Foundation
import Synchronization
import os

/// Durable preparation history. Contains model identities and timings, never audio,
/// transcripts, device nicknames, or cached placement warnings.
public enum ModelPreparationLog {
  private static let directory = Mutex<URL?>(nil)
  private static let writer = DispatchQueue(label: "Glade.ModelPreparationHistory", qos: .utility)
  public static let slowLoadSeconds: Double = 5

  /// Hosts may choose their own diagnostics directory, including an entitled
  /// shared container. An active attempt keeps the URL it started with.
  public static func setDirectory(_ url: URL?) {
    directory.withLock { $0 = url }
  }

  public static var fileURL: URL {
    let root =
      directory.withLock { $0 }
      ?? URL.applicationSupportDirectory.appending(path: "Glade/ModelPreparation")
    let identity = Bundle.main.bundleIdentifier ?? ProcessInfo.processInfo.processName
    let safe = String(
      identity.prefix(160).map { $0.isLetter || $0.isNumber || "._-".contains($0) ? $0 : "_" })
    return root.appending(path: safe + ".jsonl")
  }

  public struct Event: Codable, Sendable {
    public let version: Int
    public let id: UUID
    public let phase: String
    public let startedAt: Date
    public let recordedAt: Date
    public let elapsedSeconds: Double
    public let backend: String
    public let operation: String
    public let assetPath: String
    public let assetHash: String?
    public let options: [String: String]
    public let functions: [String]?
    public let cacheEvidence: String
    public let process: String
    public let operatingSystem: String
    public let errorDomain: String?
    public let errorCode: Int?
    public let errorDescription: String?
  }

  /// A final partial line can remain after a process is killed during a write.
  /// Preserve the rest of the journal instead of discarding its history.
  public static func read(from url: URL? = nil) throws -> [Event] {
    let data = try Data(contentsOf: url ?? fileURL)
    let decoder = JSONDecoder()
    decoder.dateDecodingStrategy = .iso8601
    return data.split(separator: 10).compactMap { try? decoder.decode(Event.self, from: Data($0)) }
  }

  /// Wait for already-enqueued events before exporting diagnostics or an
  /// app-owned shutdown. Model loading itself never waits on journal I/O.
  public static func flush() async {
    await withCheckedContinuation { continuation in
      writer.async { continuation.resume() }
    }
  }

  enum CacheEvidence: String, Sendable {
    case unknown, artifactPredatesCall, artifactCreatedOrUpdatedDuringCall
  }

  static func cacheEvidence(artifact: URL?, since startedAt: Date, through finishedAt: Date)
    -> CacheEvidence
  {
    guard let artifact,
      let values = try? artifact.resourceValues(forKeys: [
        .creationDateKey, .contentModificationDateKey,
      ]),
      let created = values.creationDate, let modified = values.contentModificationDate
    else { return .unknown }
    let latest = max(created, modified)
    guard latest <= finishedAt else { return .unknown }
    return latest >= startedAt
      ? .artifactCreatedOrUpdatedDuringCall : .artifactPredatesCall
  }

  static func begin(
    asset: URL, backend: String, operation: String, options: [String: String],
    logFastUnknownLoads: Bool = false
  ) -> Attempt {
    Attempt(
      asset: asset, backend: backend, operation: operation, options: options,
      url: fileURL, logFastUnknownLoads: logFastUnknownLoads)
  }

  final class Attempt: Sendable {
    struct State {
      var finished = false
      var started = false
    }
    final class SharedState: Sendable {
      let value = Mutex(State())
    }
    let startedAt: Date
    private let uptime: Double
    private let context: Context
    private let state: SharedState
    private let heartbeat: Task<Void, Never>?

    init(
      asset: URL, backend: String, operation: String, options: [String: String], url: URL,
      logFastUnknownLoads: Bool = false, automaticHeartbeat: Bool = true,
      startedAt: Date = Date(), uptime: Double = ProcessInfo.processInfo.systemUptime
    ) {
      self.startedAt = startedAt
      self.uptime = uptime
      let context = Context(
        asset: asset, backend: backend, operation: operation, options: options,
        url: url, startedAt: startedAt, logFastUnknownLoads: logFastUnknownLoads)
      self.context = context
      let state = SharedState()
      self.state = state
      heartbeat =
        automaticHeartbeat
        ? Task.detached(priority: .utility) {
          do {
            try await Task.sleep(for: .seconds(ModelPreparationLog.slowLoadSeconds))
            while !Task.isCancelled {
              Self.record(
                context, state: state, phase: "progress",
                elapsed: ProcessInfo.processInfo.systemUptime - uptime)
              try await Task.sleep(for: .seconds(30))
            }
          } catch {}
        } : nil
    }

    deinit { heartbeat?.cancel() }

    var elapsedSeconds: Double { ProcessInfo.processInfo.systemUptime - uptime }

    func progress(elapsed: Double) {
      Self.record(context, state: state, phase: "progress", elapsed: elapsed)
    }

    func finish(
      error: (any Error)? = nil, cacheEvidence: CacheEvidence = .unknown,
      functions: [String]? = nil, elapsed: Double? = nil, cancelled: Bool = false,
      assetHash: String? = nil,
      cacheEvidenceProvider: (@Sendable () -> CacheEvidence)? = nil
    ) {
      let duration = elapsed ?? (ProcessInfo.processInfo.systemUptime - uptime)
      let phase =
        error == nil
        ? "completed" : (cancelled || error is CancellationError) ? "cancelled" : "failed"
      Self.record(
        context, state: state, phase: phase, elapsed: duration,
        cacheEvidence: cacheEvidence, functions: functions, error: error,
        assetHash: assetHash, cacheEvidenceProvider: cacheEvidenceProvider)
      heartbeat?.cancel()
    }

    private static func record(
      _ context: Context, state: SharedState, phase: String, elapsed: Double,
      cacheEvidence: CacheEvidence = .unknown, functions: [String]? = nil,
      error: (any Error)? = nil, assetHash: String? = nil,
      cacheEvidenceProvider: (@Sendable () -> CacheEvidence)? = nil
    ) {
      state.value.withLock { value in
        guard !value.finished else { return }
        let final = phase != "progress"
        if final { value.finished = true }
        let alreadyStarted = value.started
        if !final && elapsed >= slowLoadSeconds { value.started = true }
        let observedAt = Date()
        // Enqueue while holding the small state lock, preserving event order.
        // Cache/source inspection and filesystem work happen only on the writer.
        writer.async {
          let evidence = cacheEvidenceProvider?() ?? cacheEvidence
          let noteworthy =
            elapsed >= slowLoadSeconds || error != nil
            || evidence == .artifactCreatedOrUpdatedDuringCall
            || (context.logFastUnknownLoads && evidence == .unknown)
          guard alreadyStarted || noteworthy else { return }
          if !alreadyStarted {
            context.write(
              phase: "started", elapsed: 0, cacheEvidence: evidence,
              observedAt: observedAt, assetHash: assetHash)
          }
          context.write(
            phase: phase, elapsed: max(0, elapsed), cacheEvidence: evidence,
            functions: functions, error: error, observedAt: observedAt, assetHash: assetHash)
        }
      }
    }
  }

  private struct Context: Sendable {
    let id = UUID()
    let asset: URL
    let backend: String
    let operation: String
    let options: [String: String]
    let url: URL
    let startedAt: Date
    let logFastUnknownLoads: Bool

    func write(
      phase: String, elapsed: Double, cacheEvidence: CacheEvidence,
      functions: [String]? = nil, error: (any Error)? = nil,
      observedAt: Date, assetHash: String? = nil
    ) {
      let nsError = error.map { $0 as NSError }
      let event = Event(
        version: 1, id: id, phase: phase, startedAt: startedAt,
        recordedAt: observedAt, elapsedSeconds: elapsed, backend: backend, operation: operation,
        assetPath: asset.path, assetHash: assetHash,
        options: options,
        functions: functions, cacheEvidence: cacheEvidence.rawValue,
        process: Bundle.main.bundleIdentifier ?? ProcessInfo.processInfo.processName,
        operatingSystem: ProcessInfo.processInfo.operatingSystemVersionString,
        errorDomain: nsError?.domain, errorCode: nsError?.code,
        errorDescription: nsError.map { String($0.localizedDescription.prefix(2048)) })
      do {
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        var data = try encoder.encode(event)
        data.append(10)
        try ModelPreparationLog.append(data, to: url)
      } catch {
        Logger(subsystem: "Glade", category: "PreparationHistory").fault(
          "Cannot persist model preparation history: \(error.localizedDescription, privacy: .public)"
        )
      }
    }

  }

  /// O_APPEND plus flock serializes writers across processes. Repair a truncated
  /// last line before appending, and fsync before reporting the event as written.
  static func append(_ data: Data, to url: URL) throws {
    try FileManager.default.createDirectory(
      at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
    let descriptor = open(url.path, O_CREAT | O_RDWR | O_APPEND, S_IRUSR | S_IWUSR)
    guard descriptor >= 0 else { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
    defer { close(descriptor) }
    guard flock(descriptor, LOCK_EX) == 0 else {
      throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
    }
    defer { flock(descriptor, LOCK_UN) }
    let end = lseek(descriptor, 0, SEEK_END)
    guard end >= 0 else { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
    if end > 0 {
      var byte: UInt8 = 0
      guard pread(descriptor, &byte, 1, end - 1) == 1 else { throw POSIXError(.EIO) }
      if byte != 10 { try writeAll(Data([10]), descriptor: descriptor) }
    }
    try writeAll(data, descriptor: descriptor)
    guard fsync(descriptor) == 0 else { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
  }

  private static func writeAll(_ data: Data, descriptor: Int32) throws {
    try data.withUnsafeBytes { bytes in
      var offset = 0
      while offset < bytes.count {
        let count = Darwin.write(
          descriptor, bytes.baseAddress!.advanced(by: offset), bytes.count - offset)
        if count < 0 && errno == EINTR { continue }
        guard count > 0 else { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
        offset += count
      }
    }
  }
}
