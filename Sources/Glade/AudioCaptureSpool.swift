import AVFoundation
import Foundation

/// Append-only disk capture spool shared by dictation/recording clients.
///
/// One tap dual-writes every incoming buffer (the recording leg is
/// optional — live-only spools serve clients whose durable recording
/// lives in a separate writer that must survive spool failures):
/// - `recording.caf` — the durable recording in the source (microphone)
///   format, for final transcription passes that resample themselves.
/// - `live.f32` — raw mono 16 kHz Float32 samples (statefully converted
///   via `STTAudioBufferConverter`) for live streaming, replay after
///   interruptions, and pause-refinement re-reads at arbitrary offsets.
///
/// Errors latch: the first append/finish failure is recorded in
/// `failure` and rethrown to that caller; later appends become no-ops
/// and readers rethrow the latched failure via `throwIfFailed()`.
/// Errors never propagate into other writers — a client whose durable
/// recording lives elsewhere can simply ignore append failures and
/// lose only catch-up replay.
///
/// Confine each spool (and each `LiveReader`) to one caller at a time;
/// internal locking makes append/reads safe against concurrent tap
/// calls, but reader offsets are per-reader state.
public final class STTAudioCaptureSpool: @unchecked Sendable {
  public let directory: URL
  public let recordingURL: URL
  public let liveURL: URL

  private let lock = NSLock()
  private var recordingFile: AVAudioFile?
  private var liveHandle: FileHandle?
  private let converter = STTAudioBufferConverter()
  private var _failure: Error?
  private var _finished = false
  private var _liveSamples: Int64 = 0

  /// The first latched capture failure, if any.
  public var failure: Error? {
    lock.lock(); defer { lock.unlock() }
    return _failure
  }

  /// Total mono 16 kHz samples written to the live spool so far.
  public var liveSampleCount: Int64 {
    lock.lock(); defer { lock.unlock() }
    return _liveSamples
  }

  public var liveSeconds: Double { Double(liveSampleCount) / 16_000 }

  /// When `writesRecording` is false, no recording file is created or
  /// written and `recordingURL` is merely the would-be path.
  public init(directory: URL, sourceFormat: AVAudioFormat, writesRecording: Bool = true) throws {
    self.directory = directory
    recordingURL = directory.appendingPathComponent("recording.caf")
    liveURL = directory.appendingPathComponent("live.f32")
    try FileManager.default.createDirectory(
      at: directory, withIntermediateDirectories: true)
    if writesRecording {
      recordingFile = try AVAudioFile(forWriting: recordingURL, settings: sourceFormat.settings)
    }
    FileManager.default.createFile(atPath: liveURL.path, contents: nil)
    liveHandle = try FileHandle(forWritingTo: liveURL)
  }

  /// Rethrows the latched capture failure, if one occurred.
  public func throwIfFailed() throws {
    if let failure { throw failure }
  }

  /// Append one microphone buffer to both legs. The first failure is
  /// latched and thrown; subsequent calls are no-ops.
  public func append(_ buffer: AVAudioPCMBuffer) throws {
    lock.lock(); defer { lock.unlock() }
    guard !_finished, _failure == nil else { return }
    do {
      try recordingFile?.write(from: buffer)
      let converted = try converter.convert(buffer)
      if !converted.isEmpty {
        try writeLiveSamples(converted.samples)
      }
    } catch {
      _failure = error
      throw error
    }
  }

  private func writeLiveSamples(_ samples: [Float]) throws {
    try samples.withUnsafeBytes { raw in
      try liveHandle?.write(contentsOf: Data(raw))
    }
    _liveSamples += Int64(samples.count)
  }

  /// Flush the converter tail into the live spool and close both
  /// writers. Idempotent; readers remain usable afterwards (the
  /// durable recording is complete and the live file is sealed).
  public func finish() throws {
    lock.lock(); defer { lock.unlock() }
    guard !_finished else {
      try throwIfFailedLocked()
      return
    }
    _finished = true
    if _failure == nil {
      do {
        let tail = try converter.finish()
        if !tail.isEmpty { try writeLiveSamples(tail.samples) }
      } catch {
        _failure = error
      }
    }
    if _failure == nil {
      do {
        try liveHandle?.synchronize()
        try liveHandle?.close()
      } catch {
        _failure = error
      }
    }
    liveHandle = nil
    recordingFile?.close()
    recordingFile = nil
    try throwIfFailedLocked()
  }

  private func throwIfFailedLocked() throws {
    if let _failure { throw _failure }
  }

  /// Finish (best effort) and delete the spool directory.
  public func discard() {
    try? finish()
    try? FileManager.default.removeItem(at: directory)
  }

  // MARK: - Live readers

  /// A sequential reader over the live spool. Independent readers
  /// track independent offsets; the spool may keep appending while
  /// a reader is active.
  public struct LiveReader: Sendable {
    private let spool: STTAudioCaptureSpool
    private var offsetSamples: Int64 = 0

    init(spool: STTAudioCaptureSpool) { self.spool = spool }

    /// Samples written since this reader's offset, in seconds.
    public var pendingSeconds: Double {
      let pending = spool.liveSampleCount - offsetSamples
      return Double(max(pending, 0)) / 16_000
    }

    /// Read up to `maxSeconds` of live audio from the reader's
    /// offset; nil at the current end of the spool.
    public mutating func readChunk(maxSeconds: Double = 4) throws -> STTMono16kPCM? {
      guard let chunk = try spool.readLiveChunk(
        startingAt: offsetSamples, maxSamples: Int(maxSeconds * 16_000))
      else { return nil }
      offsetSamples += Int64(chunk.count)
      return chunk
    }
  }

  public func makeLiveReader() -> LiveReader { LiveReader(spool: self) }

  /// Stateless seekable read of the live spool at an arbitrary sample
  /// offset (pause-refinement re-reads, replay from a saved cursor).
  public func readLiveChunk(startingAt sample: Int64, maxSamples: Int = 64_000) throws
    -> STTMono16kPCM?
  {
    try throwIfFailed()
    guard maxSamples > 0 else {
      throw STTError.invalidInput("live chunk size must be positive")
    }
    let handle = try FileHandle(forReadingFrom: liveURL)
    defer { try? handle.close() }
    try handle.seek(toOffset: UInt64(max(sample, 0)) * 4)
    let data = try handle.read(upToCount: maxSamples * 4) ?? Data()
    guard !data.isEmpty else { return nil }
    let floats = data.withUnsafeBytes { raw in
      Array(raw.bindMemory(to: Float.self))
    }
    return try STTMono16kPCM(samples: floats)
  }

  /// Copy a live-spool range into a standalone mono 16 kHz CAF at
  /// `url` (pause-refinement context, previews). `throughSeconds`
  /// nil copies to the current end.
  public func snapshot(
    to url: URL, fromSeconds: Double = 0, throughSeconds: Double? = nil
  ) throws -> URL {
    try throwIfFailed()
    guard fromSeconds.isFinite, fromSeconds >= 0 else {
      throw STTError.invalidInput("snapshot start must be finite and non-negative")
    }
    let startSample = Int64(fromSeconds * 16_000)
    let endSample = throughSeconds.map { Int64($0 * 16_000) } ?? liveSampleCount
    guard endSample >= startSample else {
      throw STTError.invalidInput("snapshot end precedes its start")
    }
    let format = AVAudioFormat(standardFormatWithSampleRate: 16_000, channels: 1)!
    let file = try AVAudioFile(forWriting: url, settings: format.settings)
    var cursor = startSample
    while cursor < endSample {
      guard
        let chunk = try readLiveChunk(
          startingAt: cursor, maxSamples: Int(min(endSample - cursor, 64_000)))
      else { break }
      guard
        let buffer = AVAudioPCMBuffer(
          pcmFormat: format, frameCapacity: AVAudioFrameCount(chunk.count))
      else { throw STTError.audioConversionFailed("unable to buffer snapshot audio") }
      buffer.frameLength = buffer.frameCapacity
      chunk.samples.withUnsafeBufferPointer {
        buffer.floatChannelData![0].update(from: $0.baseAddress!, count: chunk.count)
      }
      try file.write(from: buffer)
      cursor += Int64(chunk.count)
    }
    return url
  }
}
