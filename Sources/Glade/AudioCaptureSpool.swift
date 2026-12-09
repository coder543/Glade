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
    let directoryPreExisted = FileManager.default.fileExists(atPath: directory.path)
    do {
      try FileManager.default.createDirectory(
        at: directory, withIntermediateDirectories: true)
      if writesRecording {
        recordingFile = try AVAudioFile(forWriting: recordingURL, settings: sourceFormat.settings)
      }
      FileManager.default.createFile(atPath: liveURL.path, contents: nil)
      liveHandle = try FileHandle(forWritingTo: liveURL)
    } catch {
      if directoryPreExisted {
        // The caller owned this directory before us; remove only
        // the spool's own (possibly partial) files.
        try? FileManager.default.removeItem(at: recordingURL)
        try? FileManager.default.removeItem(at: liveURL)
      } else {
        try? FileManager.default.removeItem(at: directory)
      }
      throw error
    }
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
      } catch {
        _failure = error
      }
    }
    do {
      try liveHandle?.close()
    } catch {
      if _failure == nil { _failure = error }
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
    lock.lock(); defer { lock.unlock() }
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
      guard maxSeconds.isFinite, maxSeconds > 0 else {
        throw STTError.invalidInput("live chunk duration must be finite and positive")
      }
      guard let chunk = try spool.readLiveChunk(
        startingAt: offsetSamples, maxSamples: Int(min(maxSeconds, 60) * 16_000))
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
    // Clamp into the captured range first so offset arithmetic can
    // never overflow on extreme caller-supplied values.
    let startSample = min(max(sample, 0), liveSampleCount)
    let available = liveSampleCount - startSample
    let count = min(Int64(maxSamples), available)
    guard count > 0 else { return nil }
    let handle = try FileHandle(forReadingFrom: liveURL)
    defer { try? handle.close() }
    try handle.seek(toOffset: UInt64(startSample) * 4)
    let data = try handle.read(upToCount: Int(count) * 4) ?? Data()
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
    if let throughSeconds, !throughSeconds.isFinite || throughSeconds < fromSeconds {
      throw STTError.invalidInput("snapshot end must be finite and not precede its start")
    }
    let captured = liveSampleCount
    // Convert with rounding, not truncation: a seconds value derived
    // from a sample count (Double(n)/16000) can land a hair below n
    // and would otherwise lose its last sample.
    let startSample = Int64(min((fromSeconds * 16_000).rounded(), Double(captured)))
    guard startSample <= captured, (fromSeconds * 16_000).rounded() <= Double(captured) else {
      throw STTError.invalidInput("snapshot start is beyond the captured audio")
    }
    let endSample: Int64
    if let throughSeconds {
      guard (throughSeconds * 16_000).rounded() <= Double(captured) else {
        throw STTError.invalidInput("snapshot end is beyond the captured audio")
      }
      endSample = Int64((throughSeconds * 16_000).rounded())
    } else {
      endSample = captured
    }
    let format = AVAudioFormat(standardFormatWithSampleRate: 16_000, channels: 1)!
    do {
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
    } catch {
      // Never leave a partial snapshot masquerading as a complete one.
      try? FileManager.default.removeItem(at: url)
      throw error
    }
    return url
  }
}
