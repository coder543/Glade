@preconcurrency import AVFoundation
import Foundation

/// In-memory counterpart of `STTAudioCaptureSpool` for short-form
/// capture that must never touch disk (VoiceTyper dictation):
/// microphone buffers are converted to mono 16 kHz and retained
/// in RAM, with the same sequential/seekable reader semantics as
/// the disk spool. Retention is unbounded — holding the whole
/// capture in RAM is the caller's budget decision (dictation
/// lengths are tens of MB; hour-long captures are hundreds).
/// Nothing is written to any file at any point. After discard,
/// reads behave as on an empty spool.
public final class STTAudioMemorySpool: @unchecked Sendable {
  private let lock = NSLock()
  private let converter = STTAudioBufferConverter()
  private var samples: [Float] = []
  private var generation = 0
  private var finished = false
  private var _failure: Error?

  public init() {}

  public var failure: Error? {
    lock.withLock { _failure }
  }

  /// Samples converted so far, in seconds at 16 kHz.
  public var liveSampleCount: Int64 {
    lock.withLock { Int64(samples.count) }
  }

  public var liveSeconds: Double { Double(liveSampleCount) / 16_000 }

  /// Rethrows the latched capture failure, if one occurred.
  public func throwIfFailed() throws {
    if let failure { throw failure }
  }

  /// Append one microphone buffer (converted to mono 16 kHz).
  /// The first failure is latched and thrown; subsequent calls
  /// are no-ops, matching the disk spool.
  public func append(_ buffer: AVAudioPCMBuffer) throws {
    lock.lock(); defer { lock.unlock() }
    guard !finished, _failure == nil else { return }
    do {
      let converted = try converter.convert(buffer)
      if !converted.isEmpty { samples.append(contentsOf: converted.samples) }
    } catch {
      _failure = error
      throw error
    }
  }

  /// Flush the converter tail into the spool. Idempotent; readers
  /// remain usable afterwards and appends become no-ops.
  public func finish() throws {
    lock.lock(); defer { lock.unlock() }
    guard !finished else {
      if let _failure { throw _failure }
      return
    }
    finished = true
    if _failure == nil {
      do {
        let tail = try converter.finish()
        if !tail.isEmpty { samples.append(contentsOf: tail.samples) }
      } catch {
        _failure = error
      }
    }
    if let _failure { throw _failure }
  }

  /// Finish (best effort) and release all retained samples.
  public func discard() {
    try? finish()
    lock.withLock {
      samples.removeAll(keepingCapacity: false)
      generation += 1
      finished = true
    }
  }

  // MARK: - Live readers

  /// A sequential reader over the memory spool. Independent
  /// readers track independent offsets.
  public struct LiveReader: Sendable {
    private let spool: STTAudioMemorySpool
    private var offsetSamples: Int64 = 0

    init(spool: STTAudioMemorySpool) { self.spool = spool }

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

  /// Stateless seekable read at an arbitrary sample offset.
  public func readLiveChunk(startingAt sample: Int64, maxSamples: Int = 64_000)
    throws -> STTMono16kPCM?
  {
    try throwIfFailed()
    guard maxSamples > 0 else {
      throw STTError.invalidInput("live chunk size must be positive")
    }
    return lock.withLock {
      let startSample = min(max(sample, 0), Int64(samples.count))
      let available = Int64(samples.count) - startSample
      let count = min(Int64(maxSamples), available)
      guard count > 0 else { return nil }
      let lower = Int(startSample)
      return STTMono16kPCM(trustedSamples: Array(samples[lower..<(lower + Int(count))]))
    }
  }

  /// Copy the captured window `[fromSample, throughSample)` into
  /// typed PCM — the append-only prefix is immutable, so callers
  /// (pause refinement, final pass) read a window directly
  /// instead of materializing a snapshot file. `throughSample`
  /// may be `Int64.max` to mean the current end.
  public func readRange(fromSample: Int64, throughSample: Int64) throws -> STTMono16kPCM {
    try throwIfFailed()
    guard fromSample >= 0, throughSample >= 0 else {
      throw STTError.invalidInput("range bounds must be non-negative")
    }
    // Resolve and validate the end once, then copy in bounded
    // pieces, releasing the lock between them: the prefix is
    // append-only, so earlier ranges stay valid while capture
    // continues, and microphone appends are not starved for the
    // whole copy. A discard mid-copy empties the spool and fails
    // the next piece instead of reading out of bounds.
    let (end, capturedGeneration) = try lock.withLock { () throws -> (Int, Int) in
      let captured = Int64(samples.count)
      let end = min(throughSample, captured)
      guard throughSample == Int64.max || throughSample <= captured else {
        throw STTError.invalidInput("range end is beyond the captured audio")
      }
      guard fromSample <= end else {
        throw STTError.invalidInput("range start is beyond its end")
      }
      return (Int(end), generation)
    }
    var result: [Float] = []
    result.reserveCapacity(end - Int(fromSample))
    var cursor = Int(fromSample)
    while cursor < end {
      try Task.checkCancellation()
      let pieceEnd = min(cursor + 65_536, end)
      let piece = try lock.withLock { () throws -> [Float] in
        guard generation == capturedGeneration, samples.count >= pieceEnd else {
          throw STTError.invalidInput("capture was discarded during read")
        }
        return Array(samples[cursor ..< pieceEnd])
      }
      result.append(contentsOf: piece)
      cursor = pieceEnd
    }
    return STTMono16kPCM(trustedSamples: result)
  }
}
