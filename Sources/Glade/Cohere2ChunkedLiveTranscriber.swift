import Foundation

/// Live transcriber for Cohere Transcribe 2.x-class batch
/// runtimes, conforming to `STTChunkedLiveQualityTier` (the
/// quality tier of `STTTieredLiveTranscriber`). Captured mono
/// 16 kHz PCM is fed as it arrives; the shared `STTChunker`
/// (the same chunk planner the offline recording session uses)
/// declares chunks, and each declared chunk is transcribed
/// immediately and returned as a final update. It is simply a
/// more accurate live transcriber with a long decoding
/// latency: one chunk (~35 s of audio for Cohere 2.x) plus
/// inference, instead of a streaming draft model's
/// near-real-time output.
///
/// A chunk's boundary is determined once `maximum + 200 ms` of
/// chunk audio exists — the quiet-boundary search analyzes at
/// most that much (see `STTChunker`) — so declaration happens
/// there. Feed rate does not matter: live slices, catch-up
/// replay through a spool, or a whole buffered segment produce
/// the same boundaries, because decisions depend only on the
/// samples. Boundaries may differ from an offline file pass at
/// truncated-search reader-slice edges and across resampling
/// paths; that is accepted by design — this tier transcribes
/// the captured audio as fed, not a degraded stored decode.
///
/// Eligibility is enforced: runtimes whose recording path uses
/// VAD speech boundaries, pause trimming, or a model chunker
/// are refused (they have, or need, their own live drivers).
/// `init` is internal; the public entry is `make`, which also
/// probes for a model chunker (async). Prefer obtaining the
/// tier from `SpeechTranscriberLease.chunkedLiveQualityTier`,
/// which borrows the retained runtime for the tier's lifetime
/// (`ownsRuntime: false` + borrow release on unload) so lease
/// coexistence rules apply instead of raw runtime ownership.
///
/// Each chunk decodes solo through
/// `STTBatchRecording.recognize` (batch-1), inheriting its
/// decoder-cache bisect retries. The Cohere graph decoder's
/// per-lane controls (per-lane caches and cross-attention
/// masks) make a lane's result independent of its batch mates;
/// solo and batched decode were token-identical on the
/// 18-minute JFK validation recording. A `busy` runtime (e.g.
/// a transient concurrent pass) is retried briefly instead of
/// losing the chunk.
///
/// Memory is bounded by one chunk window (~2.3 MB of mono
/// 16 kHz float for a 35 s maximum) plus the arrival slice;
/// retaining the full segment for catch-up/replay is the
/// caller's spool, as with the existing live pipeline.
///
/// Serial use is enforced: concurrent calls throw
/// `STTError.busy`, `process` after `finish()` throws
/// `invalidState`, and a throwing `process`/`finish` loses that
/// call's already-transcribed updates (the chunk was consumed)
/// and taints the stream — `reset()` and replay from the last
/// emitted chunk end, or fall back to the offline pass.
/// `reset()` discards undeclared audio; call `finish()` first
/// if the tail matters.
public actor STTCohere2ChunkedLiveTranscriber {
  /// `STTChunker` frames are 320 samples; the quiet search
  /// looks 10 frames past the maximum (200 ms), so a chunk's
  /// boundary is fixed once that much audio has arrived.
  private static let declarationOvershootSamples = 3200

  private var runtime: any STTBatchTranscribing
  private var maximumChunkSeconds: Double
  private var maximumSamples: Int
  /// Whether `unload()` unloads the runtime itself. Lease-
  /// borrowed tiers pass false and release the borrow instead.
  private let ownsRuntime: Bool
  private let onUnload: (@Sendable () async -> Void)?
  /// Re-acquires the lease borrow on prepare after unload
  /// released it, returning the runtime generation to adopt
  /// (a deferral-consumed unload may have replaced it), so a
  /// re-prepared tier never runs with a zero lease use-count
  /// (which a concurrent deferred unload could then pull
  /// out from under it).
  private let onPrepare: (@Sendable () async throws -> any STTBatchTranscribing)?
  private var borrowReleased = false
  private var chunker: STTChunker
  private var busy = false
  private var finished = false
  private var failed = false

  init(
    runtime: any STTBatchTranscribing, maximumChunkSeconds: Double = 300,
    ownsRuntime: Bool = true, onUnload: (@Sendable () async -> Void)? = nil,
    onPrepare: (@Sendable () async throws -> any STTBatchTranscribing)? = nil
  ) throws {
    guard maximumChunkSeconds.isFinite, (0.1 ... 300).contains(maximumChunkSeconds) else {
      throw STTError.invalidInput("chunk capacity must be between 0.1 and 300 seconds")
    }
    guard !runtime.supportsRecordingVAD else {
      throw STTError.unsupportedConfiguration(
        "chunked live requires a runtime whose recording path runs without VAD speech boundaries")
    }
    guard runtime.recordingPauseDetectorDirectory == nil else {
      throw STTError.unsupportedConfiguration(
        "chunked live requires a runtime whose recording path does not pause-trim")
    }
    self.runtime = runtime
    self.maximumChunkSeconds = min(maximumChunkSeconds, runtime.maximumChunkSeconds)
    // Mirror STTChunker's rounding of the maximum.
    maximumSamples = Int(self.maximumChunkSeconds * 16_000) / 320 * 320
    self.ownsRuntime = ownsRuntime
    self.onUnload = onUnload
    self.onPrepare = onPrepare
    chunker = try STTChunker(
      maximumSeconds: self.maximumChunkSeconds,
      fixedLength: runtime.recordingFixedChunks)
  }

  /// Factory that also refuses runtimes with a model recording
  /// chunker, whose probe is async.
  public static func make(
    runtime: any STTBatchTranscribing, maximumChunkSeconds: Double = 300,
    ownsRuntime: Bool = true, onUnload: (@Sendable () async -> Void)? = nil,
    onPrepare: (@Sendable () async throws -> any STTBatchTranscribing)? = nil
  ) async throws -> STTCohere2ChunkedLiveTranscriber {
    let effective = min(maximumChunkSeconds, runtime.maximumChunkSeconds)
    if try await runtime.makeRecordingChunker(maximumSeconds: effective) != nil {
      throw STTError.unsupportedConfiguration(
        "chunked live does not support runtimes with a model recording chunker")
    }
    return try STTCohere2ChunkedLiveTranscriber(
      runtime: runtime, maximumChunkSeconds: maximumChunkSeconds,
      ownsRuntime: ownsRuntime, onUnload: onUnload, onPrepare: onPrepare)
  }

  public func prepare() async throws {
    guard !busy else { throw STTError.busy }
    busy = true
    defer { busy = false }
    if borrowReleased {
      if let onPrepare {
        let adopted = try await onPrepare()
        do {
          guard !adopted.supportsRecordingVAD, adopted.recordingPauseDetectorDirectory == nil,
                adopted.maximumChunkSeconds >= maximumChunkSeconds,
                try await adopted.makeRecordingChunker(maximumSeconds: maximumChunkSeconds) == nil else {
            throw STTError.unsupportedConfiguration(
              "re-borrowed runtime does not match the tier's chunking requirements")
          }
          // Recompute geometry for the adopted generation
          // (the lease path always holds the same model, so
          // this is a no-op there; direct consumers get
          // consistency). The chunker is built into a local
          // first so a throw here leaves nothing assigned.
          let newMaximum = min(maximumChunkSeconds, adopted.maximumChunkSeconds)
          let newChunker = try STTChunker(
            maximumSeconds: newMaximum, fixedLength: adopted.recordingFixedChunks)
          runtime = adopted
          maximumChunkSeconds = newMaximum
          maximumSamples = Int(newMaximum * 16_000) / 320 * 320
          chunker = newChunker
        } catch {
          // Any post-borrow failure (probe, geometry, guard)
          // ends the just-acquired borrow exactly once; the
          // flag stays set so a retry re-borrows cleanly.
          await onUnload?()
          throw error
        }
      }
      // Owned/manual tiers have nothing to re-borrow: unload
      // released only the (absent) lease borrow, and prepare
      // re-prepares the held runtime itself.
      borrowReleased = false
    }
    try await runtime.prepare()
    // Prepare-after-finish resumes the same timeline on the
    // drained chunker (reset() restarts spans at zero); a
    // failed stream (failed latch) still requires reset(),
    // since its consumed chunks are lost.
    finished = false
  }

  /// Releases the runtime (only if this tier owns it), resets
  /// stream state, and releases any lease borrow exactly once.
  public func unload() async throws {
    guard !busy else { throw STTError.busy }
    busy = true
    defer { busy = false }
    var firstError: Error?
    if ownsRuntime {
      do { try await runtime.unload() } catch { firstError = error }
    }
    do {
      chunker = try STTChunker(
        maximumSeconds: maximumChunkSeconds, fixedLength: runtime.recordingFixedChunks)
    } catch {
      if firstError == nil { firstError = error }
    }
    finished = false
    failed = false
    // The lease borrow is released exactly once and never
    // skipped because an unload step above threw: a stranded
    // borrow would block the lease's deferred unload forever.
    if !borrowReleased {
      borrowReleased = true
      await onUnload?()
    }
    if let firstError { throw firstError }
  }

  /// Start a new stream: fresh chunker at sample 0, undeclared
  /// audio discarded, and finished/failed latches cleared.
  /// Replay architecture: feed the retained spool from the last
  /// emitted chunk end (from 0 after a model switch).
  public func reset() throws {
    guard !busy else { throw STTError.busy }
    chunker = try STTChunker(
      maximumSeconds: maximumChunkSeconds, fixedLength: runtime.recordingFixedChunks)
    finished = false
    failed = false
  }

  /// Buffer captured samples; returns final updates for every
  /// chunk whose boundary this input determines. A throw loses
  /// this call's updates and taints the stream (see type doc).
  public func process(samples: STTMono16kPCM) async throws -> [STTChunkedLiveFinal] {
    try beginStreamOperation()
    defer { busy = false }
    guard !finished else {
      throw STTError.invalidState("chunked live stream is finished; reset to start a new stream")
    }
    do {
      chunker.append(samples)
      var updates: [STTChunkedLiveFinal] = []
      while chunker.bufferedSamples >= declarationThreshold {
        guard let chunk = chunker.next() else { break }
        updates += try await transcribe(chunk)
      }
      return updates
    } catch {
      failed = true
      throw error
    }
  }

  /// Flush the tail: drains the chunker exactly as the offline
  /// pass does at EOF. Idempotent after success; a throw taints
  /// the stream.
  public func finish() async throws -> [STTChunkedLiveFinal] {
    try beginStreamOperation()
    defer { busy = false }
    if finished { return [] }
    do {
      var updates: [STTChunkedLiveFinal] = []
      while let chunk = chunker.next(final: true) {
        updates += try await transcribe(chunk)
      }
      finished = true
      return updates
    } catch {
      failed = true
      throw error
    }
  }

  /// Fixed-length chunks (and tiny maximums, whose boundary is
  /// fixed at the maximum) declare as soon as they fill;
  /// searched chunks declare once the full analysis window
  /// exists, so the boundary matches a complete
  /// quiet-boundary search.
  private var declarationThreshold: Int {
    if runtime.recordingFixedChunks || maximumSamples < 6400 {
      return maximumSamples + 1
    }
    return maximumSamples + Self.declarationOvershootSamples
  }

  private func beginStreamOperation() throws {
    guard !busy else { throw STTError.busy }
    guard !borrowReleased else {
      throw STTError.invalidState("chunked live tier is unloaded; prepare again")
    }
    guard !failed else {
      throw STTError.invalidState(
        "chunked live stream failed; reset and replay, or fall back to the offline pass")
    }
    busy = true
  }

  private func transcribe(_ chunk: STTAudioChunk) async throws -> [STTChunkedLiveFinal] {
    guard !chunk.pcm.isEmpty else { return [] }
    // A busy runtime (transient concurrent pass on a shared
    // runtime) must not lose the already-consumed chunk:
    // retry briefly before giving up and tainting the stream.
    var attempts = 0
    while true {
      do {
        let segments = try await STTBatchRecording.recognize([chunk], runtime: runtime)
        return segments.map {
          STTChunkedLiveFinal(
            text: $0.text, draft: $0.draft, tokenIDs: $0.tokenIDs, wordTimings: $0.wordTimings,
            tokenTimings: $0.tokenTimings, startSample: $0.startSample, sampleCount: $0.sampleCount)
        }
      } catch {
        if case STTError.busy = error, attempts < 50 {
          attempts += 1
          try Task.checkCancellation()
          try await Task.sleep(for: .milliseconds(100))
          continue
        }
        throw error
      }
    }
  }
}
