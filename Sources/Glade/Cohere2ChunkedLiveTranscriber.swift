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
  /// Set by `suspend()`: the chunker (with its undeclared
  /// tail and consumed counter) survives the runtime
  /// release, and the next `prepare()` resumes it instead
  /// of recreating it — chunk boundaries then continue
  /// exactly as if uninterrupted. Cleared by `prepare()`
  /// (success), `unload()`, and `reset()`.
  private var retainingChunker = false
  /// Owned-runtime suspend latch: a second suspend does not
  /// unload the runtime again. Cleared by prepare.
  private var suspended = false
  private var chunker: STTChunker
  private var busy = false
  private var finished = false
  private var failed = false
  /// Suspended (or unloaded, awaiting prepare): the stream
  /// operations throw until `prepare()` re-borrows/reloads.
  public var isSuspended: Bool { borrowReleased || suspended }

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
    guard onPrepare == nil || onUnload != nil else {
      // Re-borrowing without a borrow-release closure would
      // leak one lease borrow per suspend/failure cycle.
      throw STTError.unsupportedConfiguration(
        "chunked live re-borrow closure requires an onUnload borrow-release closure")
    }
    guard !ownsRuntime || onPrepare == nil else {
      // Adoption would swap the owned runtime without ever
      // unloading the replaced one.
      throw STTError.unsupportedConfiguration(
        "chunked live owned tiers cannot supply an onPrepare re-borrow closure")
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
          // An untouched chunker (nothing consumed or
          // buffered) has no spans to misalign: adopting a
          // different-geometry generation recreates it
          // safely and must not trap preparation forever —
          // for a smaller maximum as well as fixed-length.
          let chunkerIsEmpty = chunker.consumedSamples == 0 && chunker.bufferedSamples == 0
          guard !adopted.supportsRecordingVAD, adopted.recordingPauseDetectorDirectory == nil,
                adopted.maximumChunkSeconds >= maximumChunkSeconds || chunkerIsEmpty,
                try await adopted.makeRecordingChunker(maximumSeconds: maximumChunkSeconds) == nil else {
            throw STTError.unsupportedConfiguration(
              "re-borrowed runtime does not match the tier's chunking requirements")
          }
          // Recompute geometry for the adopted generation
          // (the lease path always holds the same model, so
          // this is a no-op there; direct consumers get
          // consistency). The chunker is built into a local
          // first so a throw here leaves nothing assigned.
          // Suspend-resume retains the chunker when the
          // geometry matches (the lease path always does):
          // restarting spans mid-stream would misalign every
          // later final against the caller's timeline, so a
          // geometry change fails loudly instead (the catch
          // below ends the borrow; a retry re-borrows).
          let newMaximum = min(maximumChunkSeconds, adopted.maximumChunkSeconds)
          // Invariant: the retained chunker's maximum equals
          // `maximumChunkSeconds` (creation clamps to it, and
          // the guard above forces `newMaximum` back to it —
          // except the empty-chunker recreation, which drops
          // the retained chunker), so comparing fixed-length
          // alone suffices here. If the maximum derivation
          // ever changes, compare maxima too.
          // An empty chunker whose maximum shrank is
          // recreated below (keeping it would desync its
          // declaration threshold from `newMaximum`).
          let keepChunker = retainingChunker
            && adopted.recordingFixedChunks == chunker.isFixedLength
            && !(chunkerIsEmpty && newMaximum < maximumChunkSeconds)
          guard !retainingChunker || keepChunker || chunkerIsEmpty else {
            throw STTError.unsupportedConfiguration(
              "re-borrowed runtime geometry changed; suspended chunked stream cannot resume")
          }
          let newChunker = keepChunker ? chunker : try STTChunker(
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
      // The lease path's borrow is genuinely held now: clear
      // the flag before preparing so a failed prepare retries
      // by re-preparing, not by borrowing again. Owned/manual
      // tiers have nothing to re-borrow, and their flag clears
      // only after a successful prepare below, so a failed
      // prepare leaves `beginStreamOperation` refusing feeds.
      if onPrepare == nil && !ownsRuntime && onUnload != nil {
        // A lease-style borrow was released by suspend or
        // unload, but no re-borrow closure was supplied:
        // preparing would run against a runtime whose
        // borrow ended. Fail loudly instead of running
        // unborrowed (a retry cannot help without onPrepare).
        throw STTError.unsupportedConfiguration(
          "chunked live tier borrow released without an onPrepare re-borrow closure")
      }
      if onPrepare != nil {
        borrowReleased = false
      }
    }
    if ownsRuntime {
      // An owned runtime is about to be (re)prepared: clear
      // the suspend latch up front so a failed prepare still
      // unloads on a later suspend/unload instead of
      // stranding a partially prepared runtime.
      suspended = false
    }
    try await runtime.prepare()
    // Prepare-after-finish resumes the same timeline on the
    // drained chunker (reset() restarts spans at zero); a
    // failed stream (failed latch) still requires reset(),
    // since its consumed chunks are lost.
    finished = false
    retainingChunker = false
    suspended = false
    if onPrepare == nil {
      borrowReleased = false
    }
  }

  /// Releases the runtime (only if this tier owns it) and
  /// ends any lease borrow exactly once, while retaining
  /// the chunker, its undeclared tail, and the
  /// finished/failed latches: the next `prepare()`
  /// re-borrows and resumes the same stream, so chunk
  /// boundaries continue as if uninterrupted. `reset()`
  /// discards the retained tail; `unload()` forgets it.
  public func suspend() async throws {
    guard !busy else { throw STTError.busy }
    busy = true
    defer { busy = false }
    var firstError: Error?
    if ownsRuntime && !suspended {
      do {
        try await runtime.unload()
        suspended = true
      } catch { firstError = error }
    }
    // Retain the chunker only on the actual borrow-release
    // transition: suspend-after-unload must not resurrect
    // retention on the fresh chunker unload installed (a
    // later geometry change would then trap preparation).
    if !borrowReleased {
      borrowReleased = true
      retainingChunker = true
      await onUnload?()
    }
    if let firstError { throw firstError }
  }

  /// Releases the runtime (only if this tier owns it), resets
  /// stream state, and releases any lease borrow exactly once.
  public func unload() async throws {
    guard !busy else { throw STTError.busy }
    busy = true
    defer { busy = false }
    var firstError: Error?
    if ownsRuntime && !suspended {
      do {
        try await runtime.unload()
        suspended = true
      } catch { firstError = error }
    }
    do {
      chunker = try STTChunker(
        maximumSeconds: maximumChunkSeconds, fixedLength: runtime.recordingFixedChunks)
    } catch {
      if firstError == nil { firstError = error }
    }
    finished = false
    failed = false
    retainingChunker = false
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
    retainingChunker = false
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

  /// Ends the current chunk now (pause-triggered flush):
  /// drains pending audio through the same decode path as
  /// `finish()`, but the stream continues — later chunks
  /// start after the flushed span. A throw taints the
  /// stream exactly like `process()`. After `finish()`,
  /// throws `invalidState` (unlike `finish()` itself).
  public func endChunk() async throws -> [STTChunkedLiveFinal] {
    try beginStreamOperation()
    defer { busy = false }
    guard !finished else {
      throw STTError.invalidState("chunked live stream is finished; reset to start a new stream")
    }
    do {
      var updates: [STTChunkedLiveFinal] = []
      while let chunk = chunker.next(final: true) {
        updates += try await transcribe(chunk)
      }
      return updates
    } catch {
      failed = true
      throw error
    }
  }

  /// Preview form of `endChunk()`: decodes the pending chunk span
  /// (the same span `next(final: true)` would emit) WITHOUT
  /// consuming it, flagged `isPreview`. The chunk stays open, so
  /// its natural declaration recomputes the full span later —
  /// the preview buys pause-time latency with no seam loss. A
  /// throw does NOT taint the stream (`failed` stays clear):
  /// nothing was consumed, so the span still declares normally.
  public func endChunk(recompute: Bool) async throws -> [STTChunkedLiveFinal] {
    guard recompute else { return try await endChunk() }
    try beginStreamOperation()
    defer { busy = false }
    guard !finished else {
      throw STTError.invalidState("chunked live stream is finished; reset to start a new stream")
    }
    guard let chunk = chunker.pendingChunk(final: true) else { return [] }
    return try await transcribe(chunk, isPreview: true)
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

  private func transcribe(_ chunk: STTAudioChunk, isPreview: Bool = false)
    async throws -> [STTChunkedLiveFinal]
  {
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
            tokenTimings: $0.tokenTimings, startSample: $0.startSample, sampleCount: $0.sampleCount,
            isPreview: isPreview)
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
