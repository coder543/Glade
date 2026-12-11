import Foundation

/// One finalized chunk from a chunked live quality tier.
public struct STTChunkedLiveFinal: Sendable {
  public let text: String
  public let draft: String
  public let tokenIDs: [Int]
  /// Relative to this chunk's start, not the stream's.
  public let wordTimings: [STTWordTiming]?
  /// Relative to this chunk's start, not the stream's.
  public let tokenTimings: [STTTokenTiming]?
  /// Span covered by this chunk, in samples from stream start.
  public let startSample: Int64
  public let sampleCount: Int
  /// True for a temporary preview decode (see
  /// `STTChunkedLiveQualityTier/endChunk(recompute:)`): the span
  /// is NOT finalized — it will be emitted again, recomputed in
  /// full, when the chunk actually closes. Clients must not
  /// commit preview text or advance coverage past it.
  public let isPreview: Bool

  public init(
    text: String, draft: String = "", tokenIDs: [Int] = [], wordTimings: [STTWordTiming]? = nil,
    tokenTimings: [STTTokenTiming]? = nil, startSample: Int64, sampleCount: Int,
    isPreview: Bool = false
  ) {
    self.text = text
    self.draft = draft
    self.tokenIDs = tokenIDs
    self.wordTimings = wordTimings
    self.tokenTimings = tokenTimings
    self.startSample = startSample
    self.sampleCount = sampleCount
    self.isPreview = isPreview
  }
}

/// Quality tier of a tiered live transcriber: a final-model
/// driver that consumes captured PCM and emits finalized chunk
/// updates with long latency. `STTCohere2ChunkedLiveTranscriber`
/// is the current conformer (Cohere Transcribe 2.x class);
/// future final models conform by providing their own chunking
/// logic behind the same feed/finish shape. Obtain tiers from
/// `SpeechTranscriberLease.chunkedLiveQualityTier` so runtime
/// borrowing/coexistence is managed by the lease, not clients.
public protocol STTChunkedLiveQualityTier: Sendable {
  func prepare() async throws
  func process(samples: STTMono16kPCM) async throws -> [STTChunkedLiveFinal]
  /// Ends the current chunk immediately: pending audio is
  /// decoded as chunk(s) now and the stream continues with
  /// spans starting after them. Callers trigger this at
  /// speech pauses to trade a little context for latency;
  /// boundaries remain contiguous (no holes, no overlap).
  /// Default no-op (empty): tiers that only declare at
  /// fixed boundaries simply never flush early.
  func endChunk() async throws -> [STTChunkedLiveFinal]
  /// Pause-triggered preview decode with recomputation:
  /// `recompute: true` decodes the current pending chunk span
  /// WITHOUT consuming it and returns it flagged `isPreview`;
  /// the chunk stays open, so its natural declaration (or
  /// `finish()`) later recomputes the full span including the
  /// previewed audio — no context is lost at the preview seam,
  /// at the cost of decoding the span twice. A throw leaves
  /// the stream fully intact (nothing was consumed), unlike
  /// `endChunk()`. `recompute: false` is exactly `endChunk()`.
  /// Default: no preview support (`[]` for `true`, the
  /// committing flush for `false`).
  func endChunk(recompute: Bool) async throws -> [STTChunkedLiveFinal]
  func finish() async throws -> [STTChunkedLiveFinal]
  func reset() async throws
  func unload() async throws
  /// Whether the tier is suspended: runtime released but
  /// stream state retained for a later `prepare()`. A flush
  /// (`endChunk`) against a suspended tier is a no-op, not a
  /// failure — it presents no audio, so it must not latch
  /// quality off permanently. Default false.
  var isSuspended: Bool { get async }
  /// Requirement (not extension-only) so suspend dispatches
  /// dynamically through the existential the wrapper holds;
  /// the extension below provides the default witness.
  func suspend() async throws
}

extension STTChunkedLiveQualityTier {
  /// Releases loaded graphs (and any lease borrow) while
  /// preserving stream state: the next `prepare()` must
  /// resume the same stream — chunk boundaries and sample
  /// counters retained — throwing `unsupportedConfiguration`
  /// rather than silently restarting spans mid-stream if it
  /// cannot. (A previously failed stream still requires
  /// `reset()` after `prepare()`.) Default no-op: tiers
  /// without a releasable runtime simply stay resident, state
  /// naturally intact.
  public func suspend() async throws {}
  public func endChunk() async throws -> [STTChunkedLiveFinal] { [] }
  public func endChunk(recompute: Bool) async throws -> [STTChunkedLiveFinal] {
    recompute ? [] : try await endChunk()
  }
  public var isSuspended: Bool { get async { false } }
}

extension STTCohere2ChunkedLiveTranscriber: STTChunkedLiveQualityTier {}

private final class TieredDraftUpdateBox<Update: Sendable>: @unchecked Sendable {
  private let lock = NSLock()
  private var values: [Update] = []
  func append(_ value: Update) { lock.withLock { values.append(value) } }
  var snapshot: [Update] { lock.withLock { values } }
}

/// Two-tier live transcriber: a low-latency draft driver owns
/// the in-progress span while a quality (final-model) tier
/// emits finalized chunks behind it. Clients feed captured PCM
/// and receive both tiers' updates; finalized quality chunks
/// supersede the draft for their spans in the client.
///
/// Catch-up: the caller reports the backlog remaining after
/// each buffer (`backlogSecondsRemaining`). While the backlog
/// exceeds `draftCatchUpThresholdSeconds`, the draft tier is
/// not fed at all — replaying draft audio the quality tier
/// will finalize anyway is wasted compute, and the draft's
/// preview stream (e.g. Nemotron's low-latency half) already
/// never replays backlog. When the backlog falls within the
/// threshold, the draft resumes: it is reset first, so the
/// resumed span is a fresh continuous draft segment starting
/// exactly at the resume sample (skipped audio is covered by
/// quality finals, not by a discontinuous draft stream). The
/// draft then runs with the catch-up policy until the backlog
/// drains, then live.
///
/// Draft conformers must deliver `onUpdate` synchronously
/// during `process` (the shipped Nemotron tiers do); a draft
/// whose callbacks land after `process` returns can lose its
/// final update to the returned-value fallback logic here.
///
/// `process`/`finish` accept an optional `onUpdate` invoked
/// (and awaited) as each update is produced, so a slow quality
/// tier does not delay draft preview delivery; returned arrays
/// are unchanged. A tier error that is a `CancellationError`
/// while the caller's task is NOT cancelled (e.g. a lease
/// reporting language-mismatch-while-in-use the same way) is
/// treated as that tier failing — latched off — rather than
/// cancelling the stream. Genuine cancellation of `process`
/// throws and taints the stream (a tier may already have
/// consumed the buffer): reset and replay, or fall back.
/// `finish` never throws for tier failures: it latches the
/// failed tier and delivers what completed, so callers can
/// reject partial captures via the failure flags/coverage.
public actor STTTieredLiveTranscriber<Draft: STTLiveTranscribing>: Sendable {
  public enum Update: Sendable {
    case draft(Draft.Update, segmentStartSample: Int64)
    case finalized(STTChunkedLiveFinal)
    case draftFinal(Draft.Update, segmentStartSample: Int64)
  }

  private let draft: Draft
  private let quality: any STTChunkedLiveQualityTier
  private let draftCatchUpThresholdSeconds: Double

  private var busy = false
  private var finished = false
  /// Set at finish; cleared only when both tiers actually
  /// reset. A tier whose prepare failed skips its reset, so
  /// the next prepare must re-attempt it instead of treating
  /// the stream as already reset.
  private var streamResetPending = false
  private var draftFailed = false
  private var qualityFailed = false
  /// Origin of the quality latch: true only when it was set
  /// by a failed `prepare()` (the tier's stream state is
  /// intact and retryable), false for mid-stream failures
  /// (process/finish/reset), whose timelines have gaps only
  /// a reset heals. Prepare retry keys off this.
  private var qualityPrepareFailed = false
  /// Whether the draft tier is currently being fed. Reset on
  /// (re)activation after a skipped backlog.
  private var draftActive = false
  /// Backlog hysteresis for draft suppression: set when the
  /// backlog exceeds the threshold, cleared only when it falls
  /// to half the threshold — hovering at the boundary must not
  /// reset/reactivate the draft (an Apple draft reset is a
  /// full session teardown) on alternating buffers.
  private var draftSuppressed = false
  private var draftSegmentStart: Int64 = 0
  /// Total samples presented to the wrapper (both tiers' timeline).
  public private(set) var fedSamples: Int64 = 0
  /// End sample of the last finalized quality chunk delivered.
  public private(set) var finalizedThroughSample: Int64 = 0

  public init(
    draft: Draft,
    quality: any STTChunkedLiveQualityTier,
    draftCatchUpThresholdSeconds: Double = 60
  ) {
    self.draft = draft
    self.quality = quality
    self.draftCatchUpThresholdSeconds = draftCatchUpThresholdSeconds
  }

  public var draftTierFailed: Bool { draftFailed }
  public var qualityTierFailed: Bool { qualityFailed }
  /// Whether the stream is finished (or tainted finished by
  /// genuine cancellation): suspend/prepare semantics differ
  /// from a live stream, so callers retaining state across a
  /// pause must check this before suspending.
  public var isFinished: Bool { finished }

  /// Prepares both tiers, clearing prior failure latches first
  /// (so suspend → prepare resumes cleanly). A quality latch
  /// from a failed preparation retries on the next prepare
  /// only until audio is fed — the first buffer fed while
  /// latched converts it to a mid-stream latch (healing
  /// across the hole would splice chunk spans); only
  /// mid-stream failure latches skip re-preparation until
  /// reset. A finished stream
  /// is reset for a fresh stream (counters and both tiers);
  /// a suspended stream is not. A single tier failing
  /// preparation degrades the wrapper to the other tier
  /// instead of failing the whole transcriber; throws only on
  /// cancellation, or when both tiers are failed after this
  /// prepare (a preserved quality latch plus a draft
  /// preparation failure counts). Exception: after a
  /// finished stream, a tier that fails preparation leaves
  /// the stream finished (process throws) until a re-prepare
  /// resets both tiers, so no degraded window can be fed and
  /// then silently discarded by the retry.
  public func prepare() async throws {
    guard !busy else { throw STTError.busy }
    busy = true
    defer { busy = false }
    let wasFinished = finished || streamResetPending
    let qualityFailedBeforePrepare = qualityFailed
    let qualityPrepareFailedBeforePrepare = qualityPrepareFailed
    draftFailed = false
    qualityFailed = false
    qualityPrepareFailed = false
    var draftError: Error?
    var qualityError: Error?
    do { try await draft.prepare() } catch { draftError = error }
    // A preserved mid-stream quality latch will keep the
    // tier off regardless (preservation below), so don't
    // re-borrow/prepare it only to hold the lease borrow
    // for the rest of the segment. A latch from a failed
    // preparation is retryable (the tier kept its stream
    // state; e.g. a resume-prepare cancelled by a background
    // flap), so preparation is attempted again.
    // Finished-stream prepares always prepare both.
    if wasFinished || !qualityFailedBeforePrepare || qualityPrepareFailedBeforePrepare {
      do { try await quality.prepare() } catch { qualityError = error }
    }
    draftFailed = draftError != nil
    qualityFailed = qualityError != nil
    qualityPrepareFailed = qualityError != nil
    // A quality latch from mid-stream failure survives a
    // non-finished prepare: the tier's timeline has a gap
    // that only a reset (finished-stream prepare) heals;
    // reactivating it here would misalign its finals
    // against the wrapper timeline. (The draft heals via
    // its reactivation reset instead.)
    if !wasFinished && qualityFailedBeforePrepare && !qualityPrepareFailedBeforePrepare {
      qualityFailed = true
    }
    // Genuine cancellation dominates any tier failure shape.
    // A CancellationError from a tier while THIS task is not
    // cancelled is a tier failure (latched above), not stream
    // cancellation. `finished` clears only past this point, so
    // a cancelled prepare leaves the finished-stream reset
    // armed for the retry. On a wasFinished stream the cancel
    // also latches quality: the stream stays finished, and
    // flag-based consumers must not read that as success
    // (the retry prepare recomputes latches from tier
    // outcomes, so the latch cannot poison a healed stream).
    do { try Task.checkCancellation() } catch {
      if wasFinished {
        qualityFailed = true
        qualityPrepareFailed = false
      }
      throw error
    }
    if draftFailed && qualityFailed {
      throw draftError ?? STTError.invalidState("tiered live prepare failed on both tiers")
    }
    if wasFinished {
      if !draftFailed {
        do { try await draft.reset() } catch { draftFailed = true }
      }
      if !qualityFailed {
        do { try await quality.reset() } catch {
          qualityFailed = true
          qualityPrepareFailed = false
        }
      }
      do { try Task.checkCancellation() } catch {
        // Resets may have completed anyway (non-cooperative
        // resets ignore task cancellation): latch quality so
        // finish() on the still-finished stream cannot report
        // silent success. Counters are NOT zeroed yet (below),
        // so coverage stays honest for the preserved stream.
        qualityFailed = true
        qualityPrepareFailed = false
        throw error
      }
      if draftFailed && qualityFailed {
        throw STTError.invalidState("tiered live reset for a new stream failed on both tiers")
      }
      // Clears only once BOTH tiers reset, so a cancelled or
      // degraded prepare leaves the stream finished (process
      // throws) with the reset armed for retry — feeding a
      // degraded window and re-preparing would discard the
      // healthy tier's undeclared audio. Counters zero only
      // here, on the healed path: a cancelled or degraded
      // prepare preserves the prior stream's coverage instead
      // of settling into a silent-empty state (finished with
      // zeroed counters and no failure flag).
      if !draftFailed && !qualityFailed {
        fedSamples = 0
        finalizedThroughSample = 0
        draftSegmentStart = 0
        draftActive = false
        draftSuppressed = false
        finished = false
        streamResetPending = false
      }
    }
  }

  public func process(
    pcm: STTMono16kPCM, backlogSecondsRemaining: Double = 0,
    onUpdate: (@Sendable (Update) async -> Void)? = nil
  ) async throws -> [Update] {
    if qualityPrepareFailed {
      // Any process attempt while the prepare-failure latch
      // is active converts it to a mid-stream latch: callers
      // count the buffer as presented before the wrapper's
      // entry guards can reject it, and feeding the draft
      // while skipping quality holes the tier timeline —
      // healing across either hole would splice chunk spans.
      // Retry therefore applies only when no process call
      // intervened (the cancelled-prepare flap).
      qualityPrepareFailed = false
    }
    guard !busy else { throw STTError.busy }
    guard !finished else {
      throw STTError.invalidState("tiered live stream is finished; reset to start a new stream")
    }
    try Task.checkCancellation()
    if draftFailed && qualityFailed {
      throw STTError.invalidState("tiered live transcriber failed on both tiers; prepare again")
    }
    busy = true
    defer { busy = false }

    let bufferStart = fedSamples
    fedSamples += Int64(pcm.count)
    // Reference box: a local closure capturing a var across
    // the onUpdate await would be a sending race.
    let collected = TieredDraftUpdateBox<Update>()
    func emit(_ update: Update) async {
      collected.append(update)
      await onUpdate?(update)
    }

    if backlogSecondsRemaining > draftCatchUpThresholdSeconds {
      draftSuppressed = true
    } else if backlogSecondsRemaining <= draftCatchUpThresholdSeconds / 2 {
      draftSuppressed = false
    }
    let feedDraft = !draftFailed && !draftSuppressed
    if feedDraft {
      if !draftActive {
        do {
          try await draft.reset()
          draftActive = true
          draftSegmentStart = bufferStart
        } catch {
          if error is CancellationError, Task.isCancelled {
            // Genuine cancellation taints the stream: a tier
            // may or may not have consumed this buffer, so
            // continuation would misalign finals against the
            // wrapper timeline. Block feeding until reset, and
            // latch both tiers so flag-based consumers see this
            // stream as failed (finish() early-returns quietly
            // on a finished stream). Reset/prepare recompute
            // the latches from tier outcomes, so the latching
            // marks only this stream.
            finished = true
            streamResetPending = true
            draftFailed = true
            qualityFailed = true
            qualityPrepareFailed = false
            throw error
          }
          if case STTError.busy = error {
            // Retry the reset on the next buffer; do not latch
            // the draft off for transient contention.
            draftActive = false
          } else {
            draftFailed = true
            draftActive = false
          }
        }
      }
      if draftActive {
        do {
          for update in try await feedDraftTier(pcm, backlogSecondsRemaining: backlogSecondsRemaining) {
            await emit(update)
          }
        } catch {
          if error is CancellationError, Task.isCancelled {
            // Genuine cancellation taints the stream: a tier
            // may or may not have consumed this buffer, so
            // continuation would misalign finals against the
            // wrapper timeline. Block feeding until reset, and
            // latch both tiers so flag-based consumers see this
            // stream as failed (finish() early-returns quietly
            // on a finished stream). Reset/prepare recompute
            // the latches from tier outcomes, so the latching
            // marks only this stream.
            finished = true
            streamResetPending = true
            draftFailed = true
            qualityFailed = true
            qualityPrepareFailed = false
            throw error
          }
          if case STTError.busy = error {
            // Transient contention (e.g. a concurrent pass on
            // a shared runtime): skip this buffer's preview
            // instead of latching the draft off. Deactivate
            // so the next buffer resets the draft with its
            // segment starting at samples actually fed —
            // continuing would shift later draft word times
            // early by the missed buffer. Quality finals
            // cover the skipped span.
            draftActive = false
          } else {
            draftFailed = true
            draftActive = false
          }
        }
      }
    } else {
      draftActive = false
    }

    if !qualityFailed {
      do {
        let finals = try await quality.process(samples: pcm)
        for final in finals {
          finalizedThroughSample = final.startSample + Int64(final.sampleCount)
          await emit(.finalized(final))
        }
      } catch {
        // Genuine cancellation propagates and taints the
        // stream (fedSamples already advanced; the tier may
        // have consumed the buffer). A CancellationError while
        // this task is not cancelled is a tier failure:
        // latch quality off and keep the draft updates.
        // Unlike the draft legs, a busy quality tier also
        // latches rather than skipping: the chunker cannot
        // hole a buffer without shifting later finals, so
        // latching (callers fall back to a final pass) is the
        // safe degradation. The shipped Cohere tier retries
        // runtime-busy internally before surfacing it here.
        if error is CancellationError, Task.isCancelled {
            // Genuine cancellation taints the stream: a tier
            // may or may not have consumed this buffer, so
            // continuation would misalign finals against the
            // wrapper timeline. Block feeding until reset, and
            // latch both tiers so flag-based consumers see this
            // stream as failed (finish() early-returns quietly
            // on a finished stream). Reset/prepare recompute
            // the latches from tier outcomes, so the latching
            // marks only this stream.
            finished = true
            streamResetPending = true
            draftFailed = true
            qualityFailed = true
            qualityPrepareFailed = false
            throw error
          }
        qualityFailed = true
        qualityPrepareFailed = false
      }
    }
    return collected.snapshot
  }

  /// Ends the quality tier's current chunk now (callers
  /// trigger this at speech pauses): pending quality spans
  /// finalize early and later spans continue contiguously.
  /// A tier failure latches quality off like a process
  /// failure (including `STTError.busy` surfaced after the
  /// tier consumed a chunk); genuine cancellation taints
  /// the stream and rethrows, exactly like `process`. A
  /// finished or already-failed stream is a no-op —
  /// including a prepare-failed tier, whose retry stays
  /// available because a flush presents no new audio
  /// (unlike `process`, which converts the latch on entry).
  public func endChunk(
    onUpdate: (@Sendable (Update) async -> Void)? = nil
  ) async throws -> [Update] {
    try await endChunk(recompute: false, onUpdate: onUpdate)
  }

  /// Ends the quality tier's current chunk now, or — with
  /// `recompute: true` — previews it: pending audio is decoded
  /// and emitted flagged `isPreview` WITHOUT finalizing, so the
  /// chunk's natural declaration later recomputes the full span
  /// (preview finals never advance `finalizedThroughSample`).
  /// Preview failures never latch quality off (nothing was
  /// consumed, so the stream is intact) and genuine cancellation
  /// rethrows without tainting the stream; the committing form
  /// keeps the latch-and-taint contract above.
  public func endChunk(
    recompute: Bool,
    onUpdate: (@Sendable (Update) async -> Void)? = nil
  ) async throws -> [Update] {
    guard !busy else { throw STTError.busy }
    if finished || qualityFailed { return [] }
    try Task.checkCancellation()
    // Claim busy BEFORE any await (like every sibling entry
    // point): the isSuspended hop must not open a reentrancy
    // window for a concurrent process/finish/suspend.
    busy = true
    defer { busy = false }
    // A suspended tier (runtime released, stream retained)
    // has nothing to flush; no-op instead of latching quality
    // off for a flush that presented no audio.
    if await quality.isSuspended { return [] }
    try Task.checkCancellation()
    if finished || qualityFailed { return [] }
    let collected = TieredDraftUpdateBox<Update>()
    func emit(_ update: Update) async {
      collected.append(update)
      await onUpdate?(update)
    }
    do {
      for final in try await quality.endChunk(recompute: recompute) {
        if !final.isPreview {
          finalizedThroughSample = final.startSample + Int64(final.sampleCount)
        }
        await emit(.finalized(final))
      }
    } catch {
      if recompute {
        // Preview consumed nothing: genuine cancellation
        // propagates with the stream intact; any other failure
        // (busy, decode) is swallowed — the pending span still
        // declares naturally later. Never latch, never taint.
        if error is CancellationError, Task.isCancelled { throw error }
        return collected.snapshot
      }
      if error is CancellationError, Task.isCancelled {
        finished = true
        streamResetPending = true
        draftFailed = true
        qualityFailed = true
        qualityPrepareFailed = false
        throw error
      }
      // Any tier throw latches, busy included: the shipped
      // tier surfaces runtime-busy only after the chunker
      // consumed the chunk (retries exhausted), so a retry
      // could not recover it — latching here is the honest
      // contract. (Busy-at-entry from beginStreamOperation
      // never reaches this catch with a consumed chunk, but
      // serial wrapper use makes it unreachable regardless.)
      qualityFailed = true
      qualityPrepareFailed = false
    }
    return collected.snapshot
  }

  public func finish(
    onUpdate: (@Sendable (Update) async -> Void)? = nil
  ) async throws -> [Update] {
    guard !busy else { throw STTError.busy }
    if finished {
      streamResetPending = true
      return []
    }
    try Task.checkCancellation()
    busy = true
    defer { busy = false }
    // Reference box: a local closure capturing a var across
    // the onUpdate await would be a sending race.
    let collected = TieredDraftUpdateBox<Update>()
    func emit(_ update: Update) async {
      collected.append(update)
      await onUpdate?(update)
    }
    if !qualityFailed {
      do {
        for final in try await quality.finish() {
          finalizedThroughSample = final.startSample + Int64(final.sampleCount)
          await emit(.finalized(final))
        }
      } catch {
        // The tier API is array-or-throw: a throw during
        // finish loses that call's finals inside the tier.
        // Latch the tier failed (any error, cancellation
        // included) so callers reject the partial capture
        // and fall back, instead of silently winning a
        // truncated stream.
        qualityFailed = true
        qualityPrepareFailed = false
      }
    }
    if draftActive && !draftFailed {
      do {
        let final = try await draft.finish()
        await emit(.draftFinal(final, segmentStartSample: draftSegmentStart))
      } catch {
        draftFailed = true
      }
    }
    finished = true
    streamResetPending = true
    return collected.snapshot
  }

  public func reset() async throws {
    guard !busy else { throw STTError.busy }
    busy = true
    defer { busy = false }
    var draftError: Error?
    var qualityError: Error?
    do { try await draft.reset() } catch { draftError = error }
    do { try await quality.reset() } catch { qualityError = error }
    if draftError == nil && qualityError == nil {
      fedSamples = 0
      finalizedThroughSample = 0
      draftSegmentStart = 0
      draftActive = false
      draftSuppressed = false
      draftFailed = false
      qualityFailed = false
      qualityPrepareFailed = false
      finished = false
      streamResetPending = false
    } else {
      // Keep stream state so a retry re-attempts the failed
      // reset, and block feeding meanwhile: a tier that did
      // reset has restarted its timeline, so feeding would
      // misalign its finals against the preserved counters.
      // Per-tier latches reflect this attempt (a successful
      // reset clears a stale latch).
      finished = true
      draftActive = false
      draftFailed = draftError != nil
      qualityFailed = qualityError != nil
      qualityPrepareFailed = false
    }
    if let draftError { throw draftError }
    if let qualityError { throw qualityError }
  }

  /// Suspends both tiers, releasing their graphs, preserving
  /// stream state: the Cohere chunked tier ends its lease
  /// borrow and retains its chunker, so suspend → prepare
  /// resumes with identical chunk boundaries. (The lease
  /// may keep the prepared runtime resident until a deferred
  /// unload is honored; the borrow itself is released.)
  /// Callers must `prepare()` before processing again. The
  /// draft is deactivated: the next process resets it with a
  /// fresh segment start (draft updates are segment-relative,
  /// and a suspend/resume-seeded drafter such as Apple's
  /// would otherwise double-count the segment offset).
  public func suspend() async throws {
    guard !busy else { throw STTError.busy }
    busy = true
    defer { busy = false }
    var firstError: Error?
    do { try await draft.suspend() } catch { firstError = error }
    do { try await quality.suspend() } catch { if firstError == nil { firstError = error } }
    draftActive = false
    if let firstError { throw firstError }
  }

  public func unload() async throws {
    guard !busy else { throw STTError.busy }
    busy = true
    defer { busy = false }
    var draftError: Error?
    var qualityError: Error?
    do { try await draft.unload() } catch { draftError = error }
    do { try await quality.unload() } catch { qualityError = error }
    if draftError == nil && qualityError == nil {
      fedSamples = 0
      finalizedThroughSample = 0
      draftSegmentStart = 0
      draftActive = false
      draftSuppressed = false
      draftFailed = false
      qualityFailed = false
      qualityPrepareFailed = false
      finished = false
      streamResetPending = false
    } else {
      finished = true
      draftActive = false
      draftFailed = draftError != nil
      qualityFailed = qualityError != nil
      qualityPrepareFailed = false
    }
    if let draftError { throw draftError }
    if let qualityError { throw qualityError }
  }

  private func feedDraftTier(
    _ pcm: STTMono16kPCM, backlogSecondsRemaining: Double
  ) async throws -> [Update] {
    // The draft's onUpdate mirrors its returned updates; take
    // the callback stream when present so multi-update tiers
    // (dual preview) surface every update exactly once.
    let box = TieredDraftUpdateBox<Draft.Update>()
    let returned = try await draft.process(
      pcm: pcm,
      policy: backlogSecondsRemaining > 0 ? .catchUp : .live,
      onUpdate: { update in box.append(update) })
    let streamed = box.snapshot
    let values = streamed.isEmpty ? [returned] : streamed
    return values.map { .draft($0, segmentStartSample: draftSegmentStart) }
  }
}
