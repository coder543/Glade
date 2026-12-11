import Foundation
import Testing

@testable import Glade

struct TieredFakeDraftUpdate: Sendable {
  let text: String
  let samplesReceived: Int
}

private actor TieredFakeDraft: STTLiveTranscribing {
  typealias Update = TieredFakeDraftUpdate

  var fedSamples = 0
  var policies: [NemotronPreviewPolicy] = []
  var resetCount = 0
  var failNextProcess = false
  var busyNextProcess = false
  var cancelNextProcess = false
  func cancelNextProcessSet(_ value: Bool) { cancelNextProcess = value }
  var prepareFails = false
  var resetThrows = false
  var resetIgnoreCancelDelaySeconds: Double = 0
  var unloadThrows = false

  func prepare() async throws {
    if prepareFails { throw STTError.stageFailed("draft", "prepare boom") }
  }
  func setPrepareFails(_ value: Bool) { prepareFails = value }
  func setResetThrows(_ value: Bool) { resetThrows = value }
  func setUnloadThrows(_ value: Bool) { unloadThrows = value }
  func process(
    pcm: STTMono16kPCM, policy: NemotronPreviewPolicy,
    onUpdate: (@Sendable (TieredFakeDraftUpdate) async -> Void)?
  ) async throws -> TieredFakeDraftUpdate {
    if failNextProcess {
      failNextProcess = false
      throw STTError.stageFailed("draft", "boom")
    }
    if busyNextProcess {
      busyNextProcess = false
      throw STTError.busy
    }
    if cancelNextProcess {
      cancelNextProcess = false
      try await Task.sleep(for: .seconds(0.5))
      throw CancellationError()
    }
    fedSamples += pcm.count
    policies.append(policy)
    let update = TieredFakeDraftUpdate(text: "d\(fedSamples)", samplesReceived: fedSamples)
    await onUpdate?(update)
    return update
  }
  func finish() async throws -> TieredFakeDraftUpdate {
    TieredFakeDraftUpdate(text: "final-\(fedSamples)", samplesReceived: fedSamples)
  }
  func reset() async throws {
    if resetThrows { throw STTError.stageFailed("draft", "reset boom") }
    if resetIgnoreCancelDelaySeconds > 0 {
      // Non-cooperative reset: completes despite cancellation
      // (mirrors synchronous tier resets).
      try? await Task.sleep(for: .seconds(resetIgnoreCancelDelaySeconds))
    }
    resetCount += 1
    fedSamples = 0
  }
  func suspend() async throws {}
  func unload() async throws {
    if unloadThrows { throw STTError.stageFailed("draft", "unload boom") }
    fedSamples = 0
  }
}

private actor TieredFakeQuality: STTChunkedLiveQualityTier {
  var failNextProcess = false
  var cancelNextProcess = false
  var cancelDelayNextProcess = false
  var finishCancel = false
  var delayNextProcess = false
  var processCalls = 0
  private var fed: Int64 = 0
  private var emitted: Int64 = 0
  private let chunkSamples: Int64 = 32_000

  var prepareCount = 0
  var suspendCount = 0
  var prepareDelaySeconds: Double = 0
  var prepareFailsWithStageError = false
  var resetDelaySeconds: Double = 0
  var resetIgnoreCancelDelaySeconds: Double = 0
  var resetThrows = false
  var unloadThrows = false
  func setResetThrows(_ value: Bool) { resetThrows = value }
  func setUnloadThrows(_ value: Bool) { unloadThrows = value }

  func prepare() async throws {
    prepareCount += 1
    if prepareDelaySeconds > 0 {
      try? await Task.sleep(for: .seconds(prepareDelaySeconds))
    }
    if prepareFailsWithStageError {
      throw STTError.stageFailed("quality", "prepare boom")
    }
  }
  var failEndChunk = false
  var failEndChunkWithBusy = false
  var cancelNextEndChunk = false
  func setFailEndChunk(_ value: Bool) { failEndChunk = value }
  func setFailEndChunkWithBusy(_ value: Bool) { failEndChunkWithBusy = value }
  func setCancelNextEndChunk(_ value: Bool) { cancelNextEndChunk = value }
  var suspended = false
  func setSuspended(_ value: Bool) { suspended = value }
  var isSuspended: Bool { suspended }
  func suspend() async throws { suspendCount += 1 }
  func process(samples: STTMono16kPCM) async throws -> [STTChunkedLiveFinal] {
    processCalls += 1
    if cancelNextProcess {
      cancelNextProcess = false
      if cancelDelayNextProcess {
        cancelDelayNextProcess = false
        try await Task.sleep(for: .seconds(0.5))
      }
      throw CancellationError()
    }
    if failNextProcess {
      failNextProcess = false
      throw STTError.stageFailed("quality", "boom")
    }
    if delayNextProcess {
      delayNextProcess = false
      try await Task.sleep(for: .milliseconds(500))
    }
    fed += Int64(samples.count)
    var out: [STTChunkedLiveFinal] = []
    while fed - emitted >= chunkSamples {
      out.append(
        STTChunkedLiveFinal(
          text: "q", startSample: emitted, sampleCount: Int(chunkSamples)))
      emitted += chunkSamples
    }
    return out
  }
  var endChunkCalls = 0
  var previewFinals: [STTChunkedLiveFinal] = []
  var failPreview = false
  var recomputeCalls = 0
  func setPreviewFinals(_ value: [STTChunkedLiveFinal]) { previewFinals = value }
  func setFailPreview(_ value: Bool) { failPreview = value }
  func endChunk(recompute: Bool) async throws -> [STTChunkedLiveFinal] {
    guard recompute else { return try await endChunk() }
    recomputeCalls += 1
    if failPreview { throw STTError.stageFailed("quality", "preview boom") }
    return previewFinals
  }
  func endChunk() async throws -> [STTChunkedLiveFinal] {
    endChunkCalls += 1
    if cancelNextEndChunk {
      cancelNextEndChunk = false
      try await Task.sleep(for: .seconds(5))
    }
    if suspended { throw STTError.invalidState("chunked live tier is unloaded; prepare again") }
    if failEndChunkWithBusy { throw STTError.busy }
    if failEndChunk { throw STTError.stageFailed("quality", "endChunk boom") }
    guard fed > emitted else { return [] }
    let update = STTChunkedLiveFinal(
      text: "q", startSample: emitted, sampleCount: Int(fed - emitted))
    emitted = fed
    return [update]
  }
  func finish() async throws -> [STTChunkedLiveFinal] {
    if finishCancel {
      finishCancel = false
      throw CancellationError()
    }
    guard fed > emitted else { return [] }
    let update = STTChunkedLiveFinal(
      text: "tail", startSample: emitted, sampleCount: Int(fed - emitted))
    emitted = fed
    return [update]
  }
  func reset() async throws {
    if resetThrows { throw STTError.stageFailed("quality", "reset boom") }
    if resetIgnoreCancelDelaySeconds > 0 {
      try? await Task.sleep(for: .seconds(resetIgnoreCancelDelaySeconds))
    }
    if resetDelaySeconds > 0 {
      try await Task.sleep(for: .seconds(resetDelaySeconds))
    }
    fed = 0
    emitted = 0
  }
  func unload() async throws {
    if unloadThrows { throw STTError.stageFailed("quality", "unload boom") }
  }
}

private func tieredPCM(seconds: Double) throws -> STTMono16kPCM {
  try STTMono16kPCM(samples: Array(repeating: Float(0.01), count: Int(seconds * 16_000)))
}

@Test func tieredLiveFeedsBothTiersWhenLive() async throws {
  let draft = TieredFakeDraft()
  let tiered = STTTieredLiveTranscriber(draft: draft, quality: TieredFakeQuality())
  try await tiered.prepare()
  let updates = try await tiered.process(pcm: tieredPCM(seconds: 2))
  #expect(updates.count == 2)
  #expect(await draft.fedSamples == 32_000)
  #expect(await draft.policies == [.live])
  #expect(await tiered.finalizedThroughSample == 32_000)
}

@Test func tieredLiveSkipsDraftDuringBacklogThenResumesReset() async throws {
  let draft = TieredFakeDraft()
  let tiered = STTTieredLiveTranscriber(draft: draft, quality: TieredFakeQuality())
  try await tiered.prepare()

  // Backlog beyond threshold: draft untouched, quality fed.
  let skipped = try await tiered.process(pcm: tieredPCM(seconds: 2), backlogSecondsRemaining: 120)
  #expect(await draft.fedSamples == 0)
  #expect(skipped.contains { if case .finalized = $0 { true } else { false } })

  // Within threshold (final minute): draft resets, then feeds
  // with catch-up policy starting at this buffer's sample.
  let resumed = try await tiered.process(pcm: tieredPCM(seconds: 2), backlogSecondsRemaining: 30)
  #expect(await draft.resetCount == 1)
  #expect(await draft.fedSamples == 32_000)
  #expect(await draft.policies == [.catchUp])
  let draftStarts = resumed.compactMap { update -> Int64? in
    if case .draft(_, let start) = update { return start }
    return nil
  }
  #expect(draftStarts == [32_000])
}

@Test func tieredLiveDraftFailureIsolatesQualityTier() async throws {
  let draft = TieredFakeDraft()
  await draft.failNextProcessSet(true)
  let tiered = STTTieredLiveTranscriber(draft: draft, quality: TieredFakeQuality())
  try await tiered.prepare()
  let updates = try await tiered.process(pcm: tieredPCM(seconds: 2))
  #expect(updates.contains { if case .finalized = $0 { true } else { false } })
  #expect(await tiered.draftTierFailed)
  #expect(await tiered.qualityTierFailed == false)

  // Draft stays failed-off; quality keeps finalizing.
  let more = try await tiered.process(pcm: tieredPCM(seconds: 2))
  #expect(await draft.fedSamples == 0)
  #expect(more.contains { if case .finalized = $0 { true } else { false } })
}

@Test func tieredLiveFinishEmitsDraftFinalOnlyWhenDraftActive() async throws {
  let draft = TieredFakeDraft()
  let tiered = STTTieredLiveTranscriber(draft: draft, quality: TieredFakeQuality())
  try await tiered.prepare()
  _ = try await tiered.process(pcm: tieredPCM(seconds: 3), backlogSecondsRemaining: 120)
  let updates = try await tiered.finish()
  #expect(!updates.contains { if case .draftFinal = $0 { true } else { false } })
  #expect(updates.contains { if case .finalized = $0 { true } else { false } })
  #expect(await tiered.finalizedThroughSample == 48_000)
}

@Test func tieredLiveBusyDraftSkipsWithoutLatching() async throws {
  let draft = TieredFakeDraft()
  await draft.busyNextProcessSet(true)
  let tiered = STTTieredLiveTranscriber(draft: draft, quality: TieredFakeQuality())
  try await tiered.prepare()
  let updates = try await tiered.process(pcm: tieredPCM(seconds: 2))
  #expect(updates.contains { if case .finalized = $0 { true } else { false } })
  #expect(await tiered.draftTierFailed == false)
  let resumed = try await tiered.process(pcm: tieredPCM(seconds: 2))
  #expect(await draft.fedSamples == 32_000)
  // The busy buffer is skipped by a draft reset, so the new
  // segment starts at the next buffer's first sample instead
  // of continuing at a shifted position. (Reset count 2:
  // initial activation plus the post-busy reactivation.)
  #expect(await draft.resetCount == 2)
  let draftStarts = resumed.compactMap { update -> Int64? in
    if case .draft(_, let start) = update { return start }
    return nil
  }
  #expect(draftStarts == [32_000])
}

@Test func tieredLiveQualityFailureIsolatesAndResetClears() async throws {
  let draft = TieredFakeDraft()
  let quality = TieredFakeQuality()
  await quality.failNextProcessSet(true)
  let tiered = STTTieredLiveTranscriber(draft: draft, quality: quality)
  try await tiered.prepare()
  let updates = try await tiered.process(pcm: tieredPCM(seconds: 2))
  #expect(updates.contains { if case .draft = $0 { true } else { false } })
  #expect(await tiered.qualityTierFailed)
  try await tiered.reset()
  #expect(await tiered.qualityTierFailed == false)
  let afterReset = try await tiered.process(pcm: tieredPCM(seconds: 2))
  #expect(afterReset.contains { if case .finalized = $0 { true } else { false } })
}

@Test func tieredLiveSuspendDeactivatesDraftSegment() async throws {
  let draft = TieredFakeDraft()
  let quality = TieredFakeQuality()
  let tiered = STTTieredLiveTranscriber(draft: draft, quality: quality)
  try await tiered.prepare()
  _ = try await tiered.process(pcm: tieredPCM(seconds: 2))
  try await tiered.suspend()
  // Suspend forwards to the quality tier through the
  // existential (the Cohere tier's borrow release depends
  // on this dispatch reaching it).
  #expect(await quality.suspendCount == 1)
  try await tiered.prepare()
  let resumed = try await tiered.process(pcm: tieredPCM(seconds: 2))
  // Draft reset with a fresh segment at the resume sample.
  #expect(await draft.resetCount == 2)
  let draftStarts = resumed.compactMap { update -> Int64? in
    if case .draft(_, let start) = update { return start }
    return nil
  }
  #expect(draftStarts == [32_000])
}

@Test func tieredLiveBacklogHysteresisPreventsDraftChurn() async throws {
  let draft = TieredFakeDraft()
  let tiered = STTTieredLiveTranscriber(draft: draft, quality: TieredFakeQuality())
  try await tiered.prepare()
  _ = try await tiered.process(pcm: tieredPCM(seconds: 2), backlogSecondsRemaining: 120)
  #expect(await draft.fedSamples == 0)
  // Inside the hysteresis band (30 < backlog <= 60): still
  // suppressed, no draft reset/reactivation churn.
  _ = try await tiered.process(pcm: tieredPCM(seconds: 2), backlogSecondsRemaining: 45)
  #expect(await draft.fedSamples == 0)
  #expect(await draft.resetCount == 0)
  // At half threshold the draft resumes, reset once.
  _ = try await tiered.process(pcm: tieredPCM(seconds: 2), backlogSecondsRemaining: 30)
  #expect(await draft.resetCount == 1)
  #expect(await draft.fedSamples == 32_000)
}

@Test func tieredLivePrepareAfterFinishResetsToFreshStream() async throws {
  let draft = TieredFakeDraft()
  let tiered = STTTieredLiveTranscriber(draft: draft, quality: TieredFakeQuality())
  try await tiered.prepare()
  _ = try await tiered.process(pcm: tieredPCM(seconds: 2))
  _ = try await tiered.finish()
  try await tiered.prepare()
  let updates = try await tiered.process(pcm: tieredPCM(seconds: 2))
  #expect(await tiered.fedSamples == 32_000)
  let draftStarts = updates.compactMap { update -> Int64? in
    if case .draft(_, let start) = update { return start }
    return nil
  }
  #expect(draftStarts == [0])
  let finalStarts = updates.compactMap { update -> Int64? in
    if case .finalized(let final) = update { return final.startSample }
    return nil
  }
  #expect(finalStarts == [0])
}

@Test func tieredLivePrepareCancelledThrowsCancellation() async throws {
  let quality = TieredFakeQuality()
  await quality.prepareDelaySet(0.3)
  await quality.prepareFailsSet(true)
  let tiered = STTTieredLiveTranscriber(draft: TieredFakeDraft(), quality: quality)
  let task = Task { try await tiered.prepare() }
  try await Task.sleep(for: .milliseconds(50))
  task.cancel()
  do {
    try await task.value
    Issue.record("cancelled prepare should throw")
  } catch is CancellationError {
    // Genuine cancellation dominates the tier's stage failure.
  }
}

@Test func tieredLivePrepareAfterFinishCancelledDuringResetStaysArmed() async throws {
  let quality = TieredFakeQuality()
  await quality.resetDelaySet(0.3)
  let tiered = STTTieredLiveTranscriber(draft: TieredFakeDraft(), quality: quality)
  try await tiered.prepare()
  _ = try await tiered.process(pcm: tieredPCM(seconds: 2))
  _ = try await tiered.finish()
  let task = Task { try await tiered.prepare() }
  try await Task.sleep(for: .milliseconds(50))
  task.cancel()
  do {
    try await task.value
    Issue.record("prepare cancelled during resets should throw")
  } catch is CancellationError {}
  // The cancelled reset leaves the stream finished: process
  // is rejected until a successful prepare re-resets.
  do {
    _ = try await tiered.process(pcm: tieredPCM(seconds: 2))
    Issue.record("process on a finished stream should throw")
  } catch let error as STTError {
    if case .invalidState = error {} else { Issue.record("expected invalidState, got \(error)") }
  }
  try await tiered.prepare()
  _ = try await tiered.process(pcm: tieredPCM(seconds: 2))
  #expect(await tiered.fedSamples == 32_000)
}

@Test func tieredLivePrepareAfterFinishCancelledWithCompletingResetsStaysHonest() async throws {
  let draft = TieredFakeDraft()
  let quality = TieredFakeQuality()
  let tiered = STTTieredLiveTranscriber(draft: draft, quality: quality)
  try await tiered.prepare()
  _ = try await tiered.process(pcm: tieredPCM(seconds: 2))
  _ = try await tiered.finish()
  // Non-cooperative resets complete despite cancellation:
  // the prepare must not settle into finished + zeroed
  // counters + clear flags (a silent-empty success).
  await draft.resetIgnoreCancelDelaySet(0.3)
  await quality.resetIgnoreCancelDelaySet(0.3)
  let task = Task { try await tiered.prepare() }
  try await Task.sleep(for: .milliseconds(50))
  task.cancel()
  do {
    try await task.value
    Issue.record("prepare cancelled during resets should throw")
  } catch is CancellationError {}
  #expect(await tiered.fedSamples == 32_000)
  #expect(await tiered.finalizedThroughSample == 32_000)
  #expect(await tiered.qualityTierFailed)
  let tail = try await tiered.finish()
  #expect(tail.isEmpty)
  #expect(await tiered.qualityTierFailed)
  await draft.resetIgnoreCancelDelaySet(0)
  await quality.resetIgnoreCancelDelaySet(0)
  try await tiered.prepare()
  #expect(await tiered.fedSamples == 0)
  #expect(await tiered.qualityTierFailed == false)
  _ = try await tiered.process(pcm: tieredPCM(seconds: 2))
  #expect(await tiered.fedSamples == 32_000)
}

@Test func tieredLivePrepareAfterFinishCancelledBeforeResetsLatchesQuality() async throws {
  let quality = TieredFakeQuality()
  let tiered = STTTieredLiveTranscriber(draft: TieredFakeDraft(), quality: quality)
  try await tiered.prepare()
  _ = try await tiered.process(pcm: tieredPCM(seconds: 2))
  _ = try await tiered.finish()
  // Cancel lands during tier prepares (the fake's delay is
  // non-cooperative, so prepare completes and the entry
  // cancellation check throws): the wasFinished latch must
  // mark the still-finished stream failed, with the prior
  // stream's counters preserved — never a silent-empty state.
  await quality.prepareDelaySet(0.3)
  let task = Task { try await tiered.prepare() }
  try await Task.sleep(for: .milliseconds(50))
  task.cancel()
  do {
    try await task.value
    Issue.record("cancelled prepare should throw")
  } catch is CancellationError {}
  #expect(await tiered.fedSamples == 32_000)
  #expect(await tiered.qualityTierFailed)
  let tail = try await tiered.finish()
  #expect(tail.isEmpty)
  #expect(await tiered.qualityTierFailed)
  await quality.prepareDelaySet(0)
  try await tiered.prepare()
  #expect(await tiered.fedSamples == 0)
  #expect(await tiered.qualityTierFailed == false)
  _ = try await tiered.process(pcm: tieredPCM(seconds: 2))
  #expect(await tiered.fedSamples == 32_000)
}

@Test func tieredLivePrepareAfterFinishSingleTierFailureStaysFinished() async throws {
  let quality = TieredFakeQuality()
  let tiered = STTTieredLiveTranscriber(draft: TieredFakeDraft(), quality: quality)
  try await tiered.prepare()
  _ = try await tiered.process(pcm: tieredPCM(seconds: 2))
  _ = try await tiered.finish()
  await quality.prepareFailsSet(true)
  // Degraded prepare resolves but the stream stays finished:
  // process is rejected rather than feeding a window that a
  // later re-prepare would silently discard.
  try await tiered.prepare()
  #expect(await tiered.qualityTierFailed)
  do {
    _ = try await tiered.process(pcm: tieredPCM(seconds: 2))
    Issue.record("process should throw while a tier reset is still pending")
  } catch let error as STTError {
    if case .invalidState = error {} else { Issue.record("expected invalidState, got \(error)") }
  }
  await quality.prepareFailsSet(false)
  try await tiered.prepare()
  _ = try await tiered.process(pcm: tieredPCM(seconds: 2))
  #expect(await tiered.fedSamples == 32_000)
  #expect(await tiered.qualityTierFailed == false)
}

@Test func tieredLiveResetFailurePreservesFinishedStream() async throws {
  let draft = TieredFakeDraft()
  let quality = TieredFakeQuality()
  let tiered = STTTieredLiveTranscriber(draft: draft, quality: quality)
  try await tiered.prepare()
  _ = try await tiered.process(pcm: tieredPCM(seconds: 2))
  _ = try await tiered.finish()
  await quality.setResetThrows(true)
  do {
    try await tiered.reset()
    Issue.record("reset should rethrow the tier failure")
  } catch let error as STTError {
    if case .stageFailed = error {} else { Issue.record("expected stageFailed, got \(error)") }
  }
  // Stream state preserved: still finished, counters intact.
  #expect(await tiered.fedSamples == 32_000)
  do {
    _ = try await tiered.process(pcm: tieredPCM(seconds: 2))
    Issue.record("process should throw while finished")
  } catch let error as STTError {
    if case .invalidState = error {} else { Issue.record("expected invalidState, got \(error)") }
  }
  await quality.setResetThrows(false)
  try await tiered.reset()
  _ = try await tiered.process(pcm: tieredPCM(seconds: 2))
  #expect(await tiered.fedSamples == 32_000)
}

@Test func tieredLiveUnloadFailurePreservesCounters() async throws {
  let draft = TieredFakeDraft()
  let tiered = STTTieredLiveTranscriber(draft: draft, quality: TieredFakeQuality())
  try await tiered.prepare()
  _ = try await tiered.process(pcm: tieredPCM(seconds: 2))
  await draft.setUnloadThrows(true)
  do {
    try await tiered.unload()
    Issue.record("unload should rethrow the tier failure")
  } catch let error as STTError {
    if case .stageFailed = error {} else { Issue.record("expected stageFailed, got \(error)") }
  }
  #expect(await tiered.fedSamples == 32_000)
  // Failed unload also blocks feeding until a successful retry.
  do {
    _ = try await tiered.process(pcm: tieredPCM(seconds: 2))
    Issue.record("process should throw after failed unload")
  } catch let error as STTError {
    if case .invalidState = error {} else { Issue.record("expected invalidState, got \(error)") }
  }
  await draft.setUnloadThrows(false)
  try await tiered.unload()
  #expect(await tiered.fedSamples == 0)
}

@Test func tieredLiveBothTiersFailingPrepareRejectsProcess() async throws {
  let draft = TieredFakeDraft()
  let quality = TieredFakeQuality()
  await draft.setPrepareFails(true)
  await quality.prepareFailsSet(true)
  let tiered = STTTieredLiveTranscriber(draft: draft, quality: quality)
  do {
    try await tiered.prepare()
    Issue.record("both-fail prepare should throw")
  } catch let error as STTError {
    if case .stageFailed = error {} else { Issue.record("expected stageFailed, got \(error)") }
  }
  do {
    _ = try await tiered.process(pcm: tieredPCM(seconds: 2))
    Issue.record("process with both tiers failed should throw, not silently consume")
  } catch let error as STTError {
    if case .invalidState = error {} else { Issue.record("expected invalidState, got \(error)") }
  }
  #expect(await tiered.fedSamples == 0)
}

@Test func tieredLivePartialResetFailureOnLiveStreamBlocksProcess() async throws {
  let draft = TieredFakeDraft()
  let quality = TieredFakeQuality()
  let tiered = STTTieredLiveTranscriber(draft: draft, quality: quality)
  try await tiered.prepare()
  _ = try await tiered.process(pcm: tieredPCM(seconds: 2))
  await quality.setResetThrows(true)
  do {
    try await tiered.reset()
    Issue.record("reset should rethrow the tier failure")
  } catch let error as STTError {
    if case .stageFailed = error {} else { Issue.record("expected stageFailed, got \(error)") }
  }
  // Counters preserved, but feeding is blocked: the draft
  // already reset its timeline, so consuming more audio
  // would misalign finals against the preserved counters.
  #expect(await tiered.fedSamples == 32_000)
  do {
    _ = try await tiered.process(pcm: tieredPCM(seconds: 2))
    Issue.record("process should throw until a successful reset")
  } catch let error as STTError {
    if case .invalidState = error {} else { Issue.record("expected invalidState, got \(error)") }
  }
  #expect(await tiered.fedSamples == 32_000)
  await quality.setResetThrows(false)
  try await tiered.reset()
  #expect(await tiered.fedSamples == 0)
  _ = try await tiered.process(pcm: tieredPCM(seconds: 2))
  #expect(await tiered.fedSamples == 32_000)
}

@Test func tieredLiveQualityLatchSurvivesPrepareUntilReset() async throws {
  let draft = TieredFakeDraft()
  let quality = TieredFakeQuality()
  await quality.failNextProcessSet(true)
  let tiered = STTTieredLiveTranscriber(draft: draft, quality: quality)
  try await tiered.prepare()
  _ = try await tiered.process(pcm: tieredPCM(seconds: 2))
  #expect(await tiered.qualityTierFailed)
  let callsAtLatch = await quality.processCalls
  let preparesAtLatch = await quality.prepareCount
  // Suspend/resume-style re-prepare must not reactivate the
  // tier onto a restarted timeline mid-stream — and must not
  // even re-prepare it (no borrow held for a latched tier).
  try await tiered.prepare()
  #expect(await quality.prepareCount == preparesAtLatch)
  #expect(await tiered.qualityTierFailed)
  _ = try await tiered.process(pcm: tieredPCM(seconds: 2))
  #expect(await quality.processCalls == callsAtLatch)
  #expect(await draft.fedSamples == 64_000)
  // Finish + prepare resets both tiers and revives quality.
  _ = try await tiered.finish()
  try await tiered.prepare()
  #expect(await tiered.qualityTierFailed == false)
  _ = try await tiered.process(pcm: tieredPCM(seconds: 2))
  #expect(await quality.processCalls == callsAtLatch + 1)
}

@Test func tieredLiveQualityPrepareFailureRetriesOnNextPrepare() async throws {
  let draft = TieredFakeDraft()
  let quality = TieredFakeQuality()
  await quality.prepareFailsSet(true)
  let tiered = STTTieredLiveTranscriber(draft: draft, quality: quality)
  // A failed quality preparation degrades to draft-only
  // instead of failing the prepare (the draft is healthy).
  try await tiered.prepare()
  #expect(await tiered.qualityTierFailed)
  // No audio fed while latched (the cancelled-prepare flap
  // case): the latch origin is preparation, so the next
  // prepare retries it — the tier kept its stream state
  // and heals in place.
  await quality.prepareFailsSet(false)
  let preparesBeforeRetry = await quality.prepareCount
  try await tiered.prepare()
  #expect(await quality.prepareCount == preparesBeforeRetry + 1)
  #expect(await tiered.qualityTierFailed == false)
  _ = try await tiered.process(pcm: tieredPCM(seconds: 2))
  #expect(await quality.processCalls == 1)
  let finalizedThrough = await tiered.finalizedThroughSample
  let fedTotal = await tiered.fedSamples
  #expect(finalizedThrough == fedTotal)
}

@Test func tieredLiveQualityPrepareFailureLatchesAfterFeed() async throws {
  let draft = TieredFakeDraft()
  let quality = TieredFakeQuality()
  await quality.prepareFailsSet(true)
  let tiered = STTTieredLiveTranscriber(draft: draft, quality: quality)
  try await tiered.prepare()
  #expect(await tiered.qualityTierFailed)
  // Feeding while latched holes the tier timeline by this
  // buffer: the latch converts to mid-stream, so a later
  // prepare must NOT heal in place (that would splice
  // pre-hole audio with post-hole audio under shifted
  // spans). Only a reset (finish → prepare) revives it.
  _ = try await tiered.process(pcm: tieredPCM(seconds: 2))
  #expect(await quality.processCalls == 0)
  await quality.prepareFailsSet(false)
  let preparesAtLatch = await quality.prepareCount
  try await tiered.prepare()
  #expect(await quality.prepareCount == preparesAtLatch)
  #expect(await tiered.qualityTierFailed)
  _ = try await tiered.process(pcm: tieredPCM(seconds: 2))
  #expect(await quality.processCalls == 0)
  _ = try await tiered.finish()
  try await tiered.prepare()
  #expect(await tiered.qualityTierFailed == false)
  _ = try await tiered.process(pcm: tieredPCM(seconds: 2))
  #expect(await quality.processCalls == 1)
}

@Test func tieredLiveEndChunkFlushesPendingSpanAndStreamContinues() async throws {
  let draft = TieredFakeDraft()
  let quality = TieredFakeQuality()
  let tiered = STTTieredLiveTranscriber(draft: draft, quality: quality)
  try await tiered.prepare()
  func finalizedSpans(_ updates: [STTTieredLiveTranscriber<TieredFakeDraft>.Update]) -> [String] {
    updates.compactMap { update in
      if case .finalized(let final) = update { return "\(final.startSample):\(final.sampleCount)" }
      return nil
    }
  }
  // 1 s fed: below the fake's 2 s declaration span.
  _ = try await tiered.process(pcm: tieredPCM(seconds: 1))
  // Empty flush is a no-op after the pending span is taken.
  let flushed = try await tiered.endChunk()
  #expect(finalizedSpans(flushed) == ["0:16000"])
  #expect(await tiered.finalizedThroughSample == 16_000)
  let flushedAgain = try await tiered.endChunk()
  #expect(finalizedSpans(flushedAgain).isEmpty)
  // Stream continues contiguously: next declaration tiles.
  let continued = try await tiered.process(pcm: tieredPCM(seconds: 3))
  #expect(finalizedSpans(continued) == ["16000:32000"])
  let tail = try await tiered.finish()
  #expect(finalizedSpans(tail) == ["48000:16000"])
  // Flushing a finished stream is a no-op, unlike direct-tier endChunk:
  // the tier is not even called.
  let callsAtFinish = await quality.endChunkCalls
  let afterFinish = try await tiered.endChunk()
  #expect(finalizedSpans(afterFinish).isEmpty)
  #expect(await tiered.isFinished)
  #expect(await quality.endChunkCalls == callsAtFinish)
  #expect(await tiered.qualityTierFailed == false)
}

@Test func tieredLiveEndChunkFailureLatchesQuality() async throws {
  let draft = TieredFakeDraft()
  let quality = TieredFakeQuality()
  let tiered = STTTieredLiveTranscriber(draft: draft, quality: quality)
  try await tiered.prepare()
  _ = try await tiered.process(pcm: tieredPCM(seconds: 1))
  await quality.setFailEndChunk(true)
  // A flush failure latches quality off (like a process
  // failure) and returns nothing finalized for that call;
  // the draft preview keeps flowing.
  let flushed = try await tiered.endChunk()
  #expect(flushed.isEmpty)
  #expect(await tiered.qualityTierFailed)
  let callsAtLatch = await quality.processCalls
  _ = try await tiered.process(pcm: tieredPCM(seconds: 1))
  #expect(await quality.processCalls == callsAtLatch)
}

@Test func tieredLiveEndChunkWhileSuspendedIsNoOpNotLatch() async throws {
  let draft = TieredFakeDraft()
  let quality = TieredFakeQuality()
  let tiered = STTTieredLiveTranscriber(draft: draft, quality: quality)
  try await tiered.prepare()
  _ = try await tiered.process(pcm: tieredPCM(seconds: 1))
  // A flush against a suspended tier presents no audio, so
  // it must not poison the retained stream into a permanent
  // mid-stream latch: prepare resumes it afterwards.
  await quality.setSuspended(true)
  let flushed = try await tiered.endChunk()
  #expect(flushed.isEmpty)
  #expect(await tiered.qualityTierFailed == false)
  await quality.setSuspended(false)
  try await tiered.prepare()
  let resumed = try await tiered.endChunk()
  let spans = resumed.compactMap { update -> String? in
    if case .finalized(let final) = update { return "\(final.startSample):\(final.sampleCount)" }
    return nil
  }
  #expect(spans == ["0:16000"])
}

@Test func tieredLiveEndChunkBusyLatchesQuality() async throws {
  let draft = TieredFakeDraft()
  let quality = TieredFakeQuality()
  let tiered = STTTieredLiveTranscriber(draft: draft, quality: quality)
  try await tiered.prepare()
  _ = try await tiered.process(pcm: tieredPCM(seconds: 1))
  // The shipped tier surfaces busy only after consuming the
  // chunk (runtime retries exhausted), so the wrapper latches
  // exactly like any other flush failure — no phantom retry.
  await quality.setFailEndChunkWithBusy(true)
  let flushed = try await tiered.endChunk()
  #expect(flushed.isEmpty)
  #expect(await tiered.qualityTierFailed)
  let callsAtLatch = await quality.processCalls
  _ = try await tiered.process(pcm: tieredPCM(seconds: 1))
  #expect(await quality.processCalls == callsAtLatch)
}

@Test func tieredLiveEndChunkGenuineCancellationTaintsStream() async throws {
  let draft = TieredFakeDraft()
  let quality = TieredFakeQuality()
  let tiered = STTTieredLiveTranscriber(draft: draft, quality: quality)
  try await tiered.prepare()
  _ = try await tiered.process(pcm: tieredPCM(seconds: 1))
  await quality.setCancelNextEndChunk(true)
  let task = Task { try await tiered.endChunk() }
  try await Task.sleep(for: .milliseconds(50))
  task.cancel()
  do {
    _ = try await task.value
    Issue.record("genuinely cancelled endChunk should throw")
  } catch is CancellationError {}
  // Genuine cancellation during a flush taints like process:
  // stream finished, both tiers latched, reset required.
  #expect(await tiered.isFinished)
  #expect(await tiered.qualityTierFailed)
  #expect(await tiered.draftTierFailed)
}

@Test func tieredLivePreviewDoesNotAdvanceFinalizedThrough() async throws {
  let quality = TieredFakeQuality()
  let tiered = STTTieredLiveTranscriber(draft: TieredFakeDraft(), quality: quality)
  try await tiered.prepare()
  _ = try await tiered.process(pcm: tieredPCM(seconds: 1))
  // Preview emitted but not committed: coverage stays at zero
  // (no natural chunk has declared yet at 1 s).
  await quality.setPreviewFinals([
    STTChunkedLiveFinal(
      text: "preview", startSample: 0, sampleCount: 16_000, isPreview: true)
  ])
  let previews = try await tiered.endChunk(recompute: true)
  #expect(previews.count == 1)
  #expect(await quality.recomputeCalls == 1)
  #expect(await tiered.finalizedThroughSample == 0)
  #expect(await tiered.qualityTierFailed == false)
  // A subsequent real flush still declares the previewed span
  // for real (the preview consumed nothing).
  let flushed = try await tiered.endChunk()
  let flushedFinal = flushed.compactMap { update -> STTChunkedLiveFinal? in
    if case .finalized(let final) = update { return final }
    return nil
  }.first
  #expect(flushedFinal?.text == "q")
  #expect(flushedFinal?.isPreview == false)
}

@Test func tieredLivePreviewFailureDoesNotLatch() async throws {
  let quality = TieredFakeQuality()
  let tiered = STTTieredLiveTranscriber(draft: TieredFakeDraft(), quality: quality)
  try await tiered.prepare()
  _ = try await tiered.process(pcm: tieredPCM(seconds: 1))
  await quality.setFailPreview(true)
  let previews = try await tiered.endChunk(recompute: true)
  #expect(previews.isEmpty)
  #expect(await tiered.qualityTierFailed == false)
  // Stream intact: processing and a real flush still work.
  _ = try await tiered.process(pcm: tieredPCM(seconds: 2))
  let flushed = try await tiered.endChunk()
  #expect(!flushed.isEmpty)
  #expect(await tiered.finalizedThroughSample == 48_000)
}

@Test func tieredLiveGenuineCancellationTaintsStream() async throws {
  let draft = TieredFakeDraft()
  let tiered = STTTieredLiveTranscriber(draft: draft, quality: TieredFakeQuality())
  try await tiered.prepare()
  await draft.cancelNextProcessSet(true)
  let task = Task { try await tiered.process(pcm: tieredPCM(seconds: 2)) }
  try await Task.sleep(for: .milliseconds(50))
  task.cancel()
  do {
    _ = try await task.value
    Issue.record("genuinely cancelled process should throw")
  } catch is CancellationError {}
  // The buffer was counted but may not have been consumed by
  // every tier: feeding is blocked until reset, and both
  // failure flags latch so flag-based consumers reject the
  // capture even though finish() below returns quietly.
  #expect(await tiered.fedSamples == 32_000)
  #expect(await tiered.qualityTierFailed)
  #expect(await tiered.draftTierFailed)
  do {
    _ = try await tiered.process(pcm: tieredPCM(seconds: 2))
    Issue.record("process should throw while tainted-finished")
  } catch let error as STTError {
    if case .invalidState = error {} else { Issue.record("expected invalidState, got \(error)") }
  }
  let tail = try await tiered.finish()
  #expect(tail.isEmpty)
  #expect(await tiered.qualityTierFailed)
  try await tiered.reset()
  #expect(await tiered.qualityTierFailed == false)
  #expect(await tiered.draftTierFailed == false)
  _ = try await tiered.process(pcm: tieredPCM(seconds: 2))
  #expect(await tiered.fedSamples == 32_000)
}

@Test func tieredLiveGenuineCancellationFromQualityTaintsStream() async throws {
  let quality = TieredFakeQuality()
  let tiered = STTTieredLiveTranscriber(draft: TieredFakeDraft(), quality: quality)
  try await tiered.prepare()
  await quality.cancelNextProcessSet(true)
  await quality.cancelDelayNextProcessSet(true)
  let task = Task { try await tiered.process(pcm: tieredPCM(seconds: 2)) }
  try await Task.sleep(for: .milliseconds(50))
  task.cancel()
  do {
    _ = try await task.value
    Issue.record("genuinely cancelled quality process should throw")
  } catch is CancellationError {}
  #expect(await tiered.fedSamples == 32_000)
  #expect(await tiered.qualityTierFailed)
  #expect(await tiered.draftTierFailed)
  do {
    _ = try await tiered.process(pcm: tieredPCM(seconds: 2))
    Issue.record("process should throw while tainted-finished")
  } catch let error as STTError {
    if case .invalidState = error {} else { Issue.record("expected invalidState, got \(error)") }
  }
  try await tiered.reset()
  _ = try await tiered.process(pcm: tieredPCM(seconds: 2))
  #expect(await tiered.fedSamples == 32_000)
}

@Test func tieredLiveSpuriousCancellationFromQualityLatchesAndKeepsDraft() async throws {
  let draft = TieredFakeDraft()
  let quality = TieredFakeQuality()
  await quality.cancelNextProcessSet(true)
  let tiered = STTTieredLiveTranscriber(draft: draft, quality: quality)
  try await tiered.prepare()
  // The test task is not cancelled: a bare CancellationError
  // from the tier is a tier failure, not stream cancellation.
  let updates = try await tiered.process(pcm: tieredPCM(seconds: 2))
  #expect(updates.contains { if case .draft = $0 { true } else { false } })
  #expect(await tiered.qualityTierFailed)
  #expect(await tiered.draftTierFailed == false)
  _ = try await tiered.process(pcm: tieredPCM(seconds: 2))
  #expect(await quality.processCalls == 1)
}

@Test func tieredLiveFinishCancellationLatchesQuality() async throws {
  let draft = TieredFakeDraft()
  let quality = TieredFakeQuality()
  let tiered = STTTieredLiveTranscriber(draft: draft, quality: quality)
  try await tiered.prepare()
  _ = try await tiered.process(pcm: tieredPCM(seconds: 3))
  await quality.finishCancelSet(true)
  let updates = try await tiered.finish()
  // Tail finals are lost inside the tier on throw; the latch
  // (not a silent partial win) is what callers must see.
  #expect(await tiered.qualityTierFailed)
  #expect(await tiered.finalizedThroughSample == 32_000)
  #expect(updates.contains { if case .draftFinal = $0 { true } else { false } })
}

private final class TieredCallbackBox: @unchecked Sendable {
  private let lock = NSLock()
  private var values: [String] = []
  func append(_ value: String) { lock.withLock { values.append(value) } }
  var snapshot: [String] { lock.withLock { values } }
}

@Test func tieredLiveOnUpdateStreamsDraftBeforeQualityCompletes() async throws {
  let draft = TieredFakeDraft()
  let quality = TieredFakeQuality()
  await quality.delayNextProcessSet(true)
  let tiered = STTTieredLiveTranscriber(draft: draft, quality: quality)
  try await tiered.prepare()
  let box = TieredCallbackBox()
  let task = Task {
    try await tiered.process(pcm: tieredPCM(seconds: 2), onUpdate: { update in
      switch update {
      case .draft: box.append("draft")
      case .draftFinal: box.append("draftFinal")
      case .finalized: box.append("finalized")
      }
    })
  }
  var spins = 0
  while box.snapshot.isEmpty, spins < 200 {
    try await Task.sleep(for: .milliseconds(10))
    spins += 1
  }
  // Draft preview is delivered while quality is still busy.
  #expect(box.snapshot == ["draft"])
  let updates = try await task.value
  #expect(box.snapshot == ["draft", "finalized"])
  #expect(updates.count == 2)
}

private extension TieredFakeDraft {
  func failNextProcessSet(_ value: Bool) { failNextProcess = value }
  func busyNextProcessSet(_ value: Bool) { busyNextProcess = value }
  func resetIgnoreCancelDelaySet(_ value: Double) { resetIgnoreCancelDelaySeconds = value }
}

private extension TieredFakeQuality {
  func prepareDelaySet(_ value: Double) { prepareDelaySeconds = value }
  func resetDelaySet(_ value: Double) { resetDelaySeconds = value }
  func resetIgnoreCancelDelaySet(_ value: Double) { resetIgnoreCancelDelaySeconds = value }
  func prepareFailsSet(_ value: Bool) { prepareFailsWithStageError = value }
  func failNextProcessSet(_ value: Bool) { failNextProcess = value }
  func cancelNextProcessSet(_ value: Bool) { cancelNextProcess = value }
  func cancelDelayNextProcessSet(_ value: Bool) { cancelDelayNextProcess = value }
  func finishCancelSet(_ value: Bool) { finishCancel = value }
  func delayNextProcessSet(_ value: Bool) { delayNextProcess = value }
}
