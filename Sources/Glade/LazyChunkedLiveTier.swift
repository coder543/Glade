import Foundation

/// Quality tier whose creation (lease borrow + prepare) runs
/// in a background task; `prepare()` is a no-op until a
/// suspend needs forwarding, and first use awaits creation.
/// Creation failure surfaces on first use, where the tiered
/// wrapper latches it off. Shared by clients that mint their
/// quality tier asynchronously (e.g. behind a lease borrow)
/// instead of duplicating the suspend/resume discipline.
/// One instance serves one stream: after `unload()` it is
/// not reusable — mint a fresh instance per stream.
public actor STTLazyChunkedLiveQualityTier: STTChunkedLiveQualityTier {
  private var task: Task<any STTChunkedLiveQualityTier, Error>?
  /// Set by `suspend()`: the resolved tier released its
  /// runtime/borrow but kept its stream state, so the next
  /// `prepare()` must forward to it (re-borrow + resume)
  /// instead of the initial no-op.
  private var needsReprepare = false
  /// Set by `unload()`: the tier is gone until a fresh stream
  /// is created, so flushes must no-op like the suspended case
  /// (mirrors the Cohere tier's borrowReleased state).
  private var unloaded = false
  /// Bumped by a resume `prepare()` so a cancelled-creation
  /// follow-up suspend cannot land after the resume and end
  /// the borrow under an already-prepared wrapper.
  private var resumeGeneration = 0
  /// Follow-up suspend for a creation that outlived its
  /// cancelled suspend caller. `prepare()`/`unload()` join
  /// it before proceeding, so the late suspend can never
  /// land on an already-resumed tier.
  private var lateSuspendTask: Task<Void, Never>?

  public init(task: Task<any STTChunkedLiveQualityTier, Error>) {
    self.task = task
  }

  public func prepare() async throws {
    if let lateSuspendTask {
      self.lateSuspendTask = nil
      await lateSuspendTask.value
    }
    // Initial preparation runs inside the creation task;
    // returning immediately keeps draft startup unblocked by
    // final-model specialization. After a suspend, forwards
    // the re-prepare that resumes the retained stream.
    guard needsReprepare else { return }
    resumeGeneration += 1
    try await resolved().prepare()
    needsReprepare = false
  }

  private func resolved() async throws -> any STTChunkedLiveQualityTier {
    guard let task else {
      throw STTError.invalidState("quality tier creation was cancelled")
    }
    return try await task.value
  }

  public func process(samples: STTMono16kPCM) async throws -> [STTChunkedLiveFinal] {
    try await resolved().process(samples: samples)
  }

  public func finish() async throws -> [STTChunkedLiveFinal] {
    try await resolved().finish()
  }

  public func endChunk() async throws -> [STTChunkedLiveFinal] {
    try await resolved().endChunk()
  }

  public func endChunk(recompute: Bool) async throws -> [STTChunkedLiveFinal] {
    try await resolved().endChunk(recompute: recompute)
  }

  /// Suspended or unloaded awaiting (re)prepare: the wrapper's
  /// flush guard no-ops instead of latching.
  public var isSuspended: Bool { needsReprepare || unloaded }

  public func reset() async throws {
    let tier: any STTChunkedLiveQualityTier
    do {
      tier = try await resolved()
    } catch {
      if Task.isCancelled, let pending = task {
        // Caller cancelled mid-creation: if creation later
        // succeeds, unload it instead of stranding its lease
        // borrow ownerless.
        Task {
          if let tier = try? await pending.value {
            try? await tier.unload()
          }
        }
      }
      // Creation failed: drop the dead task so the next use
      // latches the tier off cleanly instead of wedging every
      // later reset on the same failure.
      task = nil
      return
    }
    try await tier.reset()
  }

  public func suspend() async throws {
    guard let task else { return }
    let tier: any STTChunkedLiveQualityTier
    do {
      tier = try await task.value
    } catch {
      if Task.isCancelled {
        // Creation may still succeed after this caller was
        // cancelled: suspend it when it lands (releasing its
        // graphs/borrow while retaining stream state) and
        // keep the task so resume's prepare can re-prepare.
        needsReprepare = true
        let generation = resumeGeneration
        lateSuspendTask = Task { await self.suspendLateTier(generation: generation) }
        return
      }
      // Creation failed: nothing resident to suspend.
      self.task = nil
      needsReprepare = false
      return
    }
    // Mark before suspending: even if the tier's suspend
    // throws (e.g. runtime unload failure), resume must
    // re-prepare before feeding again.
    needsReprepare = true
    try await tier.suspend()
  }

  /// Follow-up for a creation that outlived its cancelled
  /// suspend caller: suspends the late tier only if no
  /// resume prepare has intervened (generation unchanged
  /// and still flagged for re-prepare). The generation
  /// `prepare()`/`unload()` join this follow-up before
  /// proceeding, so a resume re-prepare cannot be overtaken
  /// by the late suspend (the generation re-check below is
  /// the belt-and-braces for any other interleaving: a
  /// prepare that completed first re-flags for re-prepare,
  /// and one still queued behind this suspend on the tier
  /// actor clears the flag again on success). A process
  /// call intervening without prepare instead throws
  /// invalidState into the mid-stream latch. Degraded-safe
  /// either way (final pass at stop), never corrupt.
  private func suspendLateTier(generation: Int) async {
    guard generation == resumeGeneration, needsReprepare, let task else { return }
    if let tier = try? await task.value {
      guard generation == resumeGeneration, needsReprepare else { return }
      try? await tier.suspend()
      if generation != resumeGeneration {
        needsReprepare = true
      }
    }
  }

  public func unload() async throws {
    if let lateSuspendTask {
      self.lateSuspendTask = nil
      await lateSuspendTask.value
    }
    needsReprepare = false
    unloaded = true
    guard let task else { return }
    self.task = nil
    let tier: any STTChunkedLiveQualityTier
    do {
      tier = try await task.value
    } catch {
      // Creation failed (nothing to unload), or this unload
      // was cancelled while creation is still running. If
      // creation later succeeds (cancellation is not always
      // honored), a follow-up task retains the tier and
      // unloads it — releasing its lease borrow — instead of
      // stranding it owned by nobody.
      Task {
        if let tier = try? await task.value {
          try? await tier.unload()
        }
      }
      return
    }
    // Creation succeeded: unload once. A busy throw (tier
    // mid-prepare/process via the raw API) gets one delayed
    // retry so the borrow cannot strand; production cleanup
    // joins startup/audio first, so this is API-edge hygiene.
    do {
      try await tier.unload()
    } catch {
      Task {
        try? await Task.sleep(for: .milliseconds(100))
        try? await tier.unload()
      }
    }
  }
}
