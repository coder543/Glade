import Foundation

/// Owns one retained speech runtime across passes so callers do not race
/// preparation, duplicate loads, or unload a runtime underneath an
/// in-flight pass: prepare once (coalesced), reuse across passes, defer
/// unload until the last user finishes, and let a successful candidate
/// pass register its runtime for reuse while failed or superseded
/// candidates are discarded.
///
/// The lease is language-scoped: a retained runtime serves only the
/// language it was prepared for. Callers needing several languages
/// concurrently should hold one lease per language.
public actor SpeechTranscriberLease {
  private let makeRuntime: @Sendable (GladeLanguage) throws -> any STTTranscribing
  private let prepareRuntime: @Sendable (any STTTranscribing) async throws -> Void

  private var retainedRuntime: (any STTTranscribing)?
  private var retainedRuntimeGeneration: UUID?
  private var retainedLanguageIdentifier: String?
  /// Reentrancy guard: while a retained runtime is being prepared or used
  /// by a pass, `requestUnload()` only records a deferred unload instead
  /// of unloading underneath in-flight work. The last user to finish
  /// performs the unload.
  private var retainedRuntimeUseCount = 0
  private var isPreparingRetainedRuntime = false
  /// Token for the in-flight preparation: only its owner may clear the
  /// preparing flag, so a finishing preparation cannot clobber a newer
  /// one's flag after suspending in `endRetainedUse()`.
  private var retainedPreparationToken: UUID?
  /// Deferred unloads are scoped to the runtime generation (or in-flight
  /// preparation) they were requested against. An unscoped flag could
  /// unload a just-registered replacement runtime when an old deferral
  /// finally landed, forcing a wasteful re-prepare on the next pass.
  private var deferredUnloadGeneration: UUID?
  private var deferredUnloadForPreparationToken: UUID?
  private var deferredUnloadUnscoped = false

  /// - Parameters:
  ///   - makeRuntime: creates an unprepared runtime for a language.
  ///   - prepareRuntime: prepares a created runtime (specialization,
  ///     placement checks, and `prepare()`), serialized by the caller
  ///     if its runtime requires exclusivity.
  public init(
    makeRuntime: @escaping @Sendable (GladeLanguage) throws -> any STTTranscribing,
    prepareRuntime: @escaping @Sendable (any STTTranscribing) async throws -> Void = {
      try await $0.prepare()
    }
  ) {
    self.makeRuntime = makeRuntime
    self.prepareRuntime = prepareRuntime
  }

  /// Lease backed by a catalog model and bundle directory. The options'
  /// language is overridden per preparation/pass language.
  public init(
    model: GladeCatalogModel, directory: URL, options: STTSpeechTranscriberOptions = .init()
  ) {
    self.makeRuntime = { language in
      var options = options
      options.language = language
      return try model.makeSpeechTranscriber(at: directory, options: options)
    }
    self.prepareRuntime = { try await $0.prepare() }
  }

  /// Catalog lease with a caller-supplied preparation step (for example
  /// exclusive-access preparation); the make-runtime half still comes
  /// from the catalog factory with the per-language options override.
  public init(
    model: GladeCatalogModel, directory: URL, options: STTSpeechTranscriberOptions = .init(),
    prepareRuntime: @escaping @Sendable (any STTTranscribing) async throws -> Void
  ) {
    self.makeRuntime = { language in
      var options = options
      options.language = language
      return try model.makeSpeechTranscriber(at: directory, options: options)
    }
    self.prepareRuntime = prepareRuntime
  }

  /// Retained-runtime recording transcription: borrows the retained
  /// runtime for one session (the lease keeps ownership/unload duty)
  /// and returns the collected segments via both callback and result.
  public func transcribeRecording(
    fileURL: URL, language: GladeLanguage,
    wordTimings: STTWordTimingPolicy = .notRequested,
    alignment: STTForcedAlignment? = nil,
    handoffStorage: STTHandoffStorage = .memory,
    usesModelPauseTrimming: Bool = true,
    onPrepared: @escaping @Sendable () async -> Void = {},
    onProgress: @escaping @Sendable (STTRecordingProgress) async -> Void = { _ in },
    onSegment: @escaping @Sendable (STTTranscriptSegment) async -> Void = { _ in }
  ) async throws -> [STTTranscriptSegment] {
    try await withRetainedRuntime(language: language) { runtime in
      let session = try STTRecordingTranscriber(
        runtime: runtime, handoffStorage: handoffStorage,
        wordTimings: wordTimings, alignment: alignment,
        usesModelPauseTrimming: usesModelPauseTrimming,
        retainsRuntime: true)
      let collector = STTSegmentCollector()
      try await session.transcribe(
        fileURL: fileURL, onPrepared: onPrepared, onProgress: onProgress,
        onSegment: { segment in
          await collector.append(segment)
          await onSegment(segment)
        })
      return await collector.segments
    }
  }

  /// In-memory form of `transcribeRecording(fileURL:...)`: the
  /// same retained-runtime, chunking, and progress semantics fed
  /// from a PCM window. See `STTRecordingTranscriber.transcribe(pcm:)`
  /// for the source limitations (no alignment pass, no staged
  /// two-pass).
  public func transcribePCM(
    pcm: STTMono16kPCM, language: GladeLanguage,
    handoffStorage: STTHandoffStorage = .memory,
    // Default off: PCM windows cannot be pause-trimmed, and the
    // recording session throws rather than silently degrading
    // when trimming is requested for a trimming runtime.
    usesModelPauseTrimming: Bool = false,
    onPrepared: @escaping @Sendable () async -> Void = {},
    onProgress: @escaping @Sendable (STTRecordingProgress) async -> Void = { _ in },
    onSegment: @escaping @Sendable (STTTranscriptSegment) async -> Void = { _ in }
  ) async throws -> [STTTranscriptSegment] {
    try await withRetainedRuntime(language: language) { runtime in
      let session = try STTRecordingTranscriber(
        runtime: runtime, handoffStorage: handoffStorage,
        usesModelPauseTrimming: usesModelPauseTrimming,
        retainsRuntime: true)
      let collector = STTSegmentCollector()
      try await session.transcribe(
        pcm: pcm, onPrepared: onPrepared, onProgress: onProgress,
        onSegment: { segment in
          await collector.append(segment)
          await onSegment(segment)
        })
      return await collector.segments
    }
  }

  /// Whether a runtime for this language is currently retained.
  public func isPrepared(for language: GladeLanguage) -> Bool {
    retainedRuntime != nil && retainedLanguageIdentifier == language.identifier
  }

  /// Specialize and load the runtime once for `language`.
  public func prepareRetained(language: GladeLanguage) async throws {
    // Another caller may already be preparing; wait (cancellably) for
    // that preparation to register instead of preparing a second
    // runtime. After honoring a deferred unload or clearing a
    // language-mismatched runtime, loop back and re-check the preparing
    // flag so concurrent preparers cannot both proceed.
    preparationLoop: while true {
      try Task.checkCancellation()
      while isPreparingRetainedRuntime {
        try await Task.sleep(for: .milliseconds(20))
      }
      if retainedRuntime != nil {
        guard retainedLanguageIdentifier == language.identifier else {
          if retainedRuntimeUseCount > 0 {
            // In use by another pass (necessarily for a different
            // language); defer the unload and fail this attempt.
            deferRetainedUnload()
            throw CancellationError()
          }
          await unloadRetainedNow()
          continue preparationLoop
        }
        if isUnloadDeferred, retainedRuntimeUseCount == 0 {
          // Honor a pending deferred unload instead of leaving the
          // runtime loaded indefinitely, then loop back and prepare
          // fresh so this caller still gets a ready runtime.
          await unloadRetainedNow()
          continue preparationLoop
        }
        return
      }
      let preparationToken = UUID()
      retainedPreparationToken = preparationToken
      isPreparingRetainedRuntime = true
      retainedRuntimeUseCount += 1
      var runtime: (any STTTranscribing)?
      do {
        try Task.checkCancellation()
        let created = try makeRuntime(language)
        runtime = created
        try await prepareRuntime(created)
        try Task.checkCancellation()
      } catch {
        // Registration happens only after a successful prepare, so a
        // failed or cancelled preparation never leaves a half-ready
        // runtime visible to a concurrent pass. Any error (including
        // cancellation) unloads the partially prepared local runtime.
        try? await runtime?.unload()
        if retainedPreparationToken == preparationToken {
          retainedPreparationToken = nil
          isPreparingRetainedRuntime = false
        }
        if deferredUnloadForPreparationToken == preparationToken {
          // The preparation this deferral targeted never registered.
          // If another use (a candidate pass) is still outstanding,
          // transfer the deferral to unscoped so that pass's eventual
          // registration adopts it; otherwise drop it so it cannot
          // carry over to a later runtime.
          deferredUnloadUnscoped = deferredUnloadUnscoped || retainedRuntimeUseCount > 1
          deferredUnloadForPreparationToken = nil
        }
        await endRetainedUse()
        throw error
      }
      if retainedRuntime != nil {
        // A concurrent pass registered its own runtime while this
        // preparation was in flight; keep that registration and unload
        // the duplicate instead of orphaning it by overwriting.
        try? await runtime?.unload()
        if retainedPreparationToken == preparationToken {
          retainedPreparationToken = nil
          isPreparingRetainedRuntime = false
        }
        if deferredUnloadForPreparationToken == preparationToken {
          deferredUnloadForPreparationToken = nil
        }
        await endRetainedUse()
        // The kept registration may be for another language (or was just
        // consumed by a deferred unload in endRetainedUse): loop back
        // through the retained-runtime handling above instead of
        // reporting success with an unsuitable runtime. Bounded: each
        // cycle requires a fresh mismatched registration from a
        // concurrent pass.
        if retainedLanguageIdentifier != language.identifier {
          continue preparationLoop
        }
        return
      }
      retainedRuntime = runtime
      retainedRuntimeGeneration = UUID()
      retainedLanguageIdentifier = language.identifier
      if let generation = retainedRuntimeGeneration {
        adoptDeferredUnload(forGeneration: generation, preparationToken: preparationToken)
      }
      // Clear the preparing flag (token-scoped) before finishing the
      // use: an unload arriving during the deferred-unload suspension
      // must not be recorded as deferred against the next preparation,
      // and this call must not clear a newer preparation's flag.
      if retainedPreparationToken == preparationToken {
        retainedPreparationToken = nil
        isPreparingRetainedRuntime = false
      }
      await endRetainedUse()
      return
    }
  }

  /// Runs `work` with a runtime for `language`, retaining it for reuse on
  /// success. A pass that runs on a just-created runtime registers that
  /// runtime only after `work` succeeds; a cancelled pass leaves a
  /// previously retained runtime usable, a genuine failure unloads it,
  /// and a failed candidate is discarded without registering.
  public func withRetainedRuntime<T>(
    language: GladeLanguage,
    _ work: @Sendable (any STTTranscribing) async throws -> T
  ) async throws -> T {
    try Task.checkCancellation()
    if retainedRuntime != nil,
      retainedLanguageIdentifier != language.identifier, retainedRuntimeUseCount == 0
    {
      await unloadRetainedNow()
    }
    let usesRetainedRuntime =
      retainedRuntime != nil
      && retainedLanguageIdentifier == language.identifier
    let hasMismatchedRetainedRuntime =
      retainedRuntime != nil
      && retainedLanguageIdentifier != language.identifier
    // Registration is deferred until the work completes successfully:
    // registering up front would let a concurrent prepareRetained waiter
    // treat a not-yet-prepared (or cancelled mid-prepare) runtime as
    // ready, and a cancelled first pass would strand it registered.
    // While a preparation is in flight this pass runs on an unregistered
    // local runtime instead of registering over (or being overwritten
    // by) the prepared one; a language-mismatched runtime still in use by
    // another pass must likewise not be overwritten.
    let candidateForRegistration =
      !usesRetainedRuntime
      && !isPreparingRetainedRuntime && !hasMismatchedRetainedRuntime
    var createdUnregisteredRuntime = false
    let runtime: any STTTranscribing
    if usesRetainedRuntime, let retainedRuntime {
      runtime = retainedRuntime
    } else {
      runtime = try makeRuntime(language)
      if !candidateForRegistration { createdUnregisteredRuntime = true }
    }
    let runtimeGeneration = retainedRuntimeGeneration
    let tracksRetainedUse = usesRetainedRuntime || candidateForRegistration
    if tracksRetainedUse { retainedRuntimeUseCount += 1 }
    let result: T
    do {
      result = try await work(runtime)
    } catch {
      if usesRetainedRuntime {
        let genuineFailure = !(error is CancellationError)
        await endRetainedUse(
          unloadOnFinish: genuineFailure
            && retainedRuntimeGeneration == runtimeGeneration)
      } else if candidateForRegistration {
        // Never registered: unload the local runtime directly, then
        // release the use count (honoring any deferred unload against
        // whatever is registered by now).
        try? await runtime.unload()
        await endRetainedUse()
      }
      if createdUnregisteredRuntime { try? await runtime.unload() }
      throw error
    }
    if candidateForRegistration {
      if retainedRuntime == nil {
        retainedRuntime = runtime
        retainedRuntimeGeneration = UUID()
        retainedLanguageIdentifier = language.identifier
        if let generation = retainedRuntimeGeneration {
          adoptDeferredUnload(forGeneration: generation, adoptPreparationDeferral: true)
        }
      } else {
        // A concurrent registration won; unload ours. Any unscoped
        // deferral present here was already adopted by the winner's
        // registration (or targeted this candidate, which never
        // registered) — drop it rather than letting it land on a
        // future runtime.
        deferredUnloadUnscoped = false
        try? await runtime.unload()
      }
      await endRetainedUse()
    } else if tracksRetainedUse {
      await endRetainedUse()
    }
    if createdUnregisteredRuntime { try? await runtime.unload() }
    return result
  }

  /// Borrows the retained runtime for a long-lived consumer
  /// (e.g. a chunked live tier) that cannot be expressed as a
  /// `withRetainedRuntime` closure: prepares the runtime, then
  /// holds one use count until `endRetainedBorrow()`, so a
  /// deferred unload waits for the borrower instead of
  /// unloading underneath it. Pair every successful borrow
  /// with exactly one end.
  public func beginRetainedBorrow(language: GladeLanguage) async throws -> any STTTranscribing {
    // prepareRetained may return after its registration honored
    // a deferred unload that removed the runtime; loop back
    // and prepare fresh rather than failing spuriously. Each
    // cycle consumes one deferral, so this terminates unless
    // unloads keep being requested concurrently.
    while true {
      try await prepareRetained(language: language)
      try Task.checkCancellation()
      if let runtime = retainedRuntime,
         retainedLanguageIdentifier == language.identifier {
        retainedRuntimeUseCount += 1
        return runtime
      }
      // A deferral consumed the just-registered runtime;
      // brief backoff before re-preparing so a stream of
      // unload requests cannot spin full prepare cycles.
      try await Task.sleep(for: .milliseconds(100))
    }
  }

  /// Releases one borrow from `beginRetainedBorrow`.
  public func endRetainedBorrow() async {
    await endRetainedUse()
  }

  /// Creates a chunked live quality tier on the retained
  /// runtime (canonical Glade-managed coexistence: the tier
  /// borrows the runtime for its lifetime and releases the
  /// borrow on unload; the lease keeps ownership/unload duty).
  public func chunkedLiveQualityTier(
    language: GladeLanguage, maximumChunkSeconds: Double = 300
  ) async throws -> any STTChunkedLiveQualityTier {
    let runtime = try await beginRetainedBorrow(language: language)
    guard let batch = runtime as? any STTBatchTranscribing else {
      await endRetainedUse()
      throw STTError.unsupportedConfiguration(
        "chunked live tier requires a batch transcription runtime")
    }
    do {
      return try await STTCohere2ChunkedLiveTranscriber.make(
        runtime: batch, maximumChunkSeconds: maximumChunkSeconds, ownsRuntime: false,
        onUnload: { await self.endRetainedBorrow() },
        onPrepare: {
          let borrowed = try await self.beginRetainedBorrow(language: language)
          guard let batch = borrowed as? any STTBatchTranscribing else {
            await self.endRetainedBorrow()
            throw STTError.unsupportedConfiguration(
              "chunked live tier requires a batch transcription runtime")
          }
          return batch
        })
    } catch {
      await endRetainedUse()
      throw error
    }
  }

  /// Unloads the retained runtime once the last in-flight use finishes;
  /// records a scoped deferral while work is outstanding.
  public func requestUnload() async {
    if retainedRuntimeUseCount > 0 || isPreparingRetainedRuntime {
      deferRetainedUnload()
      return
    }
    await unloadRetainedNow()
  }

  private func deferRetainedUnload() {
    if let generation = retainedRuntimeGeneration {
      deferredUnloadGeneration = generation
    } else if let token = retainedPreparationToken {
      deferredUnloadForPreparationToken = token
    } else {
      // A candidate pass is tracking use count before registering;
      // adopt this deferral onto its generation at registration.
      deferredUnloadUnscoped = true
    }
  }

  private var isUnloadDeferred: Bool {
    if let generation = retainedRuntimeGeneration {
      return deferredUnloadGeneration == generation
    }
    return deferredUnloadUnscoped || deferredUnloadForPreparationToken != nil
  }

  private func adoptDeferredUnload(
    forGeneration generation: UUID, preparationToken: UUID? = nil,
    adoptPreparationDeferral: Bool = false
  ) {
    let adoptForPreparation =
      preparationToken != nil
      && deferredUnloadForPreparationToken == preparationToken
    // A candidate that registers while a preparation is in flight
    // becomes the surviving runtime (the preparation's duplicate is
    // unloaded), so a preparation-targeted deferral adopts onto it.
    let adoptAnyPreparation = adoptPreparationDeferral && deferredUnloadForPreparationToken != nil
    if deferredUnloadUnscoped || adoptForPreparation || adoptAnyPreparation {
      deferredUnloadGeneration = generation
      deferredUnloadUnscoped = false
      deferredUnloadForPreparationToken = nil
    }
  }

  private func unloadRetainedNow() async {
    let runtime = retainedRuntime
    retainedRuntime = nil
    retainedRuntimeGeneration = nil
    retainedLanguageIdentifier = nil
    deferredUnloadGeneration = nil
    deferredUnloadForPreparationToken = nil
    deferredUnloadUnscoped = false
    try? await runtime?.unload()
  }

  /// Release one retained-runtime use; when the last user finishes with
  /// an unload deferred for the currently registered generation,
  /// perform that unload now.
  private func endRetainedUse(unloadOnFinish: Bool = false) async {
    if unloadOnFinish { deferRetainedUnload() }
    retainedRuntimeUseCount = max(0, retainedRuntimeUseCount - 1)
    if retainedRuntimeUseCount == 0, retainedRuntime != nil, isUnloadDeferred {
      await unloadRetainedNow()
    } else if retainedRuntimeUseCount == 0, retainedRuntime == nil {
      // No runtime exists for a pending unscoped/token deferral to act
      // on (a candidate pass failed or was superseded without
      // registering). Drop it so it cannot land on the next generation
      // that registers. An in-flight preparation holds a use count, so
      // this cannot clear its token deferral.
      deferredUnloadUnscoped = false
      deferredUnloadForPreparationToken = nil
    }
  }
}
