@preconcurrency import AVFoundation
import Foundation
import Synchronization

#if canImport(Speech)
  import Speech

/// How long the system keeps the speech model resident while the
/// analyzer is alive. Mirrors `SpeechAnalyzer.Options.ModelRetention`.
public enum AppleSpeechModelRetention: Sendable {
  case whileInUse
  case lingering

  var speechValue: SpeechAnalyzer.Options.ModelRetention {
    switch self {
    case .whileInUse: .whileInUse
    case .lingering: .lingering
    }
  }
}

/// Whether preparation may download system speech assets, or must
/// refuse until they are installed. `.installIfNeeded` matches
/// Lexeme's background-dictation behavior; `.requireInstalled`
/// matches VoiceTyper's explicit Settings download action (the
/// reserve call still runs, but no download starts in prepare).
public enum AppleSpeechAssetPolicy: Sendable {
  case installIfNeeded
  case requireInstalled
}

/// One update from `AppleSpeechLiveTranscriber`.
public struct AppleSpeechUpdate: Sendable {
  /// Committed (finalized) text plus the current volatile text.
  public let text: String
  /// Finalized prefix only; empty until the first final result.
  public let committedText: String
  /// True only for the update returned by `finish()`.
  public let isFinal: Bool
  /// Stable word timings plus current volatile words. Acoustic run
  /// ranges are used when the analyzer provides them; words without
  /// ranges carry evenly-estimated times (`isEstimated == true`).
  /// Empty unless the transcriber was created with `timed: true`.
  public let wordTimings: [STTWordTiming]
  /// End of the audio range covered by the latest result, in seconds
  /// from stream start.
  public let audioEndSeconds: Double

  public init(
    text: String, committedText: String, isFinal: Bool,
    wordTimings: [STTWordTiming], audioEndSeconds: Double
  ) {
    self.text = text
    self.committedText = committedText
    self.isFinal = isFinal
    self.wordTimings = wordTimings
    self.audioEndSeconds = audioEndSeconds
  }
}

/// Shared analyzer session behind the live and final Apple Speech
/// drivers. Unifies the two client implementations: Lexeme's
/// install-on-load asset policy and attributed-run word mapping,
/// VoiceTyper's require-installed reservation and
/// committed/volatile text split.
final class AppleSpeechSessionCore: @unchecked Sendable {
  private let language: GladeLanguage
  private let timed: Bool
  /// Seconds already covered by preserved segments (suspend/resume):
  /// new-session result ranges restart near zero and are shifted by
  /// this offset so preserved and resumed timings stay monotonic.
  private let timelineOffset: Double
  private let retention: AppleSpeechModelRetention
  private let assetPolicy: AppleSpeechAssetPolicy

  // Analyzer/converter/task are assigned once during prepare() and
  // afterwards only touched through the serializing driver actors
  // (the results task never reads them), so they live outside the
  // mutex; all mutable result state is inside it.
  private var analyzer: SpeechAnalyzer?
  private var converter: AnalyzerInputConverter?
  private var resultTask: Task<Void, any Error>?

  private struct State {
    var inputEnd: CMTime?
    var committedText: String
    var volatileText = ""
    var finalWordTimings: [STTWordTiming]
    var partialWordTimings: [STTWordTiming] = []
    var audioEndSeconds: Double = 0
    var resultError: Error?
    var finalized = false
    var onUpdate: (@Sendable (AppleSpeechUpdate) async -> Void)?
  }
  private let state: Mutex<State>

  init(
    language: GladeLanguage, timed: Bool, retention: AppleSpeechModelRetention,
    assetPolicy: AppleSpeechAssetPolicy,
    seedCommittedText: String = "", seedFinalWordTimings: [STTWordTiming] = [],
    timelineOffset: Double = 0
  ) {
    self.language = language
    self.timed = timed
    self.timelineOffset = timelineOffset
    self.retention = retention
    self.assetPolicy = assetPolicy
    state = Mutex(
      State(
        committedText: seedCommittedText, finalWordTimings: seedFinalWordTimings,
        audioEndSeconds: timelineOffset))
  }

  var onUpdate: (@Sendable (AppleSpeechUpdate) async -> Void)? {
    get { state.withLock { $0.onUpdate } }
    set { state.withLock { $0.onUpdate = newValue } }
  }

  /// Untrimmed committed text for suspend/resume seeding: Apple's
  /// own spacing at the segment boundary must survive the resume,
  /// or the next segment's first words glue onto the last ones.
  var rawCommittedText: String {
    state.withLock { $0.committedText }
  }

  /// Total fed timeline for this session including the seed
  /// offset: the correct resume offset after suspend. The last
  /// emitted result end lags this by the analyzer's emission
  /// lag, so seeding from it would shift resumed words early.
  var totalFedSeconds: Double {
    timelineOffset + (state.withLock { $0.inputEnd }?.seconds ?? 0)
  }

  func snapshot(isFinal: Bool) -> AppleSpeechUpdate {
    state.withLock { state in
      let committed = state.committedText.trimmingCharacters(in: .whitespacesAndNewlines)
      let joined = (state.committedText + state.volatileText)
        .trimmingCharacters(in: .whitespacesAndNewlines)
      return AppleSpeechUpdate(
        text: joined, committedText: committed, isFinal: isFinal,
        wordTimings: timed ? state.finalWordTimings + state.partialWordTimings : [],
        audioEndSeconds: state.audioEndSeconds)
    }
  }

  private func throwIfResultFailed() throws {
    if let error = state.withLock({ $0.resultError }) { throw error }
  }

  func prepare() async throws {
    guard !language.isAutomatic else {
      throw STTError.unsupportedLanguage(
        "Apple Speech requires a concrete language, not automatic detection")
    }
    guard SpeechTranscriber.isAvailable else {
      throw STTError.unsupportedPlatform
    }
    let requested = Locale(identifier: language.identifier)
    guard let locale = await SpeechTranscriber.supportedLocale(equivalentTo: requested) else {
      throw STTError.unsupportedLanguage(
        "Apple Speech does not support \(language.identifier)")
    }
    let transcriber = SpeechTranscriber(
      locale: locale, preset: .timeIndexedProgressiveTranscription)
    switch assetPolicy {
    case .installIfNeeded:
      if let request = try await AssetInventory.assetInstallationRequest(supporting: [transcriber]) {
        try await request.downloadAndInstall()
      }
    case .requireInstalled:
      let installed = await SpeechTranscriber.installedLocales
      let isInstalled = installed.contains {
        $0.identifier(.bcp47) == locale.identifier(.bcp47)
      }
      guard isInstalled else {
        throw STTError.invalidState(
          "Apple Speech assets for \(language.identifier) are not installed; download them in Settings first")
      }
      try await AssetInventory.reserve(locale: locale)
    }
    try Task.checkCancellation()
    guard
      let format = await SpeechAnalyzer.bestAvailableAudioFormat(compatibleWith: [transcriber])
    else {
      throw STTError.unsupportedPlatform
    }
    let analyzer = SpeechAnalyzer(
      modules: [transcriber],
      options: SpeechAnalyzer.Options(priority: .high, modelRetention: retention.speechValue))
    let converter = AnalyzerInputConverter(analyzerFormat: format)
    let task = Task { [weak self] in
      do {
        for try await result in transcriber.results {
          try Task.checkCancellation()
          guard let self else { return }
          await self.receive(result)
        }
      } catch {
        self?.recordResultError(error)
        throw error
      }
    }
    self.analyzer = analyzer
    self.converter = converter
    resultTask = task
    try await analyzer.prepareToAnalyze(in: format)
  }

  private func recordResultError(_ error: Error) {
    state.withLock { if $0.resultError == nil { $0.resultError = error } }
  }

  private func receive(_ result: SpeechTranscriber.Result) async {
    let text = String(result.text.characters)
    let start = result.range.start.seconds
    let end = result.range.end.seconds
    let words =
      timed
      ? Self.wordTimings(
        text: result.text, start: start + timelineOffset, end: end + timelineOffset,
        rangeOffset: timelineOffset)
      : []
    state.withLock { state in
      if result.isFinal {
        // Verbatim concatenation, as both original client drivers
        // did: Apple's result text carries its own spacing.
        state.committedText += text
        state.finalWordTimings += words
        state.volatileText = ""
        state.partialWordTimings = []
      } else {
        state.volatileText = text
        state.partialWordTimings = words
      }
      state.audioEndSeconds = end + timelineOffset
    }
    let update = snapshot(isFinal: false)
    if let onUpdate { await onUpdate(update) }
  }

  func process(samples: [Float]) async throws {
    try throwIfResultFailed()
    guard !samples.isEmpty else { return }
    let (converter, analyzer) = (self.converter, self.analyzer)
    guard let converter, let analyzer else {
      throw STTError.invalidState("Apple Speech session is not prepared")
    }
    guard
      let format = AVAudioFormat(
        standardFormatWithSampleRate: 16_000, channels: 1),
      let buffer = AVAudioPCMBuffer(
        pcmFormat: format, frameCapacity: AVAudioFrameCount(samples.count))
    else {
      throw STTError.stageFailed("Apple Speech", "could not allocate audio buffer")
    }
    buffer.frameLength = buffer.frameCapacity
    samples.withUnsafeBufferPointer {
      buffer.floatChannelData![0].update(from: $0.baseAddress!, count: samples.count)
    }
    try await consume(converter.convert(buffer, at: nil), analyzer: analyzer)
  }

  private func consume(_ inputs: [AnalyzerInput], analyzer: SpeechAnalyzer) async throws {
    try Task.checkCancellation()
    guard !inputs.isEmpty else { return }
    // Only this chunk is offered at a time; no unbounded AsyncStream
    // accumulates between the caller and Apple's analyzer.
    let stream = AsyncStream<AnalyzerInput> { continuation in
      for input in inputs { continuation.yield(input) }
      continuation.finish()
    }
    let end = try await analyzer.analyzeSequence(stream)
    state.withLock { $0.inputEnd = end }
    try Task.checkCancellation()
  }

  /// Flush and finalize the current analyzer segment. The accumulated
  /// committed text/timings remain available via `snapshot(isFinal: true)`.
  func finish() async throws {
    if state.withLock({ $0.finalized }) { return }
    let (analyzer, converter) = (self.analyzer, self.converter)
    guard let analyzer, let converter else {
      throw STTError.invalidState("Apple Speech session is not prepared")
    }
    try await consume(converter.flush(), analyzer: analyzer)
    let end = state.withLock { $0.inputEnd }
    let task = resultTask
    if let end {
      try await analyzer.finalizeAndFinish(through: end)
      try await task?.value
    } else {
      await analyzer.cancelAndFinishNow()
      task?.cancel()
      _ = try? await task?.value
    }
    try Task.checkCancellation()
    do {
      try throwIfResultFailed()
    } catch is CancellationError where end == nil {
      // Cancelling the idle results task above can latch its own
      // CancellationError; an empty finish is not a failure.
    }
    // Latch only once every check has passed: latching earlier
    // would turn a failed finish into a successful retry.
    state.withLock { $0.finalized = true }
  }

  func cancel() async {
    let analyzer = self.analyzer
    let task = resultTask
    self.analyzer = nil
    converter = nil
    resultTask = nil
    state.withLock { $0.onUpdate = nil }
    task?.cancel()
    await analyzer?.cancelAndFinishNow()
    _ = try? await task?.value
  }

  /// Lexeme-style word mapping: tokenize the complete text first, then
  /// recover each word's timing from its attributed runs, falling back
  /// to an even split over the result range for runs without ranges.
  static func wordTimings(
    text: AttributedString, start: Double, end: Double, rangeOffset: Double = 0
  ) -> [STTWordTiming] {
    guard start.isFinite, end.isFinite, rangeOffset.isFinite else { return [] }
    let pieces = text.characters.split(whereSeparator: \.isWhitespace)
    let duration = max(0, end - start) / Double(max(1, pieces.count))
    return pieces.enumerated().map { index, piece in
      let ranges = text[piece.startIndex..<piece.endIndex].runs
        .compactMap(\.audioTimeRange)
        .filter { $0.start.seconds.isFinite && $0.end.seconds.isFinite }
      if let low = ranges.map({ $0.start.seconds }).min(),
        let high = ranges.map({ $0.end.seconds }).max()
      {
        // Acoustic ranges are relative to the current analyzer
        // segment; shift them by the resume offset like the
        // estimated fallback (which uses the shifted start/end).
        let wordStart = max(0, low + rangeOffset)
        return STTWordTiming(
          text: String(piece), startSeconds: wordStart,
          endSeconds: max(wordStart, high + rangeOffset),
          isEstimated: false)
      }
      let estimatedStart = max(0, start + Double(index) * duration)
      return STTWordTiming(
        text: String(piece),
        startSeconds: estimatedStart,
        endSeconds: max(estimatedStart, start + Double(index + 1) * duration),
        isEstimated: true)
    }
  }
}

/// Live streaming Apple Speech transcription. `process(policy:)`
/// ignores the preview policy (Apple exposes a single volatile/final
/// result stream); `onUpdate` mirrors every analyzer result.
///
/// Callbacks run on the analyzer's results task: they must not
/// synchronously await `finish()`/`suspend()`/`reset()`/`unload()`
/// on this transcriber (that deadlocks against the awaiting results
/// task) — schedule lifecycle calls asynchronously instead. The
/// value returned by `process` can lag the latest result by one
/// chunk; callbacks are the authoritative update stream.
public actor AppleSpeechLiveTranscriber: STTLiveTranscribing<AppleSpeechUpdate> {
  private let language: GladeLanguage
  private let timed: Bool
  private let retention: AppleSpeechModelRetention
  private let assetPolicy: AppleSpeechAssetPolicy
  private var core: AppleSpeechSessionCore?
  private var preservedCommittedText = ""
  private var preservedWordTimings: [STTWordTiming] = []
  private var preservedTimelineOffset: Double = 0
  private var finalSnapshot: AppleSpeechUpdate?
  private var finished = false
  private var busy = false

  public init(
    language: GladeLanguage, timed: Bool = true,
    retention: AppleSpeechModelRetention = .whileInUse,
    assetPolicy: AppleSpeechAssetPolicy = .installIfNeeded
  ) {
    self.language = language
    self.timed = timed
    self.retention = retention
    self.assetPolicy = assetPolicy
  }

  public func prepare() async throws {
    try requireIdle(&busy, STTError.busy)
    busy = true
    defer { busy = false }
    if finished, core != nil { await preserveCurrent() }
    guard core == nil else { return }
    try await prepareLocked()
  }

  /// Snapshot the current segment's committed state for reseeding a
  /// future session, then tear the session down.
  private func preserveCurrent() async {
    guard let core else { return }
    let snapshot = core.snapshot(isFinal: true)
    preservedCommittedText = core.rawCommittedText
    preservedWordTimings = snapshot.wordTimings
    preservedTimelineOffset = max(preservedTimelineOffset, core.totalFedSeconds)
    await core.cancel()
    self.core = nil
    finished = true
  }

  public func process(
    pcm: STTMono16kPCM, policy: NemotronPreviewPolicy,
    onUpdate: (@Sendable (AppleSpeechUpdate) async -> Void)?
  ) async throws -> AppleSpeechUpdate {
    try requireIdle(&busy, STTError.busy)
    busy = true
    defer { busy = false }
    if core == nil { try await prepareLocked() }
    guard !finished else {
      throw STTError.invalidState("Apple Speech stream is finished; reset before reuse")
    }
    guard let core else {
      throw STTError.invalidState("Apple Speech session is not prepared")
    }
    core.onUpdate = onUpdate
    try await core.process(samples: pcm.samples)
    return core.snapshot(isFinal: false)
  }

  /// Prepare without the busy bookkeeping (caller already holds it).
  private func prepareLocked() async throws {
    let session = AppleSpeechSessionCore(
      language: language, timed: timed, retention: retention, assetPolicy: assetPolicy,
      seedCommittedText: preservedCommittedText, seedFinalWordTimings: preservedWordTimings,
      timelineOffset: preservedTimelineOffset)
    do {
      try await session.prepare()
    } catch {
      await session.cancel()
      throw error
    }
    core = session
    finished = false
    finalSnapshot = nil
  }

  public func finish() async throws -> AppleSpeechUpdate {
    try requireIdle(&busy, STTError.busy)
    busy = true
    defer { busy = false }
    if let finalSnapshot { return finalSnapshot }
    guard let core else {
      throw STTError.invalidState("Apple Speech session is not prepared")
    }
    try await core.finish()
    finished = true
    let snapshot = core.snapshot(isFinal: true)
    finalSnapshot = snapshot
    return snapshot
  }

  public func reset() async throws {
    try requireIdle(&busy, STTError.busy)
    busy = true
    defer { busy = false }
    await tearDown(clearPreserved: true)
  }

  /// Finalize the current segment and release the analyzer while
  /// preserving committed text/timings for the next prepared segment.
  public func suspend() async throws {
    try requireIdle(&busy, STTError.busy)
    busy = true
    defer { busy = false }
    guard let core else { return }
    try await core.finish()
    await preserveCurrent()
  }

  public func unload() async throws {
    try requireIdle(&busy, STTError.busy)
    busy = true
    defer { busy = false }
    await tearDown(clearPreserved: true)
  }

  private func tearDown(clearPreserved: Bool) async {
    if let core { await core.cancel() }
    core = nil
    finished = false
    finalSnapshot = nil
    if clearPreserved {
      preservedCommittedText = ""
      preservedWordTimings = []
      preservedTimelineOffset = 0
    }
  }
}

/// Final (file) Apple Speech transcription by replaying PCM through
/// a live session, VoiceTyper's final shape.
public actor AppleSpeechTranscriber: STTTranscribing {
  public nonisolated let maximumAudioSeconds: Double = .infinity
  public nonisolated let maximumChunkSeconds: Double = .infinity

  private let language: GladeLanguage
  private let timed: Bool
  private let retention: AppleSpeechModelRetention
  private let assetPolicy: AppleSpeechAssetPolicy
  private var busy = false

  public init(
    language: GladeLanguage, timed: Bool = true,
    retention: AppleSpeechModelRetention = .whileInUse,
    assetPolicy: AppleSpeechAssetPolicy = .installIfNeeded
  ) {
    self.language = language
    self.timed = timed
    self.retention = retention
    self.assetPolicy = assetPolicy
  }

  /// Validates availability, locale, assets, and format by preparing
  /// and immediately cancelling a throwaway session.
  public func prepare() async throws {
    try requireIdle(&busy, STTError.busy)
    busy = true
    defer { busy = false }
    let session = makeCore()
    do {
      try await session.prepare()
    } catch {
      await session.cancel()
      throw error
    }
    await session.cancel()
  }

  public func unload() async throws {
    try requireIdle(&busy, STTError.busy)
    busy = true
    defer { busy = false }
  }

  public func transcribe(pcm: STTMono16kPCM) async throws -> STTTranscript {
    try requireIdle(&busy, STTError.busy)
    busy = true
    defer { busy = false }
    let session = makeCore()
    do {
      try await session.prepare()
      for start in stride(from: 0, to: pcm.count, by: 16_000) {
        try Task.checkCancellation()
        let end = min(start + 16_000, pcm.count)
        try await session.process(samples: Array(pcm.samples[start..<end]))
      }
      try await session.finish()
    } catch {
      await session.cancel()
      throw error
    }
    let update = session.snapshot(isFinal: true)
    await session.cancel()
    return STTTranscript(
      text: update.text, audioSeconds: pcm.durationSeconds,
      wordTimings: timed ? update.wordTimings : nil)
  }

  private func makeCore() -> AppleSpeechSessionCore {
    AppleSpeechSessionCore(
      language: language, timed: timed, retention: retention, assetPolicy: assetPolicy)
  }
}
#endif
