import Foundation

public struct STTTranscriptSegment: Sendable, Codable {
  public let text: String
  public let startSample: Int64
  public let sampleCount: Int
  public let draft: String
  public let tokenIDs: [Int]
  /// Relative to this segment's start, not to the recording. Add startSeconds once.
  public let wordTimings: [STTWordTiming]?
  public let tokenTimings: [STTTokenTiming]?
  public init(
    text: String, startSample: Int64, sampleCount: Int, draft: String = "", tokenIDs: [Int] = [],
    wordTimings: [STTWordTiming]? = nil, tokenTimings: [STTTokenTiming]? = nil
  ) {
    self.text = text
    self.startSample = startSample
    self.sampleCount = sampleCount
    self.draft = draft
    self.tokenIDs = tokenIDs
    self.wordTimings = wordTimings
    self.tokenTimings = tokenTimings
  }
  public var startSeconds: Double { Double(startSample) / 16_000 }
  public var endSeconds: Double { Double(startSample + Int64(sampleCount)) / 16_000 }
  public var durationSeconds: Double { Double(sampleCount) / 16_000 }

  /// Word timings validated against this segment's audio bounds:
  /// finite, ordered, and within the segment. Nil when the recognizer
  /// supplied none or they fail validation — callers should fall back to
  /// segment bounds rather than manufacturing timings.
  public var validatedWordTimings: [STTWordTiming]? {
    guard let wordTimings, !wordTimings.isEmpty,
      wordTimings.allSatisfy({
        $0.startSeconds.isFinite && $0.endSeconds.isFinite && $0.startSeconds >= 0
          && $0.endSeconds >= $0.startSeconds && $0.endSeconds <= durationSeconds
      }),
      zip(wordTimings, wordTimings.dropFirst()).allSatisfy({ $0.startSeconds <= $1.startSeconds })
    else { return nil }
    return wordTimings
  }

  /// Validated word timings shifted into recording-absolute seconds
  /// (plus any caller offset, such as a note's time base).
  public func absoluteWordTimings(offsetBy offset: Double = 0) -> [STTWordTiming]? {
    validatedWordTimings?.map { $0.shifted(by: startSeconds + offset) }
  }
}

/// Collects emitted segments in order — the storage half of the
/// callback-based recording API, shared by clients that need the full
/// transcript after the pass.
public actor STTSegmentCollector {
  public private(set) var segments: [STTTranscriptSegment] = []

  public init() {}

  public func append(_ segment: STTTranscriptSegment) {
    segments.append(segment)
  }
}

public enum STTRecordingScheduling: Sendable { case automatic, interleaved, twoPass }
public enum STTHandoffStorage: Sendable { case memory, disk }
public struct STTRecordingProgress: Sendable {
  public enum Phase: Sendable {
    case planning, loading, encoding, editing, transcribing, aligning, finalizing
    /// The primary pass is complete; remaining windows await the backup.
    case preparingAlignmentFallback, aligningFallback
  }
  public let phase: Phase
  public let completedChunks: Int
  public let totalChunks: Int?
  /// Overall recording progress, including any requested alignment pass.
  public let fractionCompleted: Double
  /// Progress within recognition or word alignment, without reserving a share
  /// for the other pass. Loading and cleanup are indeterminate work.
  public let passFractionCompleted: Double

  public init(
    phase: Phase, completedChunks: Int, totalChunks: Int?, fractionCompleted: Double,
    passFractionCompleted: Double? = nil
  ) {
    self.phase = phase
    self.completedChunks = completedChunks
    self.totalChunks = totalChunks
    self.fractionCompleted = fractionCompleted
    self.passFractionCompleted = passFractionCompleted ?? fractionCompleted
  }
}

/// A bounded final-transcription session. Each runtime sets its audio policy.
/// The original Cohere and Qwen use Silero by default to shorten extended pauses.
public actor STTRecordingTranscriber {
  private let runtime: any STTTranscribing
  private let vad: (any VoiceActivityDetecting)?
  private let maximum: Double
  private let scheduling: STTRecordingScheduling
  private let handoffStorage: STTHandoffStorage
  private let wordTimings: STTWordTimingPolicy
  private let alignment: STTForcedAlignment?
  private let usesModelPauseTrimming: Bool
  private let retainsRuntime: Bool
  private var busy = false

  /// Set `usesModelPauseTrimming` to false to skip the model's Silero pause scan.
  /// A caller-supplied detector can still guide chunk boundaries.
  /// With `retainsRuntime`, the caller owns unloading, including after errors.
  /// Staged models use interleaved inference so their weights stay loaded.
  public init(
    runtime: any STTTranscribing, vad: (any VoiceActivityDetecting)? = nil,
    maximumChunkSeconds: Double = 300,
    scheduling: STTRecordingScheduling = .automatic,
    handoffStorage: STTHandoffStorage = .memory,
    wordTimings: STTWordTimingPolicy = .notRequested,
    alignment: STTForcedAlignment? = nil,
    usesModelPauseTrimming: Bool = true,
    retainsRuntime: Bool = false
  ) throws {
    _ = try STTChunker(maximumSeconds: maximumChunkSeconds, fixedLength: true)
    guard !retainsRuntime || scheduling != .twoPass else {
      throw STTError.invalidBundle("two-pass recording inference cannot retain the runtime")
    }
    self.runtime = runtime
    self.vad = vad
    self.maximum = maximumChunkSeconds
    self.scheduling = scheduling
    self.handoffStorage = handoffStorage
    self.wordTimings = wordTimings
    self.alignment = alignment
    self.usesModelPauseTrimming = usesModelPauseTrimming
    self.retainsRuntime = retainsRuntime
  }

  /// Emits segments in recording order. The callback can persist them without
  /// retaining the full transcript. Preparation is included in this operation.
  public func transcribe(
    fileURL: URL,
    onPrepared: @Sendable () async -> Void = {},
    onProgress: @Sendable (STTRecordingProgress) async -> Void = { _ in },
    onSegment: @Sendable (STTTranscriptSegment) async throws -> Void
  ) async throws {
    guard !busy else {
      throw STTError.busy
    }
    busy = true
    defer { busy = false }
    let pending = wordTimings == .notRequested ? nil : STTRecordingAlignment()
    let emit: @Sendable (STTTranscriptSegment) async throws -> Void = { segment in
      if let pending { await pending.append(segment) } else { try await onSegment(segment) }
    }
    let progress: @Sendable (STTRecordingProgress) async -> Void = { value in
      await onProgress(
        .init(
          phase: value.phase, completedChunks: value.completedChunks,
          totalChunks: value.totalChunks,
          fractionCompleted: value.fractionCompleted * (pending == nil ? 1 : 0.8),
          passFractionCompleted: value.passFractionCompleted))
    }
    try await recognize(
      fileURL: fileURL, onPrepared: onPrepared, onProgress: progress, onSegment: emit)
    if let pending {
      try await pending.finish(
        fileURL: fileURL, policy: wordTimings, configuration: alignment,
        onProgress: onProgress, onSegment: onSegment)
      await onProgress(
        .init(phase: .finalizing, completedChunks: 0, totalChunks: nil, fractionCompleted: 1))
    }
  }

  /// Convenience collecting form returning plain text: segment texts
  /// joined with single spaces, trimmed. Empty segments are dropped.
  public func transcribeText(
    fileURL: URL,
    onProgress: @Sendable (STTRecordingProgress) async -> Void = { _ in }
  ) async throws -> String {
    let segments = try await transcribe(fileURL: fileURL, onProgress: onProgress)
    return segments.map(\.text).filter { !$0.isEmpty }.joined(separator: " ")
      .trimmingCharacters(in: .whitespacesAndNewlines)
  }

  /// Convenience form of `transcribe(fileURL:onPrepared:onProgress:onSegment:)`
  /// for callers that want the collected segments rather than a callback.
  public func transcribe(
    fileURL: URL,
    onProgress: @Sendable (STTRecordingProgress) async -> Void = { _ in }
  ) async throws -> [STTTranscriptSegment] {
    let collector = STTSegmentCollector()
    try await transcribe(fileURL: fileURL, onProgress: onProgress) { segment in
      await collector.append(segment)
    }
    return await collector.segments
  }

  private func recognize(
    fileURL: URL, onPrepared: @Sendable () async -> Void,
    onProgress: @Sendable (STTRecordingProgress) async -> Void,
    onSegment: @Sendable (STTTranscriptSegment) async throws -> Void
  ) async throws {
    let batched = runtime as? any STTBatchTranscribing
    let supportsVAD = await batched?.supportsRecordingVAD ?? true
    let vad = supportsVAD ? self.vad : nil
    do {
      let staged = runtime as? any GraniteNARStagedTranscribing
      let supported = await staged?.supportsStagedTranscription ?? false
      if scheduling == .twoPass && !supported {
        throw STTError.invalidBundle(
          "this runtime does not support two-pass recording inference")
      }
      if !retainsRuntime, scheduling != .interleaved, supported, let staged {
        try await GraniteNARTwoPassRecording.transcribe(
          fileURL: fileURL, runtime: staged, vad: vad,
          maximum: min(maximum, await runtime.maximumChunkSeconds), storage: handoffStorage,
          onPrepared: onPrepared, onProgress: onProgress, onSegment: onSegment)
        await onProgress(
          .init(phase: .finalizing, completedChunks: 0, totalChunks: nil, fractionCompleted: 1))
        try? await runtime.unload()
        try? await vad?.unload()
        return
      }
      if let batched {
        let modelDirectory = supportsVAD ? await batched.recordingPauseDetectorDirectory : nil
        // Cohere 2 uses the batch path's decoder retries even when processing one chunk at a time.
        if scheduling == .automatic || modelDirectory != nil || !supportsVAD {
          let pauseTrimmingDirectory = usesModelPauseTrimming ? modelDirectory : nil
          let detector = try vad ?? recordingDetector(for: pauseTrimmingDirectory)
          try await STTBatchRecording.transcribe(
            fileURL: fileURL, runtime: batched, vad: detector,
            trimLongPauses: pauseTrimmingDirectory != nil,
            interleaved: scheduling == .interleaved,
            maximum: min(maximum, await runtime.maximumChunkSeconds),
            onPrepared: onPrepared, onProgress: onProgress, onSegment: onSegment)
          await onProgress(
            .init(phase: .finalizing, completedChunks: 0, totalChunks: nil, fractionCompleted: 1))
          if !retainsRuntime { try? await runtime.unload() }
          if pauseTrimmingDirectory == nil { try? await vad?.unload() }
          return
        }
      }
      let reader = try STTAudioFileReader(url: fileURL)
      var chunker = try STTChunker(
        maximumSeconds: min(maximum, await runtime.maximumChunkSeconds),
        fixedLength: await batched?.recordingFixedChunks ?? false)
      var completed = 0
      let duration = max(reader.duration, 0.001)
      try await runtime.prepare()
      try await vad?.prepare()
      try await vad?.reset()
      await onPrepared()
      while let samples = try reader.readMono16k() {
        try Task.checkCancellation()
        chunker.append(samples)
        if let vad { chunker.appendSpeech(try await vad.analyze(samples, final: false)) }
        while let chunk = chunker.next() {
          try await emit(
            chunk, to: onSegment, progress: onProgress, duration: duration, completed: &completed)
        }
      }
      if let vad { chunker.appendSpeech(try await vad.analyze(STTMono16kPCM(trustedSamples: []), final: true)) }
      while let chunk = chunker.next(final: true) {
        try await emit(
          chunk, to: onSegment, progress: onProgress, duration: duration, completed: &completed)
      }
      await onProgress(
        .init(
          phase: .transcribing, completedChunks: completed, totalChunks: completed,
          fractionCompleted: 1))
      await onProgress(
        .init(
          phase: .finalizing, completedChunks: completed, totalChunks: completed,
          fractionCompleted: 1))
      if !retainsRuntime { try? await runtime.unload() }
      try? await vad?.unload()
    } catch {
      if !retainsRuntime { try? await runtime.unload() }
      try? await vad?.unload()
      throw error
    }
  }

  private func recordingDetector(for modelDirectory: URL?) throws -> (any VoiceActivityDetecting)? {
    guard let modelDirectory else { return nil }
    #if canImport(CoreAI)
      guard let directory = SileroVAD.recordingDirectory(for: modelDirectory) else {
        throw STTError.invalidBundle("Install Silero VAD for this speech model")
      }
      return try SileroVAD(directory: directory)
    #else
      throw STTError.unsupportedPlatform
    #endif
  }

  private func emit(
    _ chunk: STTAudioChunk,
    to callback: @Sendable (STTTranscriptSegment) async throws -> Void,
    progress: @Sendable (STTRecordingProgress) async -> Void,
    duration: Double, completed: inout Int
  ) async throws {
    try Task.checkCancellation()
    let result = try await STTChunkInference.transcribe(chunk, runtime: runtime)
    for segment in result.segments {
      try Task.checkCancellation()
      try await callback(
        STTTranscriptSegment(
          text: segment.transcript.text, startSample: segment.startSample,
          sampleCount: segment.sampleCount, draft: segment.transcript.draft,
          tokenIDs: segment.transcript.tokenIDs,
          wordTimings: segment.transcript.wordTimings, tokenTimings: segment.transcript.tokenTimings
        ))
      completed += 1
      await progress(
        .init(
          phase: .transcribing, completedChunks: completed, totalChunks: nil,
          fractionCompleted: min(
            1, Double(segment.startSample + Int64(segment.sampleCount)) / 16000 / duration)))
    }
  }
}
