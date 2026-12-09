import Foundation

/// Best-effort offline timings: primary aligner, optional second aligner, then
/// native timings. Timing failure never discards an otherwise valid transcript.
/// Cancellation remains an error. By default models load one at a time. A
/// lightweight CPU primary can opt into overlapping recording fallback work.
public actor STTFallbackWordAligner: STTForcedAligning {
  /// Recording sessions may continue the primary pass while a single backup
  /// worker prepares and aligns failed windows. Opt in only when both fit.
  public nonisolated let overlapsRecordingFallback: Bool
  public nonisolated let maximumAudioSeconds: Double
  private let primary: any STTForcedAligning
  private let isQualified: @Sendable (GladeLanguage) -> Bool
  private let makeFallback: (@Sendable () async throws -> any STTForcedAligning)?
  private let onDiagnostic: @Sendable (String) -> Void
  private var prepared = false
  private var preparationError: (any Error)?

  public init(
    primary: any STTForcedAligning,
    fallback: (@Sendable () async throws -> any STTForcedAligning)? = nil,
    overlapsRecordingFallback: Bool = false,
    onDiagnostic: @escaping @Sendable (String) -> Void = { _ in }
  ) {
    self.overlapsRecordingFallback = overlapsRecordingFallback
    maximumAudioSeconds = primary.maximumAudioSeconds
    isQualified = { primary.isLanguageQualified($0) }
    self.primary = primary
    self.makeFallback = fallback
    self.onDiagnostic = onDiagnostic
  }

  public nonisolated func isLanguageQualified(_ language: GladeLanguage) -> Bool {
    isQualified(language)
  }

  public func prepare() async throws {
    try Task.checkCancellation()
    guard !prepared, preparationError == nil else { return }
    do {
      try await primary.prepare()
      prepared = true
    } catch {
      try checkCancellation(error)
      preparationError = error
    }
  }

  public func unload() async throws {
    prepared = false
    preparationError = nil
    try await primary.unload()
  }

  public func wordTimings(pcm pcm16k: STTMono16kPCM, transcript: String, language: GladeLanguage) async throws
    -> [STTWordTiming]
  {
    try await boundedWordTimings(pcm: pcm16k, transcript: transcript, native: nil, language: language)
  }

  public func boundedWordTimings(
    pcm pcm16k: STTMono16kPCM, transcript: String, native: [STTWordTiming]?,
    language: GladeLanguage
  ) async throws -> [STTWordTiming] {
    let pcm = pcm16k.samples
    try Task.checkCancellation()
    let maximum = maximumAudioSeconds
    if Double(pcm.count) / 16000 > maximum {
      // Fall back per window, preserving successful alignments elsewhere.
      // If coarse bounds cannot delimit windows, retain them unchanged.
      let windows: [STTAlignmentWindow]
      do {
        windows = try STTAlignmentWindow.make(
          words: native ?? [], sampleCount: pcm.count, maximumSeconds: maximum)
      } catch {
        onDiagnostic("Cannot delimit alignment windows: \(error.localizedDescription)")
        return native ?? []
      }
      var result: [STTWordTiming] = []
      for window in windows {
        let offset = Double(window.samples.lowerBound) / 16000
        let words = try await boundedWordTimings(
          pcm: pcm16k.slice(window.samples), transcript: window.text,
          native: window.words, language: language)
        result += words.map {
          .init(
            text: $0.text, startSeconds: offset + $0.startSeconds,
            endSeconds: offset + $0.endSeconds, isEstimated: $0.isEstimated)
        }
      }
      return result
    }
    var uncertain: STTUncertainWordAlignment?
    do {
      try await prepare()
      if let preparationError { throw preparationError }
      let words = try await primary.boundedWordTimings(
        pcm: pcm16k, transcript: transcript, native: native, language: language)
      try Task.checkCancellation()
      guard !words.isEmpty || transcript.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
      else {
        throw STTError.stageFailed("forced alignment", "aligner returned no words for a nonempty transcript")
      }
      return words
    } catch {
      try checkCancellation(error)
      uncertain = error as? STTUncertainWordAlignment
      onDiagnostic("Primary alignment failed: \(error.localizedDescription)")
    }
    // Never coexist with the fallback's weights, including failed prepares.
    do {
      try await primary.unload()
      prepared = false
    } catch {
      try checkCancellation(error)
      onDiagnostic(
        "Could not release primary aligner; retaining native timings: \(error.localizedDescription)"
      )
      return uncertain?.resolving(native, duration: Double(pcm.count) / 16000) ?? native ?? []
    }
    if let makeFallback {
      var fallback: (any STTForcedAligning)?
      do {
        let loaded = try await makeFallback()
        fallback = loaded
        try await loaded.prepare()
        let words = try await loaded.boundedWordTimings(
          pcm: pcm16k, transcript: transcript, native: native, language: language)
        try Task.checkCancellation()
        guard !words.isEmpty else {
          throw STTError.stageFailed("fallback alignment", "aligner returned no words")
        }
        let resolved = uncertain?.merging(words, duration: Double(pcm.count) / 16000) ?? words
        guard !resolved.isEmpty else {
          throw STTError.stageFailed(
            "fallback alignment", "did not preserve the complete transcript")
        }
        try await loaded.unload()
        onDiagnostic("Using fallback forced-alignment timings")
        return resolved
      } catch {
        try? await fallback?.unload()
        try checkCancellation(error)
        onDiagnostic("Fallback alignment failed: \(error.localizedDescription)")
      }
    }
    try Task.checkCancellation()
    onDiagnostic(
      native?.isEmpty == false
        ? "Keeping native word timings" : "Keeping transcript without word timings")
    return uncertain?.resolving(native, duration: Double(pcm.count) / 16000) ?? native ?? []
  }

  // Recording orchestration owns the two independent workers and their audio
  // cursors. No failed window retains PCM while waiting for backup preparation.
  func recordingPrimary(
    pcm: [Float], transcript: String, native: [STTWordTiming]?, language: GladeLanguage
  ) async throws -> (words: [STTWordTiming]?, uncertainty: STTUncertainWordAlignment?) {
    do {
      try await prepare()
      if let preparationError { throw preparationError }
      let words = try await primary.boundedWordTimings(
        pcm: STTMono16kPCM(trustedSamples: pcm), transcript: transcript, native: native,
        language: language)
      try Task.checkCancellation()
      guard !words.isEmpty || transcript.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
      else {
        throw STTError.stageFailed("forced alignment", "aligner returned no words for a nonempty transcript")
      }
      return (words, nil)
    } catch {
      try checkCancellation(error)
      onDiagnostic("Primary alignment failed: \(error.localizedDescription)")
      return (nil, error as? STTUncertainWordAlignment)
    }
  }

  func makeRecordingFallback() async throws -> (any STTForcedAligning)? {
    try Task.checkCancellation()
    return try await makeFallback?()
  }

  func recordingDiagnostic(_ message: String) { onDiagnostic(message) }

  private func checkCancellation(_ error: any Error) throws {
    if error is CancellationError { throw error }
    try Task.checkCancellation()
  }
}
